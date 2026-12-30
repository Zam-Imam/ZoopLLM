"""4-bit linear layers that multiply straight from their on-disk form.

Weights are quantized in groups of 32 inputs per output: w ~ q * scale + zero, with q in
0..15. Outputs are stored in blocks of 64, so the innermost loop is one vectorized run:

    q4   uint8 [blocks, groups, 16, 64]   low nibble = input k, high nibble = input k + 16
    q4s  bf16  [blocks, groups, 2, 64]    scale, zero

The kernel is compiled with Numba because PyTorch's own CPU 4-bit kernel falls back to slow
unvectorized code in Windows builds (measured: 94 ms where this approach takes a few).
"""

import numba
import numpy as np
import torch
from torch import nn

GROUP = 32
BLOCK = 64


def can_quantize(shape) -> bool:
    return len(shape) == 2 and shape[1] % GROUP == 0


def quantize(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (q4, q4s) for a weight of shape [outputs, inputs]."""
    outputs, inputs = weight.shape
    blocks, groups = -(-outputs // BLOCK), inputs // GROUP
    q4 = torch.zeros(blocks, groups, GROUP // 2, BLOCK, dtype=torch.uint8)
    q4s = torch.zeros(blocks, groups, 2, BLOCK, dtype=torch.bfloat16)
    _fit(weight.float().contiguous().numpy(), q4.numpy(), q4s.view(torch.int16).numpy())
    return q4, q4s


@numba.njit(parallel=True, nogil=True, cache=True)
def _fit(w, q4, q4s):
    """Pick each group's scale and zero to minimize squared error.

    Starts from the group's full range and from ranges shrunk by up to 25%, which trade error
    on outliers for precision elsewhere, and refines each by least squares. On Qwen3-0.6B
    this undoes about a third of the perplexity that plain min/max rounding loses.
    """
    for b in numba.prange(q4.shape[0]):
        g = np.empty(GROUP, np.float32)
        q = np.empty(GROUP, np.uint8)
        best = np.empty(GROUP, np.uint8)
        bits = np.empty(2, np.int32)
        scale_zero = bits.view(np.float32)
        for i in range(q4.shape[1]):
            for j in range(min(BLOCK, w.shape[0] - b * BLOCK)):
                g[:] = w[b * BLOCK + j, i * GROUP : (i + 1) * GROUP]
                lo, hi, sum_g = g.min(), g.max(), g.sum()
                best_error = np.inf
                for step in range(6):
                    half = (hi - lo) / 2 * (1 - 0.05 * step)
                    scale, zero = 2 * half / 15, (lo + hi) / 2 - half
                    for _ in range(3):
                        scale_zero[0], scale_zero[1] = max(scale, 1e-9), zero
                        for m in range(2):  # round to bf16, ties to even
                            bits[m] = ((bits[m] + 0x7FFF + ((bits[m] >> 16) & 1)) >> 16) << 16
                        s, z = scale_zero[0], scale_zero[1]
                        error = sum_q = sum_qq = sum_qg = 0.0
                        for k in range(GROUP):
                            v = np.floor(min(max((g[k] - z) / s, 0.0), 15.0) + 0.5)
                            q[k] = np.uint8(v)
                            error += (v * s + z - g[k]) ** 2
                            sum_q += v
                            sum_qq += v * v
                            sum_qg += v * g[k]
                        if error < best_error:
                            best_error = error
                            best[:] = q
                            q4s[b, i, 0, j] = bits[0] >> 16
                            q4s[b, i, 1, j] = bits[1] >> 16
                        spread = sum_qq - sum_q * sum_q / GROUP
                        if spread <= 0:
                            break
                        scale = (sum_qg - sum_q * sum_g / GROUP) / spread
                        zero = (sum_g - scale * sum_q) / GROUP
                for k in range(GROUP // 2):
                    q4[b, i, k, j] = best[k] | (best[k + GROUP // 2] << 4)


@numba.njit(parallel=True, fastmath=True, nogil=True, cache=True)
def _matmul(q4, q4s, x, y):
    """y[tokens, outputs] = x[tokens, inputs] @ w.T, with q4s passed as raw int16 bits."""
    blocks, groups = q4.shape[0], q4.shape[1]
    tokens = x.shape[0]
    for b in numba.prange(blocks):
        w = np.empty((GROUP, BLOCK), np.float32)
        bits = np.empty((2, BLOCK), np.int32)
        scale_zero = bits.view(np.float32)
        acc = np.empty(BLOCK, np.float32)
        out = np.zeros((tokens, BLOCK), np.float32)
        for g in range(groups):
            for k in range(GROUP // 2):
                for j in range(BLOCK):
                    pair = q4[b, g, k, j]
                    w[k, j] = np.float32(np.int32(pair & 15))
                    w[k + GROUP // 2, j] = np.float32(np.int32(pair >> 4))
            for m in range(2):
                for j in range(BLOCK):
                    bits[m, j] = np.int32(q4s[b, g, m, j]) << 16  # bf16 -> f32
            for t in range(tokens):
                acc[:] = 0
                total = np.float32(0)
                for k in range(0, GROUP, 4):  # four inputs at a time: fewer loads of acc
                    i = g * GROUP + k
                    x0, x1, x2, x3 = x[t, i], x[t, i + 1], x[t, i + 2], x[t, i + 3]
                    total += x0 + x1 + x2 + x3
                    for j in range(BLOCK):
                        acc[j] += (
                            x0 * w[k, j] + x1 * w[k + 1, j] + x2 * w[k + 2, j] + x3 * w[k + 3, j]
                        )
                for j in range(BLOCK):
                    out[t, j] += scale_zero[0, j] * acc[j] + scale_zero[1, j] * total
        y[:, b * BLOCK : (b + 1) * BLOCK] = out


class QuantLinear(nn.Module):
    """Drop-in for nn.Linear. Weights start on `meta` and are attached by the engine."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        blocks, groups = -(-self.out_features // BLOCK), self.in_features // GROUP
        self.q4 = nn.Buffer(
            torch.empty(blocks, groups, GROUP // 2, BLOCK, dtype=torch.uint8, device="meta")
        )
        self.q4s = nn.Buffer(
            torch.empty(blocks, groups, 2, BLOCK, dtype=torch.bfloat16, device="meta")
        )
        self.bias = linear.bias

    def forward(self, x):
        flat = x.reshape(-1, self.in_features).float().contiguous()
        y = torch.empty(flat.shape[0], self.q4.shape[0] * BLOCK)
        _matmul(self.q4.numpy(), self.q4s.view(torch.int16).numpy(), flat.numpy(), y.numpy())
        y = y[:, : self.out_features].reshape(*x.shape[:-1], self.out_features).to(x.dtype)
        return y if self.bias is None else y + self.bias
