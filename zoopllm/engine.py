"""Load a split model and generate text with it."""

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from torch import nn

from . import skeleton
from .split import FORMAT, MANIFEST
from .stream import Streamer, TensorFile


@dataclass
class Stats:
    prompt_tokens: int = 0
    reused_tokens: int = 0  # prompt tokens already in the cache from the previous call
    new_tokens: int = 0
    passes: int = 0  # trips through the whole model, including the prompt
    prefill_seconds: float = 0.0
    decode_seconds: float = 0.0
    wait_seconds: float = 0.0  # time spent stalled on the disk
    bytes_read: int = 0

    @property
    def tokens_per_second(self) -> float:
        """Decode speed. The first token comes out of the prompt pass, so it is left out."""
        return (self.new_tokens - 1) / self.decode_seconds if self.decode_seconds else 0.0


def _attach(root: nn.Module, tensors: dict[str, torch.Tensor]) -> None:
    for name, tensor in tensors.items():
        path, _, leaf = name.rpartition(".")
        module = root.get_submodule(path)
        if leaf in module._parameters:
            module._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)
        else:
            module._buffers[leaf] = tensor


class ZoopLLM:
    """A model split by `split_model`, run within `ram` bytes of weights.

    `ram` covers layer weights and streaming buffers. The KV cache, activations and
    PyTorch itself come on top.
    """

    def __init__(self, path: str, ram: int = 4_000_000_000):
        self.path = Path(path)
        manifest = self.path / MANIFEST
        if not manifest.exists():
            raise FileNotFoundError(f"{path} is not a ZoopLLM model; run `zoop split` first")
        self.manifest = json.loads(manifest.read_text())
        if self.manifest["format"] != FORMAT:
            raise ValueError("this model was split by another ZoopLLM version; split it again")

        sk = skeleton.build(self.path)
        self.model = sk.model
        if self.manifest["quant"] == "q4":
            skeleton.quantize_modules(self.model, sk.units)
        self.stats = Stats()
        self.on_unit = None  # called with each unit's index before it runs; may raise to abort
        self._kept = None  # (tokens, cache) of the last generate(reuse=True)

        files = [TensorFile(self.path / u["file"]) for u in self.manifest["units"]]
        self.streamer = Streamer(files, ram)
        self._read_resident()
        self._hook_embedding(self.model.get_submodule(self.manifest["embed"]))
        for i, unit in enumerate(self.manifest["units"]):
            module = self.model.get_submodule(unit["name"])
            self._hook_report(module, i)
            if i in self.streamer.pinned:
                _attach(module, self.streamer.pinned[i])
            else:
                self._hook_streamed(module, i)

    def _read_resident(self):
        f = TensorFile(self.path / "resident.safetensors")
        _attach(self.model, f.read(np.empty(f.size, np.uint8), self.streamer.pool))

    def _hook_embedding(self, module: nn.Embedding):
        """Read only the rows of the tokens we see, instead of holding the whole table."""
        f = TensorFile(self.path / "embed.safetensors")
        _, shape, begin, _ = f.tensors["weight"]
        table = np.memmap(f.path, np.int16, "r", f.start + begin, tuple(shape))
        module.padding_idx = None  # it indexes the full table

        def fetch(module, args):
            ids, compact = args[0].unique(return_inverse=True)
            rows = torch.from_numpy(np.array(table[ids.numpy()])).view(torch.bfloat16)
            module._parameters["weight"] = nn.Parameter(rows, requires_grad=False)
            return (compact,)

        module.register_forward_pre_hook(fetch)

    def _hook_report(self, module: nn.Module, unit: int):
        def report(module, args):
            if self.on_unit:
                self.on_unit(unit)

        module.register_forward_pre_hook(report)

    def _hook_streamed(self, module: nn.Module, unit: int):
        module.register_forward_pre_hook(
            lambda module, args: _attach(module, self.streamer.acquire(unit))
        )
        module.register_forward_hook(lambda module, args, output: self.streamer.release())

    @torch.inference_mode()
    def forward(self, ids: torch.Tensor, cache=None, keep: int = 0):
        """Run token ids [1, n]; returns (logits of the last `keep` tokens or all, cache)."""
        out = self.model(input_ids=ids, cache=cache, use_cache=True, logits_to_keep=keep)
        return out.logits, out.cache

    def generate(
        self,
        ids: list[int],
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int | None = None,
        stop: set[int] = frozenset(),
        lookahead: int = 8,
        reuse: bool = False,
    ) -> Iterator[int]:
        """Yield new token ids one at a time.

        `lookahead` guesses up to that many next tokens from repeats in the text so far and
        checks them all in one pass over the disk. Every token is still picked from the
        model's own distribution, so wrong guesses only cost a little compute.

        `reuse` keeps the KV cache for the next call, which then only has to read the part of
        its prompt that differs. Meant for chats, where each prompt repeats the one before.
        """
        if not ids:
            raise ValueError("the prompt is empty")
        rng = torch.Generator()
        rng.manual_seed(seed) if seed is not None else rng.seed()
        self.stats = stats = Stats(prompt_tokens=len(ids))
        wait0, read0 = self.streamer.wait_seconds, self.streamer.bytes_read

        text, pending, cache, produced = list(ids), list(ids), None, 0
        if reuse and self._kept:
            old, kept = self._kept
            same, most = 0, min(len(old), len(ids) - 1)  # at least one token must be run
            while same < most and old[same] == ids[same]:
                same += 1
            if same:
                kept.crop(same - len(old))
                cache, pending, stats.reused_tokens = kept, ids[same:], same
        self._kept = None
        while produced < max_new_tokens:
            started = time.perf_counter()
            guess = []
            if cache is not None and lookahead:
                guess = _guess(text, min(lookahead, max_new_tokens - produced - 1))
            batch = torch.tensor([pending + guess])
            self._kept = None  # a pass that is cut short leaves the cache half updated
            logits, cache = self.forward(batch, cache, keep=len(guess) + 1)
            if stats.passes == 0 and any(getattr(cache, "is_sliding", [])):
                lookahead = 0  # sliding-window caches cannot be rolled back

            accepted = []
            for row, guessed in zip(logits[0], [*guess, None]):
                accepted.append(_sample(row, temperature, top_p, rng))
                if accepted[-1] != guessed or accepted[-1] in stop:
                    break
            wrong = len(guess) - (len(accepted) - 1)
            if wrong > 0:
                cache.crop(-wrong)
            text += accepted
            pending = accepted[-1:]
            if reuse and not any(getattr(cache, "is_sliding", [])):
                self._kept = (text[:-1], cache)

            elapsed = time.perf_counter() - started
            if stats.passes == 0:
                stats.prefill_seconds = elapsed
            else:
                stats.decode_seconds += elapsed
            stats.passes += 1
            stats.new_tokens += len(accepted)
            stats.wait_seconds = self.streamer.wait_seconds - wait0
            stats.bytes_read = self.streamer.bytes_read - read0
            for token in accepted:
                if token in stop:
                    return
                yield token
                produced += 1

    def close(self):
        self.streamer.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _guess(text: list[int], count: int, longest: int = 3) -> list[int]:
    """Find the latest earlier occurrence of the current ending; guess what followed it."""
    if count <= 0:
        return []
    for n in range(min(longest, len(text) - 1), 0, -1):
        tail = text[-n:]
        for i in range(len(text) - n - 1, -1, -1):
            if text[i : i + n] == tail:
                return text[i + n : i + n + count]
    return []


def _sample(logits: torch.Tensor, temperature: float, top_p: float, rng) -> int:
    if temperature <= 0:
        return int(logits.argmax())
    probs = torch.softmax(logits.float() / temperature, -1)
    if top_p < 1:
        ranked, order = probs.sort(descending=True)
        ranked[ranked.cumsum(-1) - ranked >= top_p] = 0  # always keeps the top token
        return int(order[torch.multinomial(ranked, 1, generator=rng)])
    return int(torch.multinomial(probs, 1, generator=rng))
