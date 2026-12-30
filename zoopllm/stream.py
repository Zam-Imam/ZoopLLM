"""Feed layer weights to the model from disk without exceeding a RAM budget.

Layers are used in a fixed cycle (0, 1, ..., n-1, 0, ...), which is the worst case for a
least-recently-used cache: it would evict every layer just before it is needed again. So we
pin as many layers as fit, permanently, and stream the others through a few reused buffers.
Streamed layers are spread evenly between pinned ones, so the disk keeps working while the
pinned ones compute.
"""

import json
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

CHUNK = 16 << 20
READERS = 4
_DTYPES = {"BF16": torch.bfloat16, "U8": torch.uint8}


class TensorFile:
    """A .safetensors file read with plain parallel reads into memory we own."""

    def __init__(self, path: Path):
        self.path = path
        with open(path, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(n))
        header.pop("__metadata__", None)
        self.start = 8 + n
        self.tensors = {
            k: (_DTYPES[v["dtype"]], v["shape"], *v["data_offsets"]) for k, v in header.items()
        }
        self.size = max((t[3] for t in self.tensors.values()), default=0)

    def read(self, buffer: np.ndarray, pool: ThreadPoolExecutor) -> dict[str, torch.Tensor]:
        view = memoryview(buffer)

        def read_chunk(begin):
            end = min(begin + CHUNK, self.size)
            with open(self.path, "rb", buffering=0) as f:
                f.seek(self.start + begin)
                while begin < end:
                    got = f.readinto(view[begin:end])
                    if not got:
                        raise EOFError(f"{self.path} is truncated")
                    begin += got

        list(pool.map(read_chunk, range(0, self.size, CHUNK)))
        raw = torch.from_numpy(buffer)
        return {k: raw[a:b].view(dt).view(shape) for k, (dt, shape, a, b) in self.tensors.items()}


def plan(sizes: list[int], budget: int, buffers: int) -> list[int]:
    """Choose which units to stream; the rest are pinned. Returns [] if everything fits.

    Every buffer must hold the largest streamed unit, so streaming one oversized unit (often
    the output head) wastes room. Try pinning everything above each size, and keep the plan
    that reads the least from disk.
    """
    total = sum(sizes)
    if total <= budget:
        return []
    best, best_read, need = None, total + 1, total
    for limit in sorted(set(sizes)):
        small = [i for i, s in enumerate(sizes) if s <= limit]
        n = len(small)
        need = min(need, total - sum(sizes[i] for i in small) + min(buffers, n) * limit)
        for m in range(1, n + 1):
            streamed = [small[(2 * j + 1) * n // (2 * m)] for j in range(m)]
            read = sum(sizes[i] for i in streamed)
            if total - read + min(buffers, m) * max(sizes[i] for i in streamed) <= budget:
                if read < best_read:
                    best, best_read = streamed, read
                break
    if best is None:
        raise MemoryError(f"RAM budget too small: this model needs at least {need / 1e6:.0f} MB")
    return best


class Streamer:
    def __init__(self, files: list[TensorFile], budget: int, buffers: int = 2):
        self.files = files
        self.streamed = plan([f.size for f in files], budget, buffers)
        self.pool = ThreadPoolExecutor(READERS, thread_name_prefix="zoop-read")
        self.bytes_read = 0
        self.wait_seconds = 0.0
        self._held = None
        self._stop = threading.Event()
        self._thread = None

        streamed = set(self.streamed)
        self.pinned = {
            i: f.read(np.empty(f.size, np.uint8), self.pool)
            for i, f in enumerate(files)
            if i not in streamed
        }
        self.ram = sum(files[i].size for i in self.pinned)
        if self.streamed:
            size = max(files[i].size for i in self.streamed)
            count = min(buffers, len(self.streamed))
            self.ram += size * count
            self._free, self._ready = queue.Queue(), queue.Queue()
            for _ in range(count):
                self._free.put(np.empty(size, np.uint8))
            self._thread = threading.Thread(target=self._load_forever, daemon=True)
            self._thread.start()

    def _load_forever(self):
        try:
            while True:
                for i in self.streamed:
                    buffer = self._free.get()
                    if self._stop.is_set():
                        return
                    tensors = self.files[i].read(buffer, self.pool)
                    self.bytes_read += self.files[i].size
                    self._ready.put((i, buffer, tensors))
        except BaseException as e:  # hand it to the thread that is waiting for the layer
            self._ready.put(e)

    def acquire(self, unit: int) -> dict[str, torch.Tensor]:
        """Weights of a streamed unit, valid until release()."""
        self.release()  # a forward pass that raised never released its layer
        started = time.perf_counter()
        while True:
            item = self._ready.get()
            if isinstance(item, BaseException):
                self._ready.put(item)  # the loader is dead: keep failing, never hang
                raise RuntimeError("could not load a layer from disk") from item
            i, buffer, tensors = item
            if i == unit:
                break
            self._free.put(buffer)  # left over from an interrupted pass: skip ahead
        self.wait_seconds += time.perf_counter() - started
        self._held = buffer
        return tensors

    def release(self):
        if self._held is not None:
            self._free.put(self._held)
            self._held = None

    def close(self):
        self._stop.set()
        if self._thread:
            self._free.put(None)
            self._thread.join()
            self._thread = None
        self.pool.shutdown()
