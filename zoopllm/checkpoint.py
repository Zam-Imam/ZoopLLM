"""Read tensors from a Hugging Face checkpoint, on disk or while it downloads.

A checkpoint is a set of .safetensors files ("shards"). The splitter says up front which
tensors it needs (`plan`) and reports when it is finished with some (`done`). That lets a
remote checkpoint fetch each shard only when needed and delete it straight afterwards.
"""

import json
import shutil
import time
from pathlib import Path

import torch
from safetensors import safe_open

SMALL_FILES = ["*.json", "*.txt", "*.model", "*.jinja"]
SINGLE = "model.safetensors"
INDEX = "model.safetensors.index.json"
PROGRESS = ".progress"  # in the download folder: shard sizes, and which have arrived


def progress(folder: Path) -> tuple[int, int]:
    """(bytes downloaded, bytes in total) for a HubCheckpoint folder."""
    state = json.loads((folder / PROGRESS).read_text())
    partial = 0
    for f in folder.glob(".cache/huggingface/download/*.incomplete"):
        with open(f, "rb") as h:  # Windows folder listings lag behind files being written
            partial = max(partial, h.seek(0, 2))
    have = sum(state["sizes"][f] for f in state["arrived"])
    total = sum(state["sizes"].values())
    return min(have + partial, total), total


def _keys(path: Path) -> list[str]:
    with safe_open(path, "pt") as s:
        return list(s.keys())


class LocalCheckpoint:
    """A folder of .safetensors files. Never modified."""

    revision = None

    def __init__(self, folder: Path):
        self.folder = folder  # config and tokenizer files live here
        if (folder / INDEX).exists():  # skips duplicates such as consolidated.safetensors
            self.where = json.loads((folder / INDEX).read_text())["weight_map"]
        elif (folder / SINGLE).exists():
            self.where = dict.fromkeys(_keys(folder / SINGLE), SINGLE)
        else:
            self.where = {k: f.name for f in folder.glob("*.safetensors") for k in _keys(f)}
        if not self.where:
            raise FileNotFoundError(f"no .safetensors weights in {folder}")
        self.sizes = {f: (folder / f).stat().st_size for f in set(self.where.values())}
        self.extra_bytes = 0  # disk space needed besides the result

    def plan(self, names: list[str]) -> None:
        pass

    def get(self, name: str) -> torch.Tensor:
        with safe_open(self.folder / self.where[name], "pt") as s:
            return s.get_tensor(name)

    def done(self, names: list[str]) -> None:
        pass

    def close(self) -> None:
        pass


class HubCheckpoint:
    """A Hugging Face repo, downloaded shard by shard into `folder`, which we own."""

    def __init__(self, repo: str, folder: Path, revision: str | None, log=print):
        from huggingface_hub import HfApi, constants, snapshot_download

        # The Xet downloader kept a whole 4 GB shard in RAM until it was complete. Plain HTTP
        # writes as it goes, so an interrupted shard continues where it stopped.
        constants.HF_HUB_DISABLE_XET = True
        self.repo, self.folder, self.log = repo, folder, log
        self.waiting: dict[str, list[str]] = {}
        self.arrived: set[str] = set()
        info = self._retry(lambda: HfApi().model_info(repo, revision=revision, files_metadata=True))
        self.revision = info.sha  # pinned, so a resumed download cannot mix two versions
        sizes = {s.rfilename: s.size for s in info.siblings}
        self._retry(
            lambda: snapshot_download(
                repo, revision=self.revision, allow_patterns=SMALL_FILES, local_dir=folder
            )
        )
        if (folder / INDEX).exists():
            self.where = json.loads((folder / INDEX).read_text())["weight_map"]
        elif SINGLE in sizes:
            self.where = dict.fromkeys(_keys(self._fetch(SINGLE, sizes[SINGLE])), SINGLE)
        else:
            raise FileNotFoundError(f"{repo} has no .safetensors weights")
        self.sizes = {f: sizes[f] for f in set(self.where.values())}
        self.extra_bytes = 2 * max(self.sizes.values())  # a layer can straddle two shards

    def plan(self, names: list[str]) -> None:
        self.waiting = {f: [] for f in self.sizes}
        for name in names:
            self.waiting[self.where[name]].append(name)
        self.arrived = {f for f, n in self.waiting.items() if not n or (self.folder / f).exists()}
        self._save_progress()
        self.done([])

    def _save_progress(self) -> None:
        state = {"sizes": self.sizes, "arrived": sorted(self.arrived)}
        temporary = self.folder / (PROGRESS + "-new")
        temporary.write_text(json.dumps(state))
        temporary.replace(self.folder / PROGRESS)

    def get(self, name: str) -> torch.Tensor:
        file = self.where[name]
        with safe_open(self._fetch(file, self.sizes[file]), "pt") as s:
            return s.get_tensor(name)

    def done(self, names: list[str]) -> None:
        for name in names:
            self.waiting[self.where[name]].remove(name)
        for file, left in self.waiting.items():
            if not left:
                (self.folder / file).unlink(missing_ok=True)

    def close(self) -> None:
        shutil.rmtree(self.folder)

    def _fetch(self, file: str, size: int) -> Path:
        path = self.folder / file
        if path.exists():  # only complete downloads get their final name
            return path
        from huggingface_hub import hf_hub_download

        self.log(f"downloading {file} ({size / 1e9:.1f} GB)")
        started = time.perf_counter()
        self._retry(
            lambda: hf_hub_download(self.repo, file, revision=self.revision, local_dir=self.folder)
        )
        if path.stat().st_size != size:
            path.unlink()
            raise OSError(f"{file} arrived with the wrong size; run the command again")
        if self.waiting:
            self.arrived.add(file)
            self._save_progress()
        self.log(f"  got it at {size / 1e6 / (time.perf_counter() - started):.1f} MB/s")
        return path

    def _retry(self, action, attempts: int = 20):
        """Ride out network trouble (over an hour of it), but not errors that will not heal."""
        import errno

        for attempt in range(attempts):
            try:
                return action()
            except Exception as e:
                status = getattr(getattr(e, "response", None), "status_code", None)
                permanent = (
                    (status is not None and 400 <= status < 500 and status not in (408, 429))
                    or isinstance(e, (ValueError, TypeError))
                    or getattr(e, "errno", None) == errno.ENOSPC
                )
                if permanent or attempt == attempts - 1:
                    raise
                delay = min(300, 5 * 2**attempt)
                self.log(f"  {type(e).__name__}: {str(e)[:150]!r}; trying again in {delay}s")
                time.sleep(delay)
