"""Converting while downloading, against a fake Hub that can fail."""

import json
import shutil
from types import SimpleNamespace

import huggingface_hub
import pytest
import torch
from transformers import AutoModelForCausalLM, LlamaConfig, Qwen3Config

from zoopllm import checkpoint, split_model

BASE = dict(
    vocab_size=250, hidden_size=64, intermediate_size=96, num_hidden_layers=6,
    num_attention_heads=4, num_key_value_heads=2,
)  # fmt: skip


class FakeHub:
    def __init__(self, folder):
        self.folder = folder
        self.downloads, self.revisions = [], []
        self.failures = {}  # nth download -> exception
        self.most_shards = 0
        self.seen = []  # progress reported at the start of each download

    def model_info(self, repo, revision=None, files_metadata=False):
        self.revisions.append(revision)
        files = [SimpleNamespace(rfilename=f.name, size=f.stat().st_size)
                 for f in self.folder.iterdir()]  # fmt: skip
        return SimpleNamespace(sha=revision or "abc123", siblings=files)

    def snapshot_download(self, repo, revision, allow_patterns, local_dir):
        local_dir.mkdir(parents=True, exist_ok=True)
        for f in self.folder.glob("*.json"):
            shutil.copy(f, local_dir)

    def hf_hub_download(self, repo, filename, revision, local_dir):
        self.downloads.append(filename)
        self.seen.append(checkpoint.progress(local_dir) if (local_dir / ".progress").exists() else None)
        if error := self.failures.pop(len(self.downloads), None):
            raise error
        shutil.copy(self.folder / filename, local_dir)
        self.most_shards = max(self.most_shards, len(list(local_dir.glob("*.safetensors"))))


@pytest.fixture(params=["sharded", "tied", "single"])
def hub(request, tmp_path, monkeypatch):
    torch.manual_seed(0)
    config = (Qwen3Config(**BASE, head_dim=16, tie_word_embeddings=True)
              if request.param == "tied" else LlamaConfig(**BASE))  # fmt: skip
    model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
    size = "5GB" if request.param == "single" else "60KB"
    model.save_pretrained(tmp_path / "original", max_shard_size=size)
    fake = FakeHub(tmp_path / "original")
    fake.sharded = request.param != "single"
    fake.expected = split_model(tmp_path / "original", tmp_path / "expected", q4=True)
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: fake)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake.snapshot_download)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake.hf_hub_download)
    fake.slept = []
    monkeypatch.setattr(checkpoint.time, "sleep", fake.slept.append)
    return fake


def contents(folder):
    """Every file, byte for byte. The manifest also says where the model came from: left out."""
    files = {f.name: f.read_bytes() for f in folder.rglob("*") if f.is_file()}
    files["zoop.json"] = json.loads(files["zoop.json"])
    del files["zoop.json"]["source"]
    return files


def test_same_result_as_local_and_cleans_up(hub, tmp_path):
    out = split_model("org/model", tmp_path / "out", q4=True)
    assert contents(out) == contents(hub.expected)
    assert json.loads((out / "zoop.json").read_text())["source"] == "org/model"
    assert not (out / ".download").exists()
    assert len(hub.downloads) == len(set(hub.downloads))  # nothing fetched twice
    if hub.sharded:
        assert len(hub.downloads) > 5
        assert hub.most_shards < len(hub.downloads) / 2  # deleted along the way


def test_progress(hub, tmp_path):
    if not hub.sharded:
        pytest.skip("one file: progress starts once it has arrived")
    hub.failures = {4: KeyboardInterrupt()}
    with pytest.raises(KeyboardInterrupt):
        split_model("org/model", tmp_path / "out", q4=True)
    folder = tmp_path / "out" / ".download"
    sizes = [(hub.folder / f).stat().st_size for f in hub.downloads]
    total = sum(f.stat().st_size for f in hub.folder.glob("*.safetensors"))
    assert hub.seen == [(sum(sizes[:i]), total) for i in range(4)]
    partial = folder / ".cache/huggingface/download/x.incomplete"
    partial.parent.mkdir(parents=True)
    partial.write_bytes(b"1" * 100)
    assert checkpoint.progress(folder) == (sum(sizes[:3]) + 100, total)
    partial.unlink()
    split_model("org/model", tmp_path / "out", q4=True)
    assert hub.seen[4][0] <= sum(sizes[:3]) and hub.seen[4][0] > 0  # resumed, not reset


def test_rides_out_dropped_connections(hub, tmp_path):
    hub.failures = {1: ConnectionError("gone"), 2: TimeoutError("slow")}
    assert contents(split_model("org/model", tmp_path / "out", q4=True)) == contents(hub.expected)
    assert hub.slept == [5, 10]


def test_resumes_after_a_crash(hub, tmp_path):
    if not hub.sharded:
        pytest.skip("one file: nothing to resume")
    hub.failures = {4: KeyboardInterrupt()}
    with pytest.raises(KeyboardInterrupt):
        split_model("org/model", tmp_path / "out", q4=True)
    first = set(hub.downloads[:3])
    with pytest.raises(FileExistsError, match="unfinished split of org/model"):
        split_model("org/other", tmp_path / "out", q4=True)
    out = split_model("org/model", tmp_path / "out", q4=True)
    assert contents(out) == contents(hub.expected)
    assert hub.revisions[-1] == "abc123"  # the version it started with
    again = first & set(hub.downloads[4:])
    assert len(again) <= 1  # at most a shard whose layer was not finished


def test_gives_up_at_once_on_permanent_errors(hub, tmp_path):
    error = OSError("denied")
    error.response = SimpleNamespace(status_code=403)
    hub.failures = {1: error}
    with pytest.raises(OSError, match="denied"):
        split_model("org/model", tmp_path / "out", q4=True)
    assert hub.slept == []
