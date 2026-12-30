"""Turn a Hugging Face checkpoint into one file per layer."""

import json
import os
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn

from . import skeleton
from .checkpoint import HubCheckpoint, LocalCheckpoint
from .quant import can_quantize, quantize
from .stream import TensorFile

MANIFEST = "zoop.json"
PARTIAL = "zoop.partial.json"  # exists while a split is unfinished: what it was splitting
FORMAT = 1


def split_model(source: str, dest: str, q4: bool = False, log=lambda message: None) -> Path:
    """Split `source` (a local checkpoint directory or a Hugging Face repo id) into `dest`.

    A repo is converted while it downloads and each piece is deleted once used, so the
    original never has to fit on disk. Run the same call again to resume after a failure.
    """
    dst = Path(dest)
    if (dst / MANIFEST).exists():
        raise FileExistsError(f"{dst} already holds a ZoopLLM model")
    local = Path(source).is_dir()
    job = {"source": str(Path(source).resolve()) if local else str(source), "q4": q4}
    resuming = (dst / PARTIAL).exists()
    revision = None
    if resuming:
        before = json.loads((dst / PARTIAL).read_text())
        revision = before.pop("revision")
        if before != job:
            raise FileExistsError(f"{dst} holds an unfinished split of {before['source']}")
        log("resuming an unfinished split")

    if local:
        ckpt = LocalCheckpoint(Path(source))
    else:
        ckpt = HubCheckpoint(str(source), dst / ".download", revision, log)
    sk = skeleton.build(ckpt.folder)

    shapes = {k: tuple(v.shape) for k, v in sk.model.state_dict().items()}
    head = sk.units[-1]
    alias = {}
    if f"{head}.weight" not in ckpt.where:  # tied: the checkpoint only has the embedding
        alias[f"{head}.weight"] = f"{sk.embed}.weight"
    missing = [k for k in shapes if alias.get(k, k) not in ckpt.where]
    if missing:
        raise ValueError(
            f"unsupported checkpoint: {len(missing)} expected tensors are missing, "
            f"e.g. {missing[:3]} (mixture-of-experts and multimodal models don't work yet)"
        )

    dst.mkdir(parents=True, exist_ok=True)
    have = sum(f.stat().st_size for f in dst.rglob("*.safetensors")) if resuming else 0
    need = sum(ckpt.sizes.values()) * (0.45 if q4 else 1.1) + ckpt.extra_bytes - have
    free = shutil.disk_usage(dst).free
    if free < need:
        raise OSError(f"need about {need / 1e9:.0f} GB free in {dst}, have {free / 1e9:.0f} GB")
    (dst / PARTIAL).write_text(json.dumps(job | {"revision": ckpt.revision}))

    linears = {f"{n}.weight" for n, m in sk.model.named_modules() if isinstance(m, nn.Linear)}

    def convert(names: list[str], prefix: str, quantized: bool) -> dict[str, torch.Tensor]:
        out = {}
        for name in names:
            tensor = ckpt.get(alias.get(name, name))
            if tuple(tensor.shape) != shapes[name]:
                raise ValueError(f"{name}: shape {tuple(tensor.shape)}, expected {shapes[name]}")
            key = name.removeprefix(prefix)
            if quantized and name in linears and can_quantize(tensor.shape):
                key = key.removesuffix("weight")
                out[key + "q4"], out[key + "q4s"] = quantize(tensor)
            else:
                out[key] = tensor.to(torch.bfloat16).contiguous().clone()
        return out

    # (file, tensors, prefix to strip, quantize?) in the order the checkpoint stores them
    embed = f"{sk.embed}.weight"
    parts = [("embed.safetensors", [embed], sk.embed + ".", False)]
    for i, unit in enumerate(sk.units):
        names = [k for k in shapes if k.startswith(unit + ".")]
        parts.append((f"unit-{i:04d}.safetensors", names, unit + ".", q4))
    used = {name for _, names, _, _ in parts for name in names}
    parts.append(("resident.safetensors", [k for k in shapes if k not in used], "", False))

    todo = [p for p in parts if not (resuming and (dst / p[0]).exists())]
    ckpt.plan([alias.get(n, n) for _, names, _, _ in todo for n in names])
    for filename, names, prefix, quantized in todo:
        temporary = dst / (filename + ".tmp")
        save_file(convert(names, prefix, quantized), temporary)
        os.replace(temporary, dst / filename)  # so a file with its final name is complete
        ckpt.done([alias.get(n, n) for n in names])
        log(f"[{parts.index((filename, names, prefix, quantized)) + 1}/{len(parts)}] {filename}")

    for f in ckpt.folder.iterdir():  # config and tokenizer
        if f.suffix in {".json", ".txt", ".model", ".jinja"} and "index" not in f.name:
            shutil.copy(f, dst / f.name)
    files = [f"unit-{i:04d}.safetensors" for i in range(len(sk.units))]
    units = [
        {"name": unit, "file": file, "bytes": TensorFile(dst / file).size}
        for unit, file in zip(sk.units, files)
    ]
    manifest = {
        "format": FORMAT,
        "source": job["source"],
        "quant": "q4" if q4 else None,
        "embed": sk.embed,
        "units": units,
    }
    (dst / MANIFEST).write_text(json.dumps(manifest, indent=1))  # last: marks it complete
    (dst / PARTIAL).unlink()
    ckpt.close()
    return dst
