"""Benchmark streaming on a Llama-shaped model with random weights (no download needed).

    python bench/synthetic.py make DIR [--layers 80]     # 80 layers = 70B shape, ~44 GB in q4
    python bench/synthetic.py run DIR --ram 4GB [--passes 3]

The output is gibberish; only speed and memory mean anything. Make the model bigger than
your free RAM, or the OS will serve it from its file cache and flatter the numbers.
"""

import argparse
import json
import time
from pathlib import Path

import psutil
import torch
from safetensors.torch import save_file
from transformers import LlamaConfig

from zoopllm import ZoopLLM, quant, skeleton
from zoopllm.cli import size


def make(args):
    out = Path(args.dir)
    out.mkdir(parents=True)
    LlamaConfig(
        architectures=["LlamaForCausalLM"], vocab_size=128256, hidden_size=8192,
        intermediate_size=28672, num_hidden_layers=args.layers, num_attention_heads=64,
        num_key_value_heads=8, max_position_embeddings=8192, tie_word_embeddings=False,
    ).save_pretrained(out)  # fmt: skip
    sk = skeleton.build(out)
    params = sum(p.numel() for p in sk.model.parameters())
    skeleton.quantize_modules(sk.model, sk.units)

    def fake(name, t):
        if name.endswith("q4"):
            return torch.randint(0, 256, t.shape, dtype=torch.uint8)
        if name.endswith("q4s"):
            scales = torch.zeros(t.shape, dtype=t.dtype)
            scales[:, :, 0], scales[:, :, 1] = 1e-3, -7.5e-3
            return scales
        return torch.ones(t.shape, dtype=t.dtype)

    units, layer = [], None
    for i, name in enumerate(sk.units):
        if layer is None or i == len(sk.units) - 1:
            layer = {k: fake(k, t) for k, t in sk.model.get_submodule(name).state_dict().items()}
        save_file(layer, out / f"unit-{i:04d}.safetensors")
        size_ = sum(t.nbytes for t in layer.values())
        units.append({"name": name, "file": f"unit-{i:04d}.safetensors", "bytes": size_})
    table = torch.randn(1024, 8192, dtype=torch.bfloat16).repeat(126, 1)[:128256]
    save_file({"weight": table.contiguous()}, out / "embed.safetensors")
    save_file({"model.norm.weight": torch.ones(8192, dtype=torch.bfloat16)}, out / "resident.safetensors")
    manifest = dict(format=1, quant="q4", embed=sk.embed, units=units)
    (out / "zoop.json").write_text(json.dumps(manifest))
    print(f"{params / 1e9:.1f}B parameters, {sum(u['bytes'] for u in units) / 1e9:.1f} GB")


def run(args):
    process = psutil.Process()
    started = time.perf_counter()
    with ZoopLLM(args.dir, ram=args.ram) as llm:
        s = llm.streamer
        print(f"loaded in {time.perf_counter() - started:.1f}s: {len(s.pinned)} units pinned, "
              f"{len(s.streamed)} streamed, {s.ram / 1e9:.2f} GB held", flush=True)  # fmt: skip
        disk, wait = psutil.disk_io_counters().read_bytes, s.wait_seconds
        started = last = time.perf_counter()
        n = 0
        for n, _ in enumerate(llm.generate(list(range(10, 26)), args.passes, lookahead=0), 1):
            now = time.perf_counter()
            print(f"pass {n}: {now - last:.1f}s, waited {s.wait_seconds - wait:.1f}s on disk", flush=True)
            last, wait = now, s.wait_seconds
        disk = psutil.disk_io_counters().read_bytes - disk
        total = time.perf_counter() - started
        print(f"streamed {llm.stats.bytes_read / 1e9:.1f} GB at {llm.stats.bytes_read / total / 1e9:.2f} GB/s; "
              f"{disk / 1e9:.1f} GB physically read from the drive")  # fmt: skip
        mem = process.memory_info()
        print(f"peak process RAM: {getattr(mem, 'peak_wset', mem.rss) / 1e9:.2f} GB")


p = argparse.ArgumentParser()
sub = p.add_subparsers(required=True)
a = sub.add_parser("make")
a.add_argument("dir")
a.add_argument("--layers", type=int, default=80)
a.set_defaults(func=make)
a = sub.add_parser("run")
a.add_argument("dir")
a.add_argument("--ram", type=size, default=size("4GB"))
a.add_argument("--passes", type=int, default=3)
a.set_defaults(func=run)
if __name__ == "__main__":
    args = p.parse_args()
    args.func(args)
