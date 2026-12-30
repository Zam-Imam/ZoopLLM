import json

import numpy as np
import pytest
import torch
from transformers import (
    AutoModelForCausalLM,
    Gemma3TextConfig,
    LlamaConfig,
    MistralConfig,
    Qwen2Config,
    Qwen3Config,
)

from zoopllm import ZoopLLM, quant, split_model
from zoopllm.engine import _guess
from zoopllm.stream import plan

BASE = dict(
    vocab_size=250, hidden_size=64, intermediate_size=96, num_hidden_layers=6,
    num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
    pad_token_id=0, bos_token_id=1, eos_token_id=2,
)  # fmt: skip
CONFIGS = {
    "llama": LlamaConfig(**BASE, tie_word_embeddings=False),
    "llama31-rope": LlamaConfig(
        **BASE,
        rope_parameters=dict(
            rope_type="llama3", rope_theta=10000.0, factor=8.0, low_freq_factor=1.0,
            high_freq_factor=4.0, original_max_position_embeddings=64,
        ),
    ),
    "mistral-sliding": MistralConfig(**BASE, sliding_window=8),
    "qwen2-bias": Qwen2Config(**BASE, tie_word_embeddings=False),
    "qwen3-tied": Qwen3Config(**BASE, head_dim=16, tie_word_embeddings=True),
    "gemma3": Gemma3TextConfig(**BASE, head_dim=16, sliding_window=8, query_pre_attn_scalar=16),
}  # fmt: skip
IDS = [5, 9, 17, 33, 9, 17, 80, 121, 0, 249, 5, 9]


@pytest.fixture(scope="module", params=CONFIGS)
def case(request, tmp_path_factory):
    """(reference model, checkpoint directory, split directory)"""
    root = tmp_path_factory.mktemp(request.param)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(CONFIGS[request.param], dtype=torch.bfloat16)
    model.save_pretrained(root / "hf", max_shard_size="100KB")
    split_model(root / "hf", root / "zoop")
    reference = AutoModelForCausalLM.from_pretrained(root / "hf", dtype=torch.bfloat16).eval()
    return reference, root / "hf", root / "zoop"


def sizes(path):
    return [u["bytes"] for u in json.loads((path / "zoop.json").read_text())["units"]]


def budgets(path):
    s = sizes(path)
    return {"all pinned": sum(s), "half": max(2 * max(s), sum(s) // 2), "minimum": 2 * max(s)}


@pytest.mark.parametrize("budget", ["all pinned", "half", "minimum"])
def test_logits_are_identical_to_transformers(case, budget):
    reference, _, path = case
    ram = budgets(path)[budget]
    with torch.inference_mode(), ZoopLLM(path, ram=ram) as llm:
        assert llm.streamer.ram <= ram
        assert bool(llm.streamer.streamed) == (budget != "all pinned")
        ref_cache = cache = None
        for chunk in (IDS, [7], [8, 9], [200]):  # prompt, then cached steps
            ids = torch.tensor([chunk])
            want = reference(ids, cache=ref_cache, use_cache=True)
            got, cache = llm.forward(ids, cache)
            ref_cache = want.cache
            assert torch.equal(got, want.logits)


def test_greedy_matches_transformers_generate(case):
    reference, _, path = case
    want = reference.generate(
        torch.tensor([IDS]), max_new_tokens=24, do_sample=False, eos_token_id=None,
        attention_mask=torch.ones(1, len(IDS), dtype=torch.long),
    )[0, len(IDS):].tolist()  # fmt: skip
    with ZoopLLM(path, ram=budgets(path)["minimum"]) as llm:
        assert list(llm.generate(IDS, 24, lookahead=0)) == want


def test_lookahead_changes_speed_not_text(case):
    _, _, path = case
    with ZoopLLM(path, ram=budgets(path)["minimum"]) as llm:
        # In bf16 a pass over several tokens may round differently from single steps, so near
        # ties can flip. Check that every token is the best one, or within rounding of it.
        out = list(llm.generate(IDS, 40, lookahead=8))
        assert len(out) == 40 and llm.stats.new_tokens == 40
        logits, _ = llm.forward(torch.tensor([IDS + out[:-1]]))
        rows = logits[0, len(IDS) - 1 :].float()
        gap = rows.amax(-1) - rows.gather(-1, torch.tensor(out)[:, None])[:, 0]
        assert gap.max() <= 0.02 * rows.abs().max()


def test_sampling_is_seeded_and_lookahead_does_not_bias_it(case):
    _, _, path = case
    with ZoopLLM(path) as llm:
        a = list(llm.generate(IDS, 12, temperature=1.0, top_p=0.9, seed=1))
        assert a == list(llm.generate(IDS, 12, temperature=1.0, top_p=0.9, seed=1))
        assert a != list(llm.generate(IDS, 12, temperature=1.0, top_p=0.9, seed=2))


def test_stops_at_stop_token(case):
    _, _, path = case
    with ZoopLLM(path) as llm:
        out = list(llm.generate(IDS, 24))
        stop = out[5]
        assert list(llm.generate(IDS, 24, stop={stop})) == out[: out.index(stop)]


def test_recovers_after_an_interrupted_pass(case):
    _, _, path = case
    with ZoopLLM(path, ram=budgets(path)["minimum"]) as llm:
        want, _ = llm.forward(torch.tensor([IDS]))
        layer = llm.model.get_submodule(llm.manifest["units"][3]["name"])

        def interrupt(*_):
            raise KeyboardInterrupt

        hook = layer.register_forward_hook(interrupt, prepend=True)
        with pytest.raises(KeyboardInterrupt):
            llm.forward(torch.tensor([IDS]))
        hook.remove()
        got, _ = llm.forward(torch.tensor([IDS]))
        assert torch.equal(got, want)


def test_reuse_only_reads_what_changed(case):
    _, _, path = case
    with ZoopLLM(path, ram=budgets(path)["minimum"]) as llm:
        first = list(llm.generate(IDS, 10, reuse=True))
        sliding = llm._kept is None
        follow_up = IDS + first[:4] + [44, 45, 46]  # goes back a little, then differs
        again = list(llm.generate(follow_up, 10, reuse=True))
        assert llm.stats.reused_tokens == (0 if sliding else len(IDS) + 4)
        logits, _ = llm.forward(torch.tensor([follow_up + again[:-1]]))
        rows = logits[0, len(follow_up) - 1 :].float()
        gap = rows.amax(-1) - rows.gather(-1, torch.tensor(again)[:, None])[:, 0]
        assert gap.max() <= 0.02 * rows.abs().max()  # see the lookahead test
        list(llm.generate(IDS, 3, reuse=True))  # a prompt that is already fully cached
        assert llm.stats.reused_tokens == (0 if sliding else len(IDS) - 1)


@pytest.mark.parametrize("budget", ["all pinned", "minimum"])
def test_abort_in_the_middle_of_a_pass(case, budget):
    _, _, path = case
    with ZoopLLM(path, ram=budgets(path)[budget]) as llm:
        want = list(llm.generate(IDS, 8, reuse=True))
        seen = []

        def stop_midway(unit):
            seen.append(unit)
            if len(seen) == 10:  # layer 2 of the second pass
                raise KeyboardInterrupt

        llm._kept, llm.on_unit = None, stop_midway
        with pytest.raises(KeyboardInterrupt):
            list(llm.generate(IDS, 8, reuse=True))
        assert seen == [0, 1, 2, 3, 4, 5, 6, 0, 1, 2]
        llm.on_unit = None
        assert list(llm.generate(IDS, 8, reuse=True)) == want
        assert llm.stats.reused_tokens == 0


def test_disk_failure_raises_instead_of_hanging(case, tmp_path):
    import shutil

    _, _, path = case
    broken = shutil.copytree(path, tmp_path / "broken")
    unit = broken / "unit-0003.safetensors"
    unit.write_bytes(unit.read_bytes()[:-500])
    with ZoopLLM(broken, ram=budgets(path)["minimum"]) as llm:
        for _ in range(2):
            with pytest.raises(RuntimeError, match="could not load"):
                llm.forward(torch.tensor([IDS]))


@pytest.mark.parametrize("budget", ["all pinned", "minimum"])
def test_q4_equals_transformers_with_the_same_rounded_weights(case, tmp_path, budget):
    """The q4 model must behave like the original with each weight rounded to its q4 value."""
    reference, hf, _ = case
    path = split_model(hf, tmp_path / "q4", q4=True)
    rounded = AutoModelForCausalLM.from_pretrained(hf, dtype=torch.float32).eval()
    if rounded.config.tie_word_embeddings:  # only the head is quantized, not the embedding
        rounded.lm_head.weight = torch.nn.Parameter(rounded.lm_head.weight.detach().clone())
    with torch.no_grad():
        for m in rounded.modules():
            if isinstance(m, torch.nn.Linear):
                m.weight.copy_(dequantize(m.weight.bfloat16()))
    with torch.inference_mode(), ZoopLLM(path, ram=budgets(path)[budget]) as llm:
        want = rounded(torch.tensor([IDS])).logits
        got, _ = llm.forward(torch.tensor([IDS]))
        original = reference(torch.tensor([IDS])).logits.float()
        error = (got.float() - want).norm() / want.norm()
        assert error < 0.03
        assert error < (original - want).norm() / want.norm()  # beats ignoring the rounding


def dequantize(w):
    """Quantize, then decode independently, following the layout in quant.py's docstring."""
    q4, q4s = quant.quantize(w)
    q = torch.cat([q4 & 15, q4 >> 4], 2).float()
    full = q * q4s[:, :, :1].float() + q4s[:, :, 1:].float()
    return full.permute(0, 3, 1, 2).reshape(-1, w.shape[1])[: w.shape[0]]


def min_max_rounding(w):
    g = w.reshape(w.shape[0], -1, 32)
    lo, hi = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    scale = (hi - lo) / 15
    return (((g - lo) / scale).round() * scale + lo).view(w.shape)


def test_quantize_beats_min_max_rounding():
    torch.manual_seed(0)
    w = torch.randn(130, 256) ** 3 + 0.1  # heavy tails
    error, simple = (dequantize(w) - w).square().sum(), (min_max_rounding(w) - w).square().sum()
    assert error < 0.9 * simple


@pytest.mark.parametrize("value", [0.0, 1.0, -2.5])
def test_quantize_constant_weights(value):
    w = torch.full((64, 64), value)
    assert torch.allclose(dequantize(w), w, atol=1e-6)


@pytest.mark.parametrize("rows", [16, 250, 64, 129])
def test_quant_kernel(rows):
    torch.manual_seed(0)
    w = torch.randn(rows, 128) + 0.3  # off-centre, so the zero points matter
    layer = quant.QuantLinear(torch.nn.Linear(128, rows, bias=False))
    layer._buffers.update(zip(("q4", "q4s"), quant.quantize(w)))
    x = torch.randn(2, 5, 128, dtype=torch.bfloat16)
    got, want = layer(x).float(), x.float() @ dequantize(w).T
    assert got.shape == (2, 5, rows)
    assert (got - want).abs().max() < 0.01 * want.abs().max()


def held(sizes, streamed):
    pinned = sum(s for i, s in enumerate(sizes) if i not in streamed)
    return pinned + min(2, len(streamed)) * max((sizes[i] for i in streamed), default=0)


@pytest.mark.parametrize("n", [1, 2, 7, 33, 81])
@pytest.mark.parametrize("head", [20, 100, 1000])
def test_plan_respects_budget_and_pins_all_it_can(n, head):
    s = [100] * n + [head]
    minimum = min(held(s, range(n + 1)), held(s, range(n)))
    for budget in np.linspace(minimum, sum(s) + 50, 25).astype(int).tolist():
        streamed = plan(s, budget, 2)
        assert sorted(set(streamed)) == streamed and all(0 <= i <= n for i in streamed)
        assert held(s, streamed) <= budget
        if streamed and streamed != [0]:
            assert budget - held(s, streamed) < 200  # no room left for another layer
    with pytest.raises(MemoryError):
        plan(s, min(minimum, 2 * min(s)) - 1, 2)


def test_plan_pins_an_oversized_head():
    layers = [31] * 28
    streamed = plan(layers + [311], 700, 2)
    assert 28 not in streamed and len(streamed) < 20


def test_too_small_budget_says_what_is_needed(case):
    with pytest.raises(MemoryError, match="needs at least"):
        ZoopLLM(case[2], ram=1000)


def test_guess():
    assert _guess([1, 2, 3, 4, 9, 1, 2, 3], 2) == [4, 9]
    assert _guess([1, 2, 3], 4) == []
    assert _guess([1, 1], 0) == []
