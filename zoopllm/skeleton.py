"""Build a Transformers model with no weights, and work out how to cut it into units."""

from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM

from .quant import QuantLinear, can_quantize


@contextmanager
def _params_on_meta():
    """Parameters take no memory; buffers (rotary frequencies etc.) are computed for real."""
    original = nn.Module.register_parameter

    def register(module, name, param):
        if param is not None and param.device.type != "meta":
            param = nn.Parameter(param.to("meta"), requires_grad=False)
        original(module, name, param)

    nn.Module.register_parameter = register
    try:
        yield
    finally:
        nn.Module.register_parameter = original


@dataclass
class Skeleton:
    model: nn.Module
    embed: str  # module name of the token embedding
    units: list[str]  # module names streamed in execution order: every layer, then the head


def build(path) -> Skeleton:
    config = AutoConfig.from_pretrained(path)
    with _params_on_meta():
        model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
    model.eval()

    names = {id(m): n for n, m in model.named_modules()}
    layers = getattr(model.base_model, "layers", None)
    head, embed = model.get_output_embeddings(), model.get_input_embeddings()
    if not isinstance(layers, nn.ModuleList) or head is None or embed is None:
        raise ValueError(f"{type(model).__name__} is not laid out as embed -> layers -> head")
    # Untie: the head gets its own copy on disk, so it can be streamed like a layer.
    if head.weight is embed.weight:
        head.weight = nn.Parameter(torch.empty_like(embed.weight), requires_grad=False)
    return Skeleton(model, names[id(embed)], [names[id(m)] for m in [*layers, head]])


def quantize_modules(model: nn.Module, units: list[str]) -> None:
    """Swap every Linear in the units for a (still empty) QuantLinear where possible."""
    for unit in units:
        root = model.get_submodule(unit)
        for name, module in list(root.named_modules()):
            if isinstance(module, nn.Linear) and can_quantize(module.weight.shape):
                model.set_submodule(f"{unit}.{name}" if name else unit, QuantLinear(module))
