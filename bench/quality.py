"""Compare split models with the original on real text.

    python bench/quality.py ORIGINAL SPLIT [SPLIT ...]

ORIGINAL is a repo id or folder. The text is the Python language reference that ships with Python.
"""

import math
import sys

import torch
from pydoc_data.topics import topics
from transformers import AutoModelForCausalLM, AutoTokenizer

from zoopllm import ZoopLLM

NAMES = ["import", "exceptions", "naming", "types", "try", "lambda", "typesmapping", "objects"]


def score(logits, ids):
    return torch.log_softmax(logits[0, :-1].float(), -1), torch.tensor(ids[1:])


@torch.inference_mode()
def main(original, *splits):
    tokenizer = AutoTokenizer.from_pretrained(original)
    reference = AutoModelForCausalLM.from_pretrained(original, dtype=torch.bfloat16).eval()
    texts = [tokenizer(topics[n])["input_ids"][:512] for n in NAMES if n in topics]
    base = [reference(torch.tensor([t])).logits for t in texts]
    count = sum(len(t) - 1 for t in texts)

    def loss(all_logits):
        total = 0.0
        for logits, ids in zip(all_logits, texts):
            logp, target = score(logits, ids)
            total -= logp.gather(1, target[:, None]).sum().item()
        return total / count

    print(f"{count} tokens; original perplexity {math.exp(loss(base)):.3f}")
    for path in splits:
        with ZoopLLM(path, ram=600_000_000) as llm:
            mine = [llm.forward(torch.tensor([t]))[0] for t in texts]
        same = all(torch.equal(a, b) for a, b in zip(base, mine))
        agree = sum((a.argmax(-1) == b.argmax(-1)).sum().item() for a, b in zip(base, mine))
        total = sum(len(t) for t in texts)
        print(f"{path}: perplexity {math.exp(loss(mine)):.3f}, same top token "
              f"{agree / total:.1%}, bit-identical: {same}")  # fmt: skip


main(*sys.argv[1:])
