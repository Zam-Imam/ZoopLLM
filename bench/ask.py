"""Ask a real model questions and measure speed, memory and disk reads.

    python bench/ask.py MODEL RAM MAX_NEW_TOKENS QUESTION [QUESTION ...]

A question that is `@perplexity` scores the model on a page of the Python reference instead.
"""

import math
import sys
import time
from pydoc_data.topics import topics

import psutil
import torch
from transformers import AutoTokenizer

from zoopllm import ZoopLLM
from zoopllm.cli import size


def main(path, ram, max_new, *questions):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    tokenizer = AutoTokenizer.from_pretrained(path)
    started = time.perf_counter()
    with ZoopLLM(path, ram=size(ram)) as llm:
        s = llm.streamer
        total = sum(f.size for f in s.files)
        print(f"{path}: {total / 1e9:.1f} GB of layers, --ram {ram}: {len(s.pinned)} units pinned, "
              f"{len(s.streamed)} streamed, {s.ram / 1e9:.2f} GB held, "
              f"loaded in {time.perf_counter() - started:.0f}s")  # fmt: skip
        eos = llm.model.generation_config.eos_token_id
        stop = set(eos if isinstance(eos, list) else [eos])
        for question in questions:
            print(f"\nQ: {question}")
            if question == "@perplexity":
                ids = tokenizer(topics["naming"])["input_ids"][:512]
                started = time.perf_counter()
                logits, _ = llm.forward(torch.tensor([ids]))
                logp = torch.log_softmax(logits[0, :-1].float(), -1)
                loss = -logp.gather(1, torch.tensor(ids[1:])[:, None]).mean().item()
                print(f"perplexity {math.exp(loss):.3f} on {len(ids)} tokens, "
                      f"{time.perf_counter() - started:.0f}s")  # fmt: skip
                continue
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": question}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )  # fmt: skip
            ids = tokenizer(text, add_special_tokens=False)["input_ids"]
            answer = list(llm.generate(ids, int(max_new), stop=stop))
            print("A:", tokenizer.decode(answer, skip_special_tokens=True))
            st = llm.stats
            print(f"   prompt {st.prompt_tokens} tokens in {st.prefill_seconds:.1f}s; {st.new_tokens} "
                  f"new in {st.passes} passes, {st.decode_seconds / max(st.passes - 1, 1):.2f} s/pass, "
                  f"{st.tokens_per_second:.3f} tok/s; read {st.bytes_read / 1e9:.0f} GB, "
                  f"{st.wait_seconds:.0f}s waiting on disk")  # fmt: skip
    peak = psutil.Process().memory_info().peak_wset  # Windows only
    print(f"\npeak RAM of the process {peak / 1e9:.2f} GB")


main(*sys.argv[1:])
