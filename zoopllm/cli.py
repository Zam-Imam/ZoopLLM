"""zoop split | progress | run | ui"""

import argparse
import re
import sys
import time
from pathlib import Path

UNITS = {"": 1, "K": 10**3, "M": 10**6, "G": 10**9, "T": 10**12}


def size(text: str) -> int:
    match = re.fullmatch(r"([\d.]+)\s*([KMGT]?)B?", text.strip(), re.IGNORECASE)
    if not match:
        raise argparse.ArgumentTypeError(f"not a size: {text!r} (try 4GB or 800MB)")
    return int(float(match[1]) * UNITS[match[2].upper()])


def _split(args):
    from .split import split_model

    dest = split_model(args.source, args.dest, q4=args.q4, log=lambda message: print(message, flush=True))
    print(f'Done. Try: zoop run {dest} "Hello" --ram 4GB')


def bar(have: int, total: int, width: int = 30) -> str:
    filled = int(width * have / total)
    return (
        f"[{'#' * filled}{'-' * (width - filled)}] {have / total:6.1%}  "
        f"{have / 1e9:.1f} of {total / 1e9:.1f} GB"
    )


def _progress(args):
    from .checkpoint import progress
    from .split import MANIFEST

    folder = Path(args.model)
    started, first = time.perf_counter(), None
    while not (folder / MANIFEST).exists():
        have, total = progress(folder / ".download")
        first = have if first is None else first
        line = bar(have, total)
        speed = (have - first) / max(time.perf_counter() - started, 1e-9)
        if speed > 0:
            left = (total - have) / speed
            line += f"  {speed / 1e6:.1f} MB/s, about {left // 3600:.0f}h {left % 3600 // 60:02.0f}m left"
        print("\r" + line.ljust(90), end="", flush=True)
        if args.once and first != have or args.once and time.perf_counter() - started > 10:
            return print()
        time.sleep(5)
    print("\nFinished: downloaded and converted.")


def _run(args):
    from transformers import AutoTokenizer

    from .engine import ZoopLLM

    sys.stdout.reconfigure(encoding="utf-8")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.chat_template and not args.raw:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": args.prompt}],
            tokenize=False,
            add_generation_prompt=True,
            **({"enable_thinking": False} if args.no_think else {}),
        )
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    else:
        ids = tokenizer(args.prompt)["input_ids"]

    with ZoopLLM(args.model, ram=args.ram) as llm:
        s = llm.streamer
        print(
            f"{len(s.pinned)} units in RAM, {len(s.streamed)} streamed, "
            f"{s.ram / 1e9:.2f} GB held",
            file=sys.stderr,
        )
        eos = llm.model.generation_config.eos_token_id
        stop = set(eos if isinstance(eos, list) else [eos]) | {tokenizer.eos_token_id}
        tokens, shown = [], ""
        for token in llm.generate(
            ids,
            args.max_new_tokens,
            args.temperature,
            args.top_p,
            args.seed,
            stop - {None},
            args.lookahead,
        ):
            tokens.append(token)
            text = tokenizer.decode(tokens, skip_special_tokens=True)
            if not text.endswith("\ufffd"):  # wait for the rest of a multi-byte character
                print(text[len(shown) :], end="", flush=True)
                shown = text
        print(flush=True)
        st = llm.stats
        print(
            f"prompt {st.prompt_tokens} tokens in {st.prefill_seconds:.1f}s | "
            f"{st.new_tokens} new in {st.passes} passes, {st.tokens_per_second:.2f} tok/s | "
            f"read {st.bytes_read / 1e9:.1f} GB, {st.wait_seconds:.1f}s waiting on disk",
            file=sys.stderr,
        )


def _ui(args):
    from .app import serve

    serve(Path(args.models), port=args.port, window=not args.no_window)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="zoop", description="Run LLMs bigger than your RAM.")
    commands = parser.add_subparsers(required=True)

    p = commands.add_parser("split", help="cut a Hugging Face model into per-layer files")
    p.add_argument("source", help="local checkpoint directory, or a repo id to download")
    p.add_argument("dest")
    p.add_argument("--q4", action="store_true", help="quantize to 4 bits (about 3x smaller)")
    p.set_defaults(func=_split)

    p = commands.add_parser("progress", help="watch a model that `zoop split` is downloading")
    p.add_argument("model", help="the folder it is being split into")
    p.add_argument("--once", action="store_true", help="print one line and exit")
    p.set_defaults(func=_progress)

    p = commands.add_parser("run", help="generate text")
    p.add_argument("model", help="directory made by `zoop split`")
    p.add_argument("prompt")
    p.add_argument("--ram", type=size, default=size("4GB"), help="budget for weights (4GB)")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.0, help="0 = always the likeliest")
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--seed", type=int)
    p.add_argument("--lookahead", type=int, default=8, help="tokens to guess ahead, 0 = off")
    p.add_argument("--no-think", action="store_true", help="skip the reasoning Qwen3 does first")
    p.add_argument("--raw", action="store_true", help="don't apply the chat template")
    p.set_defaults(func=_run)

    p = commands.add_parser("ui", help="open the chat window")
    p.add_argument("models", nargs="?", default="models", help="folder that holds your models")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-window", action="store_true", help="only start the server")
    p.set_defaults(func=_ui)

    args = parser.parse_args(argv)
    try:
        args.func(args)
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, MemoryError) as e:
        sys.exit(f"zoop: {e}")


if __name__ == "__main__":
    main()
