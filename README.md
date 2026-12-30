# ZoopLLM

Run AI models that are bigger than your memory, on an ordinary laptop, without an NVIDIA graphics card.

A language model is a stack of layers that run one after another. ZoopLLM keeps only some of them in
memory and reads the rest from disk while the model runs. In return for speed, a model needs far
less RAM: **Qwen3-32B, a 65.5 GB download, ran on a laptop in 4.4 GB of RAM.**

![The chat window answering a follow-up question with Qwen3-32B](docs/chat-window.jpg)

*Qwen3-32B answering a follow-up. The coloured line is the model working through its 65 layers for the
next word: gold layers stay in memory, blue ones come from disk.*

## What it can do

**Run big models in little memory**
- You set a memory limit. As many layers as fit stay in RAM, and the rest are streamed.
- Models can be compressed to 4-bit, about a third of their original size.
- Runs on the processor alone.
- Everything happens on your computer, and nothing you type leaves it.

**Chat window**
- Opens in its own window, with light and dark mode.
- Remembers the conversation, and saves your chats between sessions.
- Questions queue up: ask several, close the window, and read the answers later.
- Stop, Continue and Try again. Stop works in the middle of a word (measured: 0.2 s).
- Optional "Think first" mode for models that can reason, such as Qwen3.
- Shows the memory in use, suggests a better limit when there is one, and can free memory at once.

**Downloads**
- Fetches models from huggingface.co and compresses them on the way, so the original never has to fit on
  your disk.
- Shows progress, and continues where it stopped after an interruption.

**Command line and Python**
- `zoop split`, `zoop run`, `zoop progress` and `zoop ui`, or `from zoopllm import ZoopLLM`.

## When to use something else

If a model fits comfortably in your memory, an app like Ollama or LM Studio is the better choice. ZoopLLM
is for models that don't fit, or for when you want to keep your memory for other things. It is slow: with
Qwen3-32B, expect roughly 3 to 24 seconds per word.

## Install

You need Python 3.10 or newer. In this folder:

    python -m venv env
    env\Scripts\activate
    pip install -e .

Keep the folder's path short: on Windows, Numba fails to load from very long paths. It was built and
tested on Windows 11 only.

## Chat window

    zoop ui models

This opens the window (in Edge or Chrome; otherwise a browser tab) with the models in the `models` folder.
"Add a model" in the model menu downloads one.

- A model stays in memory for 10 minutes after its last answer, so that a follow-up starts quickly.
  "Free memory now" at the bottom left gives the memory back at once.
- ZoopLLM quits about 10 seconds after its last window is closed, or once any questions and downloads
  are finished.
- Chats are kept in a `data` folder beside the models folder if there is one, else in `.zoopllm` in your
  home folder.
- The window is served by a small web server that other computers can't reach.
- `zoop-ui FOLDER` does the same without a console window. Use it for a desktop shortcut.

## Command line

    zoop split Qwen/Qwen3-0.6B models/qwen --q4      # repo id (downloads) or a local folder
    zoop run models/qwen "Why is the sky blue?" --ram 4GB --no-think

`--no-think` skips the long reasoning that Qwen3 models write before answering. For big models, also raise
`--max-new-tokens` (default 128) if answers get cut off. `--ram` covers the model's layers and the streaming
buffers. The conversation's memory (KV cache) and PyTorch come on top.

Converting while downloading needs disk space for the result plus two pieces of the original: about 38 GB
free for Qwen3-32B, which ends up as 21 GB. If it is interrupted, run the same command again. To watch it
from another terminal:

    zoop progress models/qwen3-32b

From Python:

    from zoopllm import ZoopLLM
    with ZoopLLM("models/qwen", ram=4_000_000_000) as llm:
        for token in llm.generate([1, 2, 3], max_new_tokens=20):
            print(token)

## Test results

Measured in December 2026 on one laptop: Ryzen 7 8840HS, 32 GB RAM, Windows 11, no NVIDIA card, and an
NVMe drive that reads about 0.8 GB/s uncached. A token is a word or part of one.

### Qwen3-32B: a big model in little memory

65.5 GB original, 20 GB of layers in 4-bit (21 GB on disk with everything else).

| Memory limit | Most RAM used | Time per token | Situation |
|---|---|---|---|
| 4 GB | 4.36 GB | 22 s | first run, read from the drive |
| 4 GB | 4.41 GB | 3.1 s | later run, with about 21 GB of RAM free |
| 4 GB | 4.8 GB | 24 s | chat window, with about 19 GB of RAM free |
| 12 GB | 12.34 GB | 8.1 s | |
| 15 GB | 15.3 GB | 8.1 s | chat window, with about 19 GB of RAM free |

**Why the same limit can be 7 times faster:** Windows keeps recently read files in RAM that nobody else is
using, and gives it back when a program asks. In the 3.1 s run, 1,257 GB of layer reads needed only 20 GB
from the drive. That works only if the whole model fits in the spare RAM. If it falls short, even by a
little, nearly every layer comes from the drive each time, and it pays to raise the limit instead. The
chat window works this out and suggests one.

**Are its answers any good?**
- Right on simple facts (the capitals of Australia and Japan).
- Right on a small algebra problem that Qwen3-0.6B got wrong, with the same text at a 4 GB and a 12 GB limit
  (compared over the 80 tokens that the 12 GB run produced).
- Perplexity on 512 tokens of the Python reference (lower is better): **2.98**, against 13.12 for the
  uncompressed Qwen3-0.6B.
- In a sample of converted layers, the output was within about 7% of the original layers' output, as expected
  for 4-bit. The original 32B doesn't fit in this laptop's RAM, so what that costs in quality is unknown.

**Download and conversion:** 6 h 20 min for 65.5 GB at about 3 MB/s, limited by the internet connection.

### Bigger than all of the RAM: a 70B-sized model

Random numbers instead of a trained model, 43 GB in 4-bit, 4 GB limit. Run with an early version.

| | |
|---|---|
| Peak RAM used | 4.3 GB |
| Time per token | 51-57 s |
| of which not waiting on the disk | about 2 s once warm |

No real model of this size has been run yet. Qwen2.5-72B-Instruct has a layout ZoopLLM supports, but it has
not been downloaded.

### Qwen3-0.6B: accuracy and speed on a small model

Full precision gives **exactly** the same numbers as the original in Hugging Face Transformers, bit for bit.
4-bit costs some quality, on 3,627 tokens of the Python reference (`bench/quality.py`):

| Version | Perplexity (lower is better) | Same top token as original |
|---|---|---|
| Original | 11.66 | - |
| Full precision | 11.66 (bit-identical) | 100% |
| 4-bit, simple rounding | 13.73 | - |
| 4-bit, as used here | 13.03 | 81% |

| Version | Memory limit | Layers held in RAM | Speed |
|---|---|---|---|
| Original in Transformers | - | all | 12.4 tokens/s |
| Full precision | 4 GB | 1.19 GB (all) | 12.7 tokens/s |
| Full precision | 700 MB | 0.69 GB | 7.7 tokens/s |
| Full precision | 400 MB | 0.37 GB | 5.9 tokens/s |
| 4-bit | 4 GB | 0.37 GB (all) | 15.7 tokens/s |
| 4-bit | 150 MB | 0.15 GB | 11.3 tokens/s |

One short prompt each. The files of a model this small stay in Windows' cache, so streaming looks better here
than it does for a big model. Don't rely on this model for facts: even the original favours "Verona" as the
capital of Italy.

### Chat window

| Check | Result |
|---|---|
| Stop in the middle of a pass (32B) | 0.2 s |
| "Free memory now" (32B, 12 GB limit) | 12.3 GB down to 0.5 GB |
| Opening from the icon | 4 to 6 s |
| Closing the window while idle | gone after 10.5 s |
| Closing the window during an answer | finished, saved, then quit |

### Automated tests

146 pass and 2 are skipped because they don't apply. They check, among other things, that full-precision
output is bit-identical to Transformers at every memory limit, that 4-bit output matches Transformers running
the same rounded weights, that an interrupted download ends in the same files, and that other websites can't
use the chat window's server.

    pip install -e .[dev]
    pytest

`bench/ask.py` and `bench/quality.py` reproduce the measurements on real models (`ask.py` on Windows only),
and `bench/synthetic.py` the one with random numbers.

## How it works

- **Split** (`split.py`): one file per layer, in bf16 or 4-bit. Tied output heads get their own copy.
- **Download** (`checkpoint.py`): one shard at a time over plain HTTP, from a pinned revision, with
  retries. At most two shards are needed at once, since a layer can straddle them.
- **Stream** (`stream.py`): layers run in a fixed cycle, so an ordinary cache would always evict the
  one needed next. Instead, as many layers as fit are pinned for good and the rest go through two
  reused buffers, filled by a background thread while the CPU computes. Oversized units, often the
  output head, are pinned first so they do not inflate the buffers.
- **4-bit maths** (`quant.py`): a Numba kernel multiplies directly from the on-disk form.
- **Lookahead** (`engine.py`): a pass over the disk costs about the same for 1 token or 8, so likely
  next tokens are guessed from repeats in the text and checked together. Every token is still chosen by
  the model. It helps with repetitive text and does little for new text (46 tokens in 43 passes in one test).
- **Chat window** (`app.py`, `ui.html`): a small local web server. One thread owns the model, and the KV
  cache is kept between questions so a follow-up only reads what is new.
- The model code itself comes from Transformers, run with its weights swapped in and out.

The idea of running a model layer by layer from disk is the one behind
[AirLLM](https://github.com/lyogavin/airllm). ZoopLLM is a separate implementation of it for CPUs.

## Limits

- Text-only, dense models laid out as embedding, layers, head. Tested with real Qwen3 models and small random
  Llama, Mistral, Qwen2, Qwen3 and Gemma 3 ones. No mixture-of-experts or multimodal models.
- CPU only, and tested on one Windows laptop.
- One answer at a time (the chat window queues questions).
- Long chats and documents are untested. They get slower and use more memory: by calculation, about 0.26 GB per
  1,000 tokens with Qwen3-32B.
- Downloading a model from inside the chat window has been tested only with stand-ins. The same download from the
  command line is how Qwen3-32B was fetched.

## Licence

ZoopLLM is under the [MIT licence](LICENSE). The models you download have their own licences: check them on
huggingface.co.
