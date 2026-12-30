"""The chat window: a small web server for this computer only, and the page ui.html.

One worker thread owns the model and answers questions in the order they were asked. The page
polls `/api/state` and draws what it gets, so it can be closed and reopened at any time.
"""

import gc
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import psutil

from .checkpoint import progress
from .split import MANIFEST, PARTIAL
from .stream import plan

PORT = 8765
IDLE_UNLOAD = 600  # seconds without a question before the model's memory is given back
CLOSED_EXIT = 10  # seconds after the last window closes before the server exits
SILENT = 300  # seconds without a sign of life before a window counts as closed
SPARE_CACHED = 2_000_000_000  # room needed besides the model for its files to stay cached
SPARE_PINNED = 4_000_000_000  # memory to leave for everything else when suggesting a limit
HERE = Path(__file__).parent
DEFAULTS = {"model": None, "ram_gb": 4, "max_tokens": 300, "think": False, "theme": "auto"}
BUSY = ("waiting", "loading", "reading", "writing")


class Cancelled(Exception):
    pass


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data), encoding="utf-8")
    temporary.replace(path)


def home_for(models: Path) -> Path:
    """Where chats and settings live: a `data` folder beside the models if there is one."""
    beside = models.resolve().parent / "data"
    if os.environ.get("ZOOPLLM_HOME"):
        return Path(os.environ["ZOOPLLM_HOME"])
    return beside if beside.is_dir() else Path.home() / ".zoopllm"


def without_thinking(text: str) -> str:
    return re.sub(r"^\s*<think>.*?(</think>|$)", "", text, flags=re.DOTALL).strip()


class Runner:
    """The loaded model. Kept between questions, replaced when the model or budget changes."""

    def __init__(self, path: Path, ram: int):
        from transformers import AutoTokenizer

        from .engine import ZoopLLM

        self.key = (path, ram)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.llm = ZoopLLM(path, ram=ram)
        config = path / "generation_config.json"
        config = json.loads(config.read_text()) if config.exists() else {}
        eos = config.get("eos_token_id", self.llm.model.generation_config.eos_token_id)
        self.stop = {*(eos if isinstance(eos, list) else [eos]), self.tokenizer.eos_token_id} - {None}
        sampled = config.get("do_sample", False)
        self.temperature = config.get("temperature", 1.0) if sampled else 0.0
        self.top_p = config.get("top_p", 1.0) if sampled else 1.0
        self.longest = getattr(self.llm.model.config, "max_position_embeddings", 1 << 30)
        self.units = len(self.llm.manifest["units"])
        self.pinned = sorted(self.llm.streamer.pinned)

    def answer(self, messages: list[dict], begun: str, max_tokens: int, think: bool, on_unit):
        """Yield the whole answer so far after each token. `begun` is text to carry on from."""
        tk = self.tokenizer
        if tk.chat_template:
            prompt = tk.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=think
            )
            ids = tk(prompt, add_special_tokens=False)["input_ids"]
        else:
            ids = tk("\n\n".join(m["content"] for m in messages))["input_ids"]
        tokens = tk(begun, add_special_tokens=False)["input_ids"] if begun else []
        ids = ids + tokens
        if len(ids) + max_tokens > self.longest:
            raise ValueError("This chat is too long for the model. Start a new chat.")
        self.llm.on_unit = on_unit
        for token in self.llm.generate(
            ids, max_tokens, self.temperature, self.top_p, stop=self.stop, reuse=True
        ):
            tokens.append(token)
            yield tk.decode(tokens, skip_special_tokens=True)

    def close(self):
        self.llm.close()


class App:
    def __init__(self, models: Path, home: Path, runner=Runner):
        self.models, self.home, self.make_runner = models, home, runner
        self.lock = threading.RLock()
        self.wake = threading.Condition(self.lock)
        self.chats: dict[str, dict] = {}
        self.queue: list[tuple[dict, dict]] = []  # (chat, reply) waiting for the worker
        self.current: tuple[dict, dict] | None = None
        self.cancelled = self.closing = False
        self.unit = 0
        self.runner = None
        self.downloads: dict[str, dict] = {}  # folder name -> process and first reading
        self.windows: dict[str, int] = {}  # open windows -> seconds since each last asked for something
        self.left: set[str] = set()  # windows that said they were closing
        self.opened = False  # has there been a window yet?
        self.alone = 0  # seconds without any window, answer or download
        self._scanned, self._models, self._partial = -1e9, [], []

        try:
            self.settings = DEFAULTS | json.loads((home / "settings.json").read_text())
        except (OSError, ValueError):
            self.settings = dict(DEFAULTS)
        for f in (home / "chats").glob("*.json"):
            try:
                chat = json.loads(f.read_text(encoding="utf-8"))
                for m in chat["messages"]:
                    if m.get("state") in BUSY:  # the app was closed in the middle of it
                        m["state"] = "stopped"
                self.chats[chat["id"]] = chat
            except (ValueError, KeyError):
                continue  # leave a damaged file alone
        self.worker = threading.Thread(target=self._work, daemon=True)
        self.worker.start()

    # ---- models and downloads

    def scan(self):
        if time.monotonic() - self._scanned < 2:
            return
        ready, partial = [], []
        for folder in sorted(self.models.iterdir()) if self.models.is_dir() else []:
            try:
                if (folder / MANIFEST).exists():
                    m = json.loads((folder / MANIFEST).read_text())
                    sizes = [u["bytes"] for u in m["units"]]
                    source = re.split(r"[\\/]", m.get("source") or folder.name)[-1]
                    ready.append({"id": folder.name, "name": source, "bits": 4 if m["quant"] else 16,
                                  "bytes": sum(sizes), "sizes": sizes})  # fmt: skip
                elif (folder / PARTIAL).exists() or folder.name in self.downloads:
                    partial.append(self._download_state(folder))
            except (OSError, ValueError, KeyError):
                continue  # half-written or not ours
        listed = {p["id"] for p in partial} | {r["id"] for r in ready}
        partial += [self._download_state(self.models / d) for d in self.downloads if d not in listed]
        ready.sort(key=lambda m: -m["bytes"])
        self._models, self._partial, self._scanned = ready, partial, time.monotonic()
        if self.settings["model"] not in {m["id"] for m in ready}:
            self.settings["model"] = ready[0]["id"] if ready else None

    def _download_state(self, folder: Path) -> dict:
        job = self.downloads.get(folder.name)
        try:
            source = json.loads((folder / PARTIAL).read_text())["source"]
        except (OSError, ValueError):
            source = job["repo"] if job else folder.name
        try:
            have, total = progress(folder / ".download")
        except (OSError, ValueError):
            have, total = 0, None
        active = bool(job) and job["process"].poll() is None
        state = {"id": folder.name, "name": source.split("/")[-1], "repo": source, "have": have,
                 "total": total, "active": active, "left": None, "error": None}  # fmt: skip
        if active and total:
            if job["first"] is None:
                job["first"] = (time.monotonic(), have)
            seconds, gained = time.monotonic() - job["first"][0], have - job["first"][1]
            if seconds > 10 and gained > 0:
                state["left"] = (total - have) / (gained / seconds)
        elif job and not active and not job["paused"] and job["process"].returncode:
            lines = job["log"].read_text(encoding="utf-8", errors="replace").strip().splitlines()
            state["error"] = lines[-1].removeprefix("zoop: ")[:300] if lines else "It stopped."
        return state

    def model(self, name: str) -> dict:
        self.scan()
        for m in self._models:
            if m["id"] == name:
                return m
        raise ValueError("That model is not in the models folder any more.")

    def preview(self, name: str, ram_gb: float) -> dict:
        """What a memory limit would mean: which layers stay in memory, and if more would help.

        The rest of the model is read from its files for every token. Windows keeps those in
        spare memory if all of them fit there. If not, nearly every read goes to the disk (they
        are read in a cycle, so each is dropped just before it is needed again), and then it
        pays to give the model as much memory as the computer can spare.
        """
        sizes = self.model(name)["sizes"]
        try:
            streamed = plan(sizes, int(ram_gb * 1e9), 2)
        except MemoryError as e:
            return {"error": str(e)}
        pinned = [i for i in range(len(sizes)) if i not in set(streamed)]
        buffers = min(2, len(streamed)) * max((sizes[i] for i in streamed), default=0)
        room = psutil.virtual_memory().available + psutil.Process().memory_info().rss
        cached, better = sum(sizes) + SPARE_CACHED <= room, None
        if streamed and not cached:
            better = min(int((room - SPARE_PINNED) / 1e9), -int(-sum(sizes) // 1e9))
        return {"units": len(sizes), "pinned": pinned, "room": room, "cached": cached,
                "held": sum(sizes[i] for i in pinned) + buffers,
                "better": better if better and better > ram_gb else None}  # fmt: skip

    def look_up(self, repo: str) -> dict:
        from huggingface_hub import HfApi

        repo = re.sub(r"^https?://huggingface\.co/", "", repo.strip()).strip("/")
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
            raise ValueError("Type the model as owner/name, for example Qwen/Qwen3-8B.")
        try:
            info = HfApi().model_info(repo, files_metadata=True)
        except Exception as e:
            code = getattr(getattr(e, "response", None), "status_code", None)
            if code in (401, 403, 404):
                raise ValueError(f"Hugging Face has no public model called {repo}.") from e
            raise ValueError("Couldn't reach Hugging Face. Check your internet connection.") from e
        if info.gated:
            raise ValueError("This model needs a Hugging Face account that has accepted its terms.")
        shards = [s.size or 0 for s in info.siblings if s.rfilename.endswith(".safetensors")]
        if not shards:
            raise ValueError("This model has no .safetensors files, so ZoopLLM can't use it.")
        self.models.mkdir(parents=True, exist_ok=True)
        return {"repo": repo, "download": sum(shards), "need": sum(shards) * 0.45 + 2 * max(shards),
                "free": shutil.disk_usage(self.models).free}  # fmt: skip

    def download(self, repo: str) -> None:
        """Start or resume a download, in its own process so that it can't slow the chat down."""
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
            raise ValueError("Type the model as owner/name.")
        name = next((p["id"] for p in self._partial if p["repo"] == repo), None)
        name = name or repo.split("/")[1].lower().strip(".") + "-q4"
        with self.lock:
            job = self.downloads.get(name)
            if job and job["process"].poll() is None:
                return
            if (self.models / name / MANIFEST).exists():
                raise ValueError("You already have this model.")
            log = self.home / "logs" / f"{name}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            python = Path(sys.executable).with_name("python.exe" if os.name == "nt" else "python")
            command = [str(python), "-m", "zoopllm.cli", "split", repo, str(self.models / name)]
            with open(log, "wb") as out:
                process = subprocess.Popen(
                    [*command, "--q4"], stdin=subprocess.DEVNULL, stdout=out, stderr=out,
                    env=os.environ | {"HF_HUB_DISABLE_PROGRESS_BARS": "1", "PYTHONUTF8": "1"},
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )  # fmt: skip
            self.downloads[name] = {"process": process, "repo": repo, "log": log, "first": None,
                                    "paused": False}  # fmt: skip
            self._scanned = -1e9

    def pause(self, name: str) -> None:
        with self.lock:
            job = self.downloads[name]
            job["paused"] = True
            for child in psutil.Process(job["process"].pid).children(recursive=True):
                child.kill()  # a venv's python.exe starts the real one as a child
            job["process"].kill()
            self._scanned = -1e9

    # ---- chats

    def _save(self, chat: dict) -> None:
        if chat["id"] in self.chats:
            _write(self.home / "chats" / f"{chat['id']}.json", chat)

    def _enqueue(self, chat: dict, reply: dict) -> None:
        reply["state"], reply["note"] = "waiting", None
        self.queue.append((chat, reply))
        chat["updated"] = time.time()
        self._save(chat)
        self.wake.notify_all()

    def _options(self) -> dict:
        s = self.settings
        m = self.model(s["model"]) if s["model"] else None
        if m is None:
            raise ValueError("There are no models yet. Add one first.")
        return {"model": m["id"], "name": m["name"], "ram_gb": s["ram_gb"],
                "max_tokens": s["max_tokens"], "think": s["think"]}  # fmt: skip

    def ask(self, text: str, chat: str | None = None) -> str:
        text = text.strip()
        if not text:
            raise ValueError("Type a question first.")
        with self.lock:
            self.scan()
            options = self._options()
            if chat is None:
                chat = uuid.uuid4().hex
                title = " ".join(text.split())
                title = title if len(title) <= 60 else title[:60].rsplit(" ", 1)[0] + "…"
                self.chats[chat] = {"id": chat, "title": title, "messages": []}
            c = self.chats[chat]
            reply = {"id": uuid.uuid4().hex, "role": "assistant", "text": "", "seconds": 0.0,
                     "tokens": 0, "pace": None, **options}  # fmt: skip
            c["messages"] += [{"id": uuid.uuid4().hex, "role": "user", "text": text}, reply]
            self._enqueue(c, reply)
            return chat

    def redo(self, chat: str, carry_on: bool) -> None:
        """Answer the last question again, or carry on with an answer that was cut short."""
        with self.lock:
            c = self.chats[chat]
            reply = c["messages"][-1]
            if reply["state"] in BUSY:
                return
            options = self._options()
            if carry_on:  # the same model has to finish what it started
                options = {"max_tokens": options["max_tokens"], "ram_gb": options["ram_gb"]}
            else:
                reply.update(text="", seconds=0.0, tokens=0, pace=None)
            reply.update(options)
            self._enqueue(c, reply)

    def stop(self, reply: str) -> None:
        with self.lock:
            if self.current and self.current[1]["id"] == reply:
                self.cancelled = True
            for item in [i for i in self.queue if i[1]["id"] == reply]:
                self.queue.remove(item)
                item[1]["state"] = "stopped"
                self._save(item[0])

    def delete(self, chat: str) -> None:
        with self.lock:
            for m in self.chats[chat]["messages"]:
                if m.get("state") in BUSY:
                    self.stop(m["id"])
            del self.chats[chat]
            (self.home / "chats" / f"{chat}.json").unlink(missing_ok=True)

    def change(self, **new) -> None:
        checks = {
            "model": lambda v: bool(self.model(v)),
            "ram_gb": lambda v: type(v) in (int, float) and 0 < v < 10_000,
            "max_tokens": lambda v: type(v) is int and 0 < v <= 100_000,
            "think": lambda v: type(v) is bool,
            "theme": lambda v: v in ("light", "dark", "auto"),
        }
        with self.lock:
            for k, v in new.items():
                if k not in checks or not checks[k](v):
                    raise ValueError(f"Can't set {k} to {v!r}.")
            self.settings.update(new)
            _write(self.home / "settings.json", self.settings)

    def state(self, chat: str | None) -> dict:
        with self.lock:
            self.scan()
            busy = {c["id"]: r["state"] for c, r in self.queue}
            run = None
            if self.current:
                c, r = self.current
                busy[c["id"]] = r["state"]
                run = {"chat": c["id"], "reply": r["id"], "state": r["state"], "unit": self.unit,
                       "units": self.runner.units if self.runner else 0,
                       "pinned": self.runner.pinned if self.runner else []}  # fmt: skip
            order = sorted(self.chats.values(), key=lambda c: -c["updated"])
            memory = psutil.virtual_memory()
            state = {
                "models": [{k: v for k, v in m.items() if k != "sizes"} for m in self._models],
                "downloads": self._partial,
                "chats": [{"id": c["id"], "title": c["title"], "busy": busy.get(c["id"])} for c in order],
                "chat": self.chats.get(chat) if chat else None,
                "run": run,
                "settings": self.settings,
                "memory": {"used": psutil.Process().memory_info().rss, "free": memory.available,
                           "total": memory.total, "loaded": self.runner is not None},
            }  # fmt: skip
            return json.loads(json.dumps(state))  # a copy, safe to use outside the lock

    # ---- answering

    def _unload(self):
        if self.runner:
            self.runner.close()
            self.runner = None
            gc.collect()  # the model's hooks refer back to it, so it won't go away by itself

    def free(self) -> None:
        """Give the model's memory back now. The next question loads it again."""
        with self.lock:  # the worker can't start on a question meanwhile
            if self.current or self.queue:
                raise ValueError("It is still answering. Stop it first, then free the memory.")
            self._unload()

    def _work(self):
        while True:
            with self.lock:
                while not self.queue and not self.closing:
                    if not self.wake.wait(IDLE_UNLOAD):
                        self._unload()
                if self.closing:
                    self._unload()
                    return
                self.current = chat, reply = self.queue.pop(0)
                self.cancelled, self.unit = False, 0
                reply["state"] = "loading"
            try:
                state, note = self._answer(chat, reply), None
            except Cancelled:
                state, note = "stopped", None
            except Exception as e:
                state, note = "error", str(e) or type(e).__name__
                self._unload()
            with self.lock:
                reply["state"], reply["note"] = state, note
                self.current = None
                self._save(chat)

    def _answer(self, chat: dict, reply: dict) -> str:
        started, before = time.perf_counter(), reply["seconds"]
        begun = reply["text"]
        key = (self.models / reply["model"], int(reply["ram_gb"] * 1e9))
        if self.runner is None or self.runner.key != key:
            self._unload()  # first, so that two models are never in memory together
            self.runner = self.make_runner(*key)

        def on_unit(unit):
            self.unit = unit
            if self.cancelled or self.closing:
                raise Cancelled

        messages = []
        for m in chat["messages"][: chat["messages"].index(reply)]:
            text = m["text"] if m["role"] == "user" else without_thinking(m["text"])
            messages.append({"role": m["role"], "content": text})
        with self.lock:
            reply["state"] = "reading"
        had, new, saved, first = reply["tokens"], 0, time.perf_counter(), None
        for text in self.runner.answer(messages, begun, reply["max_tokens"], reply["think"], on_unit):
            now = time.perf_counter()
            new += 1
            first = first or now
            with self.lock:
                reply.update(state="writing", text=text, tokens=had + new, seconds=before + now - started)
                if new > 1:
                    reply["pace"] = (now - first) / (new - 1)
                if now - saved > 5:
                    self._save(chat)
                    saved = now
        reply["seconds"] = before + time.perf_counter() - started
        return "cut" if new >= reply["max_tokens"] else "done"

    def busy(self) -> bool:
        downloading = any(d["process"].poll() is None for d in self.downloads.values())
        return bool(self.current or self.queue or downloading)

    def contact(self, window: str) -> None:
        with self.lock:
            if window not in self.left:  # a request can arrive after the goodbye
                self.windows[window] = 0
                self.opened = True

    def goodbye(self, window: str) -> None:
        with self.lock:
            self.left.add(window)
            self.windows.pop(window, None)

    def tick(self, seconds: int) -> bool:
        """Called regularly. True once nobody needs the server any more.

        Browsers let minimized windows ask only once a minute, so silence says little: a window
        normally says goodbye, and only one that crashed is given up on after a while. Time is
        counted in ticks so that a laptop waking from sleep doesn't look like a long silence.
        """
        with self.lock:
            self.windows = {w: s + seconds for w, s in self.windows.items() if s + seconds < SILENT}
            self.alone = 0 if self.windows or self.busy() else self.alone + seconds
            return self.alone >= (CLOSED_EXIT if self.opened else SILENT)

    def close(self):
        with self.lock:
            self.closing = True
            self.wake.notify_all()
        self.worker.join(timeout=60)


def handler(app: App, port: int):
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def reply(self, body, kind="application/json", code=200):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'self' 'unsafe-inline'; "
                "style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'",
            )
            self.end_headers()
            self.wfile.write(data)

        def refuse(self) -> bool:
            """Only this page may talk to us, not other websites open in the browser."""
            if self.headers.get("Host") in hosts and (
                self.command == "GET" or self.headers.get("X-Zoop") == "1"
            ):
                return False
            self.close_connection = True
            self.reply({"error": "refused"}, code=403)
            return True

        def attempt(self, action):
            try:
                self.reply(action() or {})
            except KeyError:
                self.reply({"error": "That chat no longer exists."}, code=404)
            except (ValueError, TypeError, OSError) as e:
                self.reply({"error": str(e)}, code=400)

        def do_GET(self):
            if self.refuse():
                return
            url = urlparse(self.path)
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            if url.path == "/":
                app.alone = 0  # its first request is on the way
                page = (HERE / "ui.html").read_text(encoding="utf-8")
                page = page.replace('data-theme="auto"', f'data-theme="{app.settings["theme"]}"', 1)
                self.reply(page.encode(), "text/html; charset=utf-8")
            elif url.path == "/icon.ico":
                self.reply((HERE / "icon.ico").read_bytes(), "image/x-icon")
            elif url.path == "/api/ping":
                self.reply({"app": "zoopllm"})
            elif url.path == "/api/state":
                if "window" in query:  # a script asking for the state is not a window
                    app.contact(query["window"])
                self.attempt(lambda: app.state(query.get("chat")))
            elif url.path == "/api/preview":
                self.attempt(lambda: app.preview(query["model"], float(query["ram_gb"])))
            else:
                self.reply({"error": "not found"}, code=404)

        def do_POST(self):
            if self.refuse():
                return
            length = int(self.headers.get("Content-Length") or 0)
            try:
                data = json.loads(self.rfile.read(length) or b"{}") if length < 5_000_000 else None
            except ValueError:
                data = None
            if not isinstance(data, dict):
                self.close_connection = True
                return self.reply({"error": "bad request"}, code=400)
            actions = {
                "/api/ask": lambda: {"chat": app.ask(data["text"], data.get("chat"))},
                "/api/again": lambda: app.redo(data["chat"], carry_on=False),
                "/api/continue": lambda: app.redo(data["chat"], carry_on=True),
                "/api/stop": lambda: app.stop(data["reply"]),
                "/api/delete": lambda: app.delete(data["chat"]),
                "/api/settings": lambda: app.change(**data),
                "/api/lookup": lambda: app.look_up(data["repo"]),
                "/api/download": lambda: app.download(data["repo"]),
                "/api/goodbye": lambda: app.goodbye(data["window"]),
                "/api/free": lambda: app.free(),
                "/api/pause": lambda: app.pause(data["id"]),
            }
            action = actions.get(urlparse(self.path).path)
            if action:
                self.attempt(action)
            else:
                self.reply({"error": "not found"}, code=404)

    return Handler


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False  # on Windows it would let two programs share one port

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):  # a closed window is no error
            super().handle_error(request, client_address)


def _ours(port: int) -> bool:
    try:
        direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with direct.open(f"http://127.0.0.1:{port}/api/ping", timeout=2) as r:
            return json.loads(r.read()).get("app") == "zoopllm"
    except (OSError, ValueError):
        return False


def open_window(url: str) -> None:
    """Edge and Chrome can show a page as an app: its own window, without tabs or address bar."""
    for root in ("ProgramFiles(x86)", "ProgramFiles", "LocalAppData"):
        for browser in (r"Microsoft\Edge\Application\msedge.exe", r"Google\Chrome\Application\chrome.exe"):
            exe = Path(os.environ.get(root, "")) / browser
            if os.environ.get(root) and exe.exists():
                subprocess.Popen([str(exe), f"--app={url}", "--window-size=1180,820"])
                return
    webbrowser.open(url)


def serve(models: Path, home: Path | None = None, port: int = PORT, window: bool = True) -> None:
    home = home or home_for(models)
    for port in range(port, port + 10):
        if _ours(port):  # already running: just show it
            print(f"ZoopLLM is already running at http://127.0.0.1:{port}")
            return open_window(f"http://127.0.0.1:{port}/") if window else None
        try:
            server = Server(("127.0.0.1", port), BaseHTTPRequestHandler)
            break
        except OSError:
            continue  # another program has this port
    else:
        raise OSError("no free port for the chat window")

    app = App(models.resolve(), home)
    server.RequestHandlerClass = handler(app, port)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{port}/"
    print(f"ZoopLLM is running at {url} (Ctrl+C to quit)", flush=True)
    if window:
        open_window(url)
    try:
        while not app.tick(2):
            time.sleep(2)
    except KeyboardInterrupt:
        pass
    server.shutdown()
    server.server_close()  # frees the port, in case the app is opened again right now
    app.close()
    for name, job in app.downloads.items():
        if job["process"].poll() is None:
            app.pause(name)


def main() -> None:
    """Entry point of zoop-ui, which has no console: print to a log file instead."""
    models = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("models")
    home = home_for(models)
    home.mkdir(parents=True, exist_ok=True)
    log = home / "app.log"
    mode = "a" if log.exists() and log.stat().st_size < 1_000_000 else "w"
    sys.stdout = sys.stderr = open(log, mode, encoding="utf-8", buffering=1)  # noqa: SIM115
    try:
        serve(models, home)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
