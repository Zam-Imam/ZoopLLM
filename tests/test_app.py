"""The chat window's server: its queue, storage and rules, with a stand-in for the model."""

import http.client
import json
import sys
import threading
import time
import weakref
from types import SimpleNamespace

import huggingface_hub
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast, Qwen3Config

from zoopllm import app as app_module
from zoopllm import split_model
from zoopllm.app import App, Server, handler, home_for, without_thinking


class FakeRunner:
    """Says `word0 word1 ...` up to six words. Waits for `gate` before each one."""

    units, pinned = 3, [0]
    gate = threading.Event()
    made, calls = [], []

    def __init__(self, path, ram):
        self.key = (path, ram)
        self.made.append((path.name, ram))

    def answer(self, messages, begun, max_tokens, think, on_unit):
        self.calls.append((messages, begun))
        if messages[-1]["content"] == "crash":
            raise RuntimeError("the disk is gone")
        words = begun.split()
        for _ in range(min(max_tokens, 6 - len(words))):
            for unit in range(3):
                on_unit(unit)
            while not self.gate.wait(0.01):
                on_unit(2)
            words.append(f"word{len(words)}")
            yield " ".join(words)

    def close(self):
        pass


def make_model(folder, source="Org/Big-Model", unit=100):
    folder.mkdir(parents=True)
    units = [{"name": "x", "file": "f", "bytes": unit}] * 3
    manifest = {"format": 1, "source": source, "quant": "q4", "embed": "e", "units": units}
    (folder / "zoop.json").write_text(json.dumps(manifest))


@pytest.fixture
def app(tmp_path):
    FakeRunner.gate.set()
    FakeRunner.made.clear()
    FakeRunner.calls.clear()
    make_model(tmp_path / "models" / "big")
    make_model(tmp_path / "models" / "small", "Org/Small", unit=10)
    a = App(tmp_path / "models", tmp_path / "home", FakeRunner)
    yield a
    FakeRunner.gate.set()
    a.close()


def until(condition):
    for _ in range(1000):
        if condition():
            return
        time.sleep(0.01)
    raise AssertionError("timed out")


def replies(app, chat):
    return [m for m in app.state(chat)["chat"]["messages"] if m["role"] == "assistant"]


def test_answers_and_remembers_the_chat(app):
    assert app.state(None)["settings"]["model"] == "big"  # the largest, until one is chosen
    chat = app.ask("hello")
    until(lambda: not app.busy())
    assert app.ask("more", chat) == chat
    until(lambda: not app.busy())
    text = " ".join(f"word{i}" for i in range(6))
    assert [(r["text"], r["state"], r["name"]) for r in replies(app, chat)] == [(text, "done", "Big-Model")] * 2
    assert [m["content"] for m in FakeRunner.calls[1][0]] == ["hello", text, "more"]
    assert len(FakeRunner.made) == 1  # loaded once


def test_questions_wait_their_turn_and_can_be_removed(app):
    FakeRunner.gate.clear()
    first = app.ask("one")
    until(lambda: app.current)
    second, third = app.ask("two"), app.ask("three")
    app.change(model="small")
    fourth = app.ask("four")
    assert {c["id"]: c["busy"] for c in app.state(None)["chats"]}[second] == "waiting"
    app.stop(replies(app, second)[0]["id"])
    app.delete(third)
    FakeRunner.gate.set()
    until(lambda: not app.busy())
    assert [replies(app, c)[0]["state"] for c in (first, second, fourth)] == ["done", "stopped", "done"]
    assert [name for name, _ in FakeRunner.made] == ["big", "small"]  # each keeps its own model
    assert third not in app.chats


def test_stop_then_continue_then_try_again(app):
    FakeRunner.gate.clear()
    chat = app.ask("hello")
    until(lambda: app.current and replies(app, chat)[0]["state"] == "reading")
    app.stop(replies(app, chat)[0]["id"])
    until(lambda: not app.busy())
    assert replies(app, chat)[0]["state"] == "stopped"

    FakeRunner.gate.set()
    app.change(max_tokens=2)
    app.redo(chat, carry_on=False)
    until(lambda: not app.busy())
    assert (replies(app, chat)[0]["text"], replies(app, chat)[0]["state"]) == ("word0 word1", "cut")
    app.redo(chat, carry_on=True)
    until(lambda: not app.busy())
    r = replies(app, chat)[0]
    assert (r["text"], r["tokens"]) == ("word0 word1 word2 word3", 4)
    app.redo(chat, carry_on=False)
    until(lambda: not app.busy())
    assert replies(app, chat)[0]["text"] == "word0 word1"


def test_a_failure_is_shown_and_the_next_question_works(app):
    chat, other = app.ask("crash"), app.ask("hello")
    until(lambda: not app.busy())
    assert (replies(app, chat)[0]["state"], replies(app, chat)[0]["note"]) == ("error", "the disk is gone")
    assert replies(app, other)[0]["state"] == "done"


def ticks_until_exit(app, most=400):
    return next((i for i in range(1, most) if app.tick(1)), None)


def test_quits_soon_after_the_last_window_closes(app):
    app.contact("a")
    app.contact("b")
    app.goodbye("a")
    app.contact("a")  # a late request from the closed window doesn't bring it back
    assert not any(app.tick(1) for _ in range(120))  # "b" is minimized and hardly asks
    app.contact("b")
    app.goodbye("b")
    assert ticks_until_exit(app) == app_module.CLOSED_EXIT


def test_waits_for_answers_before_quitting(app):
    FakeRunner.gate.clear()
    app.contact("a")
    chat = app.ask("hello")
    until(lambda: app.current)
    app.goodbye("a")
    assert not any(app.tick(1) for _ in range(100))
    FakeRunner.gate.set()
    until(lambda: not app.busy())
    assert replies(app, chat)[0]["state"] == "done"
    assert ticks_until_exit(app) == app_module.CLOSED_EXIT


def test_gives_up_on_a_crashed_window_and_waits_for_a_first_one(app):
    assert ticks_until_exit(app) == app_module.SILENT  # nothing ever opened
    app.contact("a")  # then never heard from again
    assert ticks_until_exit(app) == app_module.SILENT + app_module.CLOSED_EXIT - 1


def test_free_memory_now(app):
    app.free()  # nothing loaded: nothing to do
    FakeRunner.gate.clear()
    chat = app.ask("hello")
    until(lambda: app.current and app.runner)
    with pytest.raises(ValueError, match="still answering"):
        app.free()
    FakeRunner.gate.set()
    until(lambda: not app.busy())
    assert app.state(None)["memory"]["loaded"]
    app.free()
    assert not app.state(None)["memory"]["loaded"]
    app.ask("more", chat)  # loads it again
    until(lambda: not app.busy())
    assert replies(app, chat)[1]["state"] == "done" and len(FakeRunner.made) == 2


def test_chats_and_settings_survive_a_restart(app, tmp_path):
    FakeRunner.gate.clear()
    chat = app.ask("hello " * 40)
    until(lambda: app.current)
    app.change(theme="dark", ram_gb=6)
    app._save(app.chats[chat])  # as the worker does every few seconds
    (tmp_path / "home" / "chats" / "damaged.json").write_text("{")
    again = App(tmp_path / "models", tmp_path / "home", FakeRunner)
    state = again.state(chat)
    assert state["settings"]["theme"] == "dark" and state["settings"]["ram_gb"] == 6
    assert state["chat"]["messages"][1]["state"] == "stopped"  # it was cut off by the restart
    assert len(state["chats"]) == 1 and len(state["chats"][0]["title"]) <= 61
    again.close()


def test_rejects_bad_input(app):
    for bad in ({"theme": "pink"}, {"ram_gb": -1}, {"model": "../big"}, {"think": 1}, {"port": 3}):
        with pytest.raises(ValueError):
            app.change(**bad)
    with pytest.raises(ValueError):
        app.ask("   ")
    for repo in ("nonsense", "a/b/c", "--flag/x y", "../.."):
        with pytest.raises(ValueError):
            app.look_up(repo) if repo != "../.." else app.download("../../x")


def test_memory_preview(app, monkeypatch):
    assert app.preview("big", 1e-6)["pinned"] == [0, 1, 2]
    assert "at least" in app.preview("big", 1e-9)["error"]

    make_model(app.models / "huge", unit=7_000_000_000)
    app._scanned = -1e9

    def better(limit, free):
        monkeypatch.setattr(app_module.psutil, "virtual_memory", lambda: SimpleNamespace(available=free))
        return app.preview("huge", limit)["better"]

    assert better(14, 30e9) is None  # the files fit in spare memory: no need for more
    assert better(14, 20e9) in (16, 17)  # they don't: use what there is, less a reserve
    assert better(14, 17e9) is None  # nothing to spare
    assert better(21, 20e9) is None  # nothing left to stream
    assert app.preview("huge", 14)["cached"] is False


def test_empty_models_folder(tmp_path):
    a = App(tmp_path / "nothing", tmp_path / "home", FakeRunner)
    assert a.state(None)["models"] == []
    with pytest.raises(ValueError, match="no models"):
        a.ask("hello")
    a.close()


def test_where_chats_are_kept(tmp_path, monkeypatch):
    monkeypatch.delenv("ZOOPLLM_HOME", raising=False)
    assert home_for(tmp_path / "models").name == ".zoopllm"
    (tmp_path / "data").mkdir()
    assert home_for(tmp_path / "models") == tmp_path / "data"
    monkeypatch.setenv("ZOOPLLM_HOME", str(tmp_path / "other"))
    assert home_for(tmp_path / "models") == tmp_path / "other"


def test_without_thinking():
    assert without_thinking("<think>hm\n</think>\n\nYes") == "Yes"
    assert without_thinking("<think>never finished") == ""
    assert without_thinking("Use <think> tags") == "Use <think> tags"


def test_downloads_run_pause_and_fail(app, monkeypatch, tmp_path):
    real = app_module.subprocess.Popen
    script = "import time; time.sleep(60)"

    def popen(command, **kw):
        assert command[1:5] == ["-m", "zoopllm.cli", "split", "Org/New"] and command[-1] == "--q4"
        return real([sys.executable, "-c", script], **kw)

    monkeypatch.setattr(app_module.subprocess, "Popen", popen)
    app.download("Org/New")
    (d,) = app.state(None)["downloads"]
    assert d["active"] and app.busy()
    app.pause(d["id"])
    until(lambda: not app.busy())
    app._scanned = -1e9
    (d,) = app.state(None)["downloads"]
    assert not d["active"] and d["error"] is None
    script = "import sys; sys.exit('zoop: no space left')"
    app.download("Org/New")
    until(lambda: not app.busy())
    app._scanned = -1e9
    assert app.state(None)["downloads"][0]["error"] == "no space left"


def test_look_up(app, monkeypatch):
    files = [SimpleNamespace(rfilename=f"{i}.safetensors", size=1000) for i in range(4)]
    info = SimpleNamespace(gated=False, siblings=files)
    hub = SimpleNamespace(model_info=lambda repo, files_metadata: info)
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: hub)
    found = app.look_up("https://huggingface.co/Org/New/")
    assert (found["repo"], found["download"], found["need"]) == ("Org/New", 4000, 3800)
    info.gated = "manual"
    with pytest.raises(ValueError, match="terms"):
        app.look_up("Org/New")


def test_only_this_page_may_use_the_server(app):
    server = Server(("127.0.0.1", 0), None)
    port = server.server_address[1]
    server.RequestHandlerClass = handler(app, port)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def call(method, path, body=None, **headers):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.request(method, path, body, {"Host": f"127.0.0.1:{port}", **headers})
        r = c.getresponse()
        return r.status, r.read()

    try:
        assert call("GET", "/")[0] == 200
        assert call("GET", "/icon.ico")[1][:4] == b"\0\0\1\0"
        assert call("GET", "/api/state", Host="evil.example")[0] == 403  # DNS rebinding
        assert call("GET", "/api/state")[0] == 200 and not app.windows
        assert call("GET", "/api/state?window=w")[0] == 200 and list(app.windows) == ["w"]
        assert call("POST", "/api/goodbye", '{"window": "w"}', **{"X-Zoop": "1"})[0] == 200
        assert not app.windows
        ask = json.dumps({"text": "hello"})
        assert call("POST", "/api/ask", ask)[0] == 403  # a form on another website
        assert app.chats == {}
        status, body = call("POST", "/api/ask", ask, **{"X-Zoop": "1"})
        assert status == 200 and json.loads(body)["chat"] in app.chats
        assert call("POST", "/api/ask", "[]", **{"X-Zoop": "1"})[0] == 400
        assert call("POST", "/api/delete", '{"chat": "x"}', **{"X-Zoop": "1"})[0] == 404
        assert call("GET", "/../app.py")[0] == 404
    finally:
        server.shutdown()
        server.server_close()


def test_with_a_real_tiny_model(tmp_path):
    vocab = {w: i for i, w in enumerate(["<unk>", "<eos>", "user", "assistant", *map(str, range(60))])}
    words = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    words.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=words, eos_token="<eos>", unk_token="<unk>")
    tokenizer.chat_template = "{% for m in messages %}{{ m.role }} {{ m.content }} {% endfor %}assistant"
    torch.manual_seed(0)
    config = Qwen3Config(vocab_size=64, hidden_size=64, intermediate_size=96, num_hidden_layers=3,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                         max_position_embeddings=80, eos_token_id=1, bos_token_id=None)  # fmt: skip
    model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
    model.save_pretrained(tmp_path / "hf")
    tokenizer.save_pretrained(tmp_path / "hf")
    split_model(tmp_path / "hf", tmp_path / "models" / "tiny", q4=True)

    a = App(tmp_path / "models", tmp_path / "home")
    a.change(max_tokens=8)
    chat = a.ask("4 8 15 16 23 42")
    until(lambda: not a.busy())
    first = replies(a, chat)[0]
    assert first["state"] in ("cut", "done") and first["text"], first["note"]
    a.ask("7 7 7", chat)
    until(lambda: not a.busy())
    assert a.runner.llm.stats.reused_tokens >= 8  # did not read the first question again
    old = weakref.ref(a.runner.llm.model)
    a.change(ram_gb=5)  # a different limit loads the model afresh
    a.ask("8", chat)
    until(lambda: not a.busy())
    assert old() is None  # and the old copy's memory is given back
    a.change(max_tokens=70)
    a.ask("9", chat)
    until(lambda: not a.busy())
    assert "too long" in replies(a, chat)[-1]["note"]
    a.close()
