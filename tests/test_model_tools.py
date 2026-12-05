"""Loading a model ahead of time, comparing two, and updating them all."""

from __future__ import annotations

import importlib
import json

import pytest

import app as app_module
import chat_ui
import ollama_client


@pytest.fixture
def client(monkeypatch, tmp_path):
    for key in ("CHAT_AUTH", "CHAT_AUTH_USER", "CHAT_AUTH_PASSWORD", "MODEL_ADMIN",
                "OLLAMA_KEEP_ALIVE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("CHAT_DB", str(tmp_path / "chat.db"))
    return importlib.reload(app_module).app.test_client()


@pytest.fixture
def ollama(monkeypatch):
    """A scripted Ollama: what is loaded, what was asked, how each model answers."""
    state = {"loaded": {"llama3.1:8b"}, "calls": [], "fail": set()}

    def chat_stream(model, messages, options=None, keep_alive=None):
        state["calls"].append(("chat", model, messages[-1]["content"]))
        if model in state["fail"]:
            raise ValueError(f"model '{model}' not found")
        state["loaded"].add(model)
        yield json.dumps({"message": {"thinking": "hmm"}})
        for word in ("It", "is", "far."):
            yield json.dumps({"message": {"content": word + " "}})
        yield json.dumps({"done": True, "eval_count": 30, "eval_duration": 1_000_000_000,
                          "load_duration": 2_000_000_000})

    def loaded_models():
        return [{"name": n, "size": 5e9, "size_vram": 4e9} for n in sorted(state["loaded"])]

    def unload(name):
        state["calls"].append(("unload", name))
        state["loaded"].discard(name)

    def post(path, payload, timeout=None):
        state["calls"].append(("post", path, payload))
        state["loaded"].add(payload["model"])
        return {"done": True}

    monkeypatch.setattr(app_module, "chat_stream", chat_stream)
    monkeypatch.setattr(ollama_client, "loaded_models", loaded_models)
    monkeypatch.setattr(ollama_client, "unload_model", unload)
    monkeypatch.setattr(ollama_client, "post_ollama", post)
    return state


def lines(resp):
    return [json.loads(l) for l in resp.get_data(as_text=True).splitlines() if l.strip()]


class TestLoadingAhead:
    def test_an_empty_generate_loads_it(self, client, ollama):
        data = client.post("/api/models/load", json={"name": "qwen3:4b"}).get_json()
        assert data["ok"] and data["name"] == "qwen3:4b"
        assert ("post", "/api/generate", {"model": "qwen3:4b"}) in ollama["calls"]

    def test_it_is_held_as_long_as_an_answer_would_be(self, client, ollama, monkeypatch):
        monkeypatch.setenv("OLLAMA_KEEP_ALIVE", "30m")
        client.post("/api/models/load", json={"name": "qwen3:4b"})
        assert ("post", "/api/generate", {"model": "qwen3:4b", "keep_alive": "30m"}) in ollama["calls"]

    def test_same_permission_as_unloading(self, client, ollama, monkeypatch):
        monkeypatch.setenv("MODEL_ADMIN", "off")
        assert client.post("/api/models/load", json={"name": "qwen3:4b"}).status_code == 403

    def test_ollama_failing_is_a_message(self, client, monkeypatch):
        def down(*a, **k):
            raise ValueError("Could not reach Ollama")
        monkeypatch.setattr(ollama_client, "post_ollama", down)
        resp = client.post("/api/models/load", json={"name": "qwen3:4b"})
        assert resp.status_code == 502 and "reach" in resp.get_json()["error"]


class TestComparing:
    def test_each_model_answers_in_turn_with_its_numbers(self, client, ollama):
        out = lines(client.post("/api/models/compare", json={
            "prompt": "How far is the moon?", "models": ["llama3.1:8b", "qwen3:30b-a3b"]}))
        order = [l["model"] for l in out if "model" in l]
        assert order.index("qwen3:30b-a3b") > max(i for i, m in enumerate(order) if m == "llama3.1:8b")
        text = {m: "".join(l.get("token", "") for l in out if l.get("model") == m)
                for m in ("llama3.1:8b", "qwen3:30b-a3b")}
        assert text["qwen3:30b-a3b"] == "It is far. "
        done = [l for l in out if l.get("done")]
        assert done[0]["stats"]["eval_count"] == 30 and done[0]["stats"]["size_vram"] == 4e9
        assert {"model": "llama3.1:8b", "status": "thinking"} in out
        assert out[-1] == {"finished": True}

    def test_models_it_loaded_are_unloaded_and_the_rest_left(self, client, ollama):
        lines(client.post("/api/models/compare", json={
            "prompt": "hi", "models": ["llama3.1:8b", "qwen3:30b-a3b"]}))
        assert ("unload", "qwen3:30b-a3b") in ollama["calls"]
        assert ("unload", "llama3.1:8b") not in ollama["calls"]

    def test_one_failing_does_not_stop_the_other(self, client, ollama):
        ollama["fail"].add("nope:1b")
        out = lines(client.post("/api/models/compare", json={
            "prompt": "hi", "models": ["nope:1b", "qwen3:4b"]}))
        assert any(l.get("model") == "nope:1b" and "not found" in l.get("error", "") for l in out)
        assert any(l.get("model") == "qwen3:4b" and l.get("done") for l in out)

    @pytest.mark.parametrize("body", [
        {"prompt": "", "models": ["a:1b", "b:1b"]},
        {"prompt": "hi", "models": ["a:1b"]},
        {"prompt": "hi", "models": ["a:1b", "a:1b"]},
        {"prompt": "hi", "models": ["a:1b", "b:1b", "c:1b", "d:1b"]},
        {"prompt": "hi", "models": ["a:1b", "../x"]},
        {"prompt": "x" * 8001, "models": ["a:1b", "b:1b"]},
    ])
    def test_nonsense_is_refused(self, client, ollama, body):
        assert client.post("/api/models/compare", json=body).status_code == 400


class TestThePanel:
    def test_the_three_tools_are_there(self):
        page = chat_ui.render_page("t")
        assert 'id="mUpdateAll"' in page and "⟳ Update all" in page
        assert 'id="mPreload"' in page and "loadModels().then(preloadChosen);" in page
        assert 'id="mCmpA"' in page and 'id="mCmpB"' in page and "api/models/compare" in page
        assert '["Load", "Put it in GPU memory now' in page

    def test_update_all_reuses_the_ordinary_download(self):
        page = chat_ui.render_page("t")
        assert "await pullModel(names[i]);" in page
        assert "async function pullModel(given)" in page
