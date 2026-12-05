"""Choosing which model does which job from the Models panel."""

from __future__ import annotations

import importlib
import json

import pytest

import app as app_module
import chat_ui
import config

ENVS = ("OLLAMA_MODEL", "WEB_PLANNER_MODEL", "WEB_DISTILLER_MODEL", "WEB_EMBED_MODEL",
        "WEB_VISION_MODEL", "MODEL_ROLES_FILE", "MODEL_ADMIN", "CHAT_AUTH",
        "CHAT_AUTH_USER", "CHAT_AUTH_PASSWORD")


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    for key in ENVS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("CHAT_DB", str(tmp_path / "chat.db"))
    yield tmp_path


@pytest.fixture
def client():
    return importlib.reload(app_module).app.test_client()


class TestTheOverrides:
    def test_the_card_setting_until_something_is_chosen(self, monkeypatch):
        monkeypatch.setenv("WEB_PLANNER_MODEL", "qwen3:4b")
        assert config.get_planner_model() == "qwen3:4b"
        config.set_role_override("planner", "llama3.2:3b")
        assert config.get_planner_model() == "llama3.2:3b"
        config.set_role_override("planner", None)
        assert config.get_planner_model() == "qwen3:4b"

    def test_empty_means_off_not_unset(self, monkeypatch):
        monkeypatch.setenv("WEB_DISTILLER_MODEL", "qwen3:4b")
        config.set_role_override("distiller", "")
        assert config.get_distiller_model() == ""

    def test_the_default_can_never_be_empty(self, monkeypatch):
        monkeypatch.setenv("OLLAMA_MODEL", "llama3.1:8b")
        config.set_role_override("default", "")
        assert config.get_default_model() == "llama3.1:8b"

    def test_it_lives_beside_the_database(self, isolated):
        config.set_role_override("default", "qwen3:30b-a3b")
        saved = json.loads((isolated / "model_roles.json").read_text())
        assert saved == {"default": "qwen3:30b-a3b"}

    def test_a_broken_file_is_ignored(self, isolated, monkeypatch):
        monkeypatch.setenv("WEB_EMBED_MODEL", "nomic-embed-text")
        (isolated / "model_roles.json").write_text("{not json")
        assert config.get_web_embed_model() == "nomic-embed-text"


class TestTheRoute:
    def test_choose_then_reset(self, client, monkeypatch):
        monkeypatch.setenv("WEB_PLANNER_MODEL", "qwen3:4b")
        data = client.post("/api/models/role", json={"role": "planner", "name": "llama3.2:3b"}).get_json()
        planner = next(r for r in data["roles"] if r["role"] == "planner")
        assert planner["value"] == "llama3.2:3b" and planner["chosen_here"] and planner["card"] == "qwen3:4b"
        assert config.get_planner_model() == "llama3.2:3b"
        data = client.post("/api/models/role", json={"role": "planner", "name": None}).get_json()
        planner = next(r for r in data["roles"] if r["role"] == "planner")
        assert planner["value"] == "qwen3:4b" and not planner["chosen_here"]

    def test_the_default_answer_follows_it(self, client):
        client.post("/api/models/role", json={"role": "default", "name": "qwen3:30b-a3b"})
        assert app_module.get_default_model() == "qwen3:30b-a3b"

    @pytest.mark.parametrize("body", [
        {"role": "boss", "name": "x"}, {"role": "default", "name": ""},
        {"role": "planner", "name": "../etc"}])
    def test_nonsense_is_refused(self, client, body):
        assert client.post("/api/models/role", json=body).status_code == 400

    def test_same_permission_as_downloading(self, client, monkeypatch):
        monkeypatch.setenv("MODEL_ADMIN", "off")
        assert client.post("/api/models/role", json={"role": "planner", "name": "a:1b"}).status_code == 403

    def test_status_lists_every_role(self, client, monkeypatch):
        monkeypatch.setattr(app_module.ollama_client, "loaded_models", lambda: [])
        roles = client.get("/api/models/status").get_json()["role_settings"]
        assert [r["role"] for r in roles] == ["default", "planner", "distiller", "embed", "vision"]


class TestThePanel:
    def test_jobs_sit_in_the_models_panel(self):
        page = chat_ui.render_page("t")
        assert 'id="mRoles"' in page
        assert "drawRoles(status.role_settings || [], installed);" in page
        assert "api/models/role" in page
