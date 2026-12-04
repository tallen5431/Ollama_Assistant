"""Browsing what can be downloaded: the Ollama library and Hugging Face GGUF."""

from __future__ import annotations

import importlib
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import app as app_module
import catalog
import chat_ui


@pytest.fixture
def client(monkeypatch):
    for key in ("CHAT_AUTH", "CHAT_AUTH_USER", "CHAT_AUTH_PASSWORD", "MODEL_ADMIN", "GPU_MEMORY_GB"):
        monkeypatch.delenv(key, raising=False)
    module = importlib.reload(app_module)
    return module.app.test_client()

SEARCH_PAGE = """
<ul role="list">
<li x-test-model class="flex items-baseline border-b py-6">
  <a href="/library/qwen3" class="group w-full">
    <div class="flex flex-col mb-1" title="qwen3">
      <h2 class="truncate text-xl"><span x-test-search-response-title>qwen3</span></h2>
      <p class="max-w-lg break-words text-neutral-800 text-md">Qwen3 is the latest generation &amp; more.</p>
    </div>
    <div class="flex flex-col">
      <div class="flex flex-wrap space-x-2">
        <span x-test-capability class="inline-flex">tools</span>
        <span x-test-capability class="inline-flex">thinking</span>
        <span x-test-size class="inline-flex">0.6b</span>
        <span x-test-size class="inline-flex">30b</span>
      </div>
      <p class="my-1 flex space-x-5">
        <span class="flex items-center"><svg></svg><span x-test-pull-count>4.2M</span>&nbsp;<span>Pulls</span></span>
        <span class="flex items-center"><svg></svg><span x-test-tag-count>35</span>&nbsp;<span>Tags</span></span>
        <span class="flex items-center"><svg></svg><span x-test-updated>2 weeks ago</span></span>
      </p>
    </div>
  </a>
</li>
<li x-test-model class="flex">
  <a href="/library/qwen2.5-coder" class="group w-full">
    <span x-test-search-response-title>qwen2.5-coder</span>
    <p class="max-w-lg">Code-specific Qwen.</p>
  </a>
</li>
</ul>
"""

TAGS_PAGE = """
<div class="group px-4 py-3">
  <a href="/library/qwen3:latest" class="md:hidden">qwen3:latest</a>
  <div class="grid grid-cols-12 items-center">
    <span class="col-span-6"><a href="/library/qwen3:latest" class="hover:underline">qwen3:latest</a></span>
    <p class="col-span-2 text-neutral-500">5.2GB</p>
    <p class="col-span-2 text-neutral-500">40K</p>
    <p class="col-span-2 text-neutral-500">Text</p>
  </div>
</div>
<div class="group px-4 py-3">
  <span class="col-span-6"><a href="/library/qwen3:30b-a3b">qwen3:30b-a3b</a></span>
  <p class="col-span-2">19GB</p><p class="col-span-2">256K</p><p>Text</p>
</div>
<div class="group px-4 py-3">
  <span class="col-span-6"><a href="/library/qwen3:235b">qwen3:235b</a></span>
  <p class="col-span-2">142 GB</p><p class="col-span-2">40K</p>
</div>
"""

HF_SEARCH = [
    {"id": "unsloth/Qwen3-30B-A3B-GGUF", "downloads": 1234567, "likes": 10,
     "pipeline_tag": "text-generation", "tags": ["gguf", "conversational"],
     "lastModified": "2026-11-02T10:00:00.000Z"},
    {"id": "bartowski/some-vlm-GGUF", "downloads": 900, "pipeline_tag": "image-text-to-text",
     "tags": ["gguf"]},
    {"id": "no-owner"},
]

HF_FILES = {"siblings": [
    {"rfilename": "Qwen3-30B-A3B-Q4_K_M.gguf", "size": 18_600_000_000},
    {"rfilename": "Qwen3-30B-A3B-Q8_0.gguf", "size": 32_500_000_000},
    {"rfilename": "Qwen3-30B-A3B-UD-IQ2_XXS.gguf", "size": 10_100_000_000},
    {"rfilename": "BF16/Qwen3-30B-A3B-BF16-00001-of-00002.gguf", "size": 49_000_000_000},
    {"rfilename": "mmproj-F16.gguf", "size": 900_000_000},
    {"rfilename": "README.md", "size": 100},
]}


class TestReadingTheOllamaLibrary:
    def test_a_search_page_lists_each_model_with_what_it_is(self):
        found = catalog.parse_ollama_search(SEARCH_PAGE)
        assert [m["name"] for m in found] == ["qwen3", "qwen2.5-coder"]
        top = found[0]
        assert top["description"] == "Qwen3 is the latest generation & more."
        assert top["capabilities"] == ["tools", "thinking"]
        assert top["sizes"] == ["0.6b", "30b"]
        assert top["pulls"] == "4.2M" and top["updated"] == "2 weeks ago"
        assert top["url"] == "https://ollama.com/library/qwen3"

    def test_without_the_markers_it_still_finds_the_links(self):
        page = '<a href="/library/llama3.2">x</a><a href="/library/llama3.2">y</a><a href="/library/gemma3">z</a>'
        assert [m["name"] for m in catalog.parse_ollama_search(page)] == ["llama3.2", "gemma3"]

    def test_each_tag_has_its_download_size_and_context(self):
        tags = catalog.parse_ollama_tags(TAGS_PAGE, "qwen3")
        assert [t["name"] for t in tags] == ["qwen3:latest", "qwen3:30b-a3b", "qwen3:235b"]
        assert tags[0]["size"] == "5.2GB" and tags[0]["context"] == "40K"
        assert tags[1]["bytes"] == 19_000_000_000 and tags[1]["context"] == "256K"
        assert tags[2]["size"] == "142GB"


class TestReadingHuggingFace:
    def test_only_owned_repos_and_their_downloads(self):
        found = catalog.parse_hf_search(HF_SEARCH)
        assert [m["name"] for m in found] == ["unsloth/Qwen3-30B-A3B-GGUF", "bartowski/some-vlm-GGUF"]
        assert found[0]["pulls"] == "1.2M downloads/month"
        assert found[0]["updated"] == "2026-11-02"
        assert "vision" in found[1]["capabilities"]

    def test_each_quantization_is_named_the_way_ollama_pulls_it(self):
        tags = catalog.parse_hf_files(HF_FILES, "unsloth/Qwen3-30B-A3B-GGUF")
        assert [t["name"] for t in tags] == [
            "hf.co/unsloth/Qwen3-30B-A3B-GGUF:IQ2_XXS",
            "hf.co/unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M",
            "hf.co/unsloth/Qwen3-30B-A3B-GGUF:Q8_0",
        ]
        assert tags[1]["size"] == "18.6GB"

    def test_the_names_pass_the_download_check(self):
        import ollama_client
        for t in catalog.parse_hf_files(HF_FILES, "unsloth/Qwen3-30B-A3B-GGUF"):
            assert ollama_client.valid_model_name(t["name"])


class TestFit:
    @pytest.mark.parametrize("size, verdict", [
        (5_200_000_000, "fits"), (21_000_000_000, "tight"), (32_500_000_000, "too big"), (0, "")])
    def test_against_24_gb(self, size, verdict):
        assert catalog.fit(size, 24) == verdict

    def test_no_verdict_when_the_gpu_is_unknown(self):
        assert catalog.fit(5_000_000_000, 0) == ""


@pytest.fixture
def site():
    """A stand-in for the two sites, counting requests."""
    hits = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            hits.append(self.path)
            if self.path.startswith("/big"):
                body = b"x" * (catalog._MAX_BYTES + 10)
            elif self.path.startswith("/missing"):
                self.send_response(404); self.end_headers(); return
            else:
                body = json.dumps({"ok": True}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    catalog._cache.clear()
    yield f"http://127.0.0.1:{server.server_port}", hits
    server.shutdown()
    catalog._cache.clear()


class TestFetching:
    def test_answers_are_kept_for_an_hour(self, site):
        base, hits = site
        assert catalog._get(base + "/a", {"q": "x"}, as_json=True) == {"ok": True}
        assert catalog._get(base + "/a", {"q": "x"}, as_json=True) == {"ok": True}
        assert len(hits) == 1

    def test_an_oversized_answer_is_refused(self, site):
        with pytest.raises(catalog.CatalogError, match="too large"):
            catalog._get(site[0] + "/big")

    def test_a_missing_page_says_so(self, site):
        with pytest.raises(catalog.CatalogError, match="not found"):
            catalog._get(site[0] + "/missing")


class TestTheRoutes:
    def test_search_returns_results_and_where_they_came_from(self, client, monkeypatch):
        monkeypatch.setattr(catalog, "_get", lambda url, params=None, as_json=False: SEARCH_PAGE)
        data = client.get("/api/models/catalog?source=ollama&q=qwen").get_json()
        assert data["label"] == "Ollama library"
        assert data["results"][0]["name"] == "qwen3"

    def test_a_site_that_cannot_be_reached_is_a_message_with_a_link(self, client, monkeypatch):
        def down(*a, **k):
            raise catalog.CatalogError("could not reach huggingface.co: ConnectTimeout")
        monkeypatch.setattr(catalog, "_get", down)
        resp = client.get("/api/models/catalog?source=hf&q=qwen")
        assert resp.status_code == 502
        data = resp.get_json()
        assert "could not reach" in data["error"] and data["link"].startswith("https://huggingface.co")

    def test_tags_say_whether_they_fit_when_the_gpu_is_known(self, client, monkeypatch):
        monkeypatch.setattr(catalog, "_get", lambda url, params=None, as_json=False: HF_FILES)
        monkeypatch.setenv("GPU_MEMORY_GB", "24")
        data = client.get("/api/models/catalog/tags?source=hf&name=unsloth/Qwen3-30B-A3B-GGUF").get_json()
        assert [t["fit"] for t in data["tags"]] == ["fits", "fits", "too big"]

    def test_an_unknown_source_or_bad_name_is_refused(self, client):
        assert client.get("/api/models/catalog?source=elsewhere").status_code == 400
        assert client.get("/api/models/catalog/tags?source=ollama&name=../x").status_code == 400

    def test_off_means_no_browsing_either(self, client, monkeypatch):
        monkeypatch.setenv("MODEL_ADMIN", "off")
        assert client.get("/api/models/catalog?q=x").status_code == 403


class TestThePanel:
    def test_browse_sits_in_the_models_panel(self):
        page = chat_ui.render_page("t")
        assert 'id="mSource"' in page and 'id="mQuery"' in page
        assert '<option value="hf">Hugging Face</option>' in page
        assert "api/models/catalog?source=" in page
        assert "mNameEl.value = t.name; pullModel();" in page
