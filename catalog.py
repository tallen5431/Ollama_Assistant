"""What there is to download: the Ollama library and GGUF models on Hugging Face.

Ollama pulls from two places by name. ``qwen3:8b`` comes from ollama.com, and
``hf.co/<user>/<repo>:<quant>`` comes straight from a Hugging Face GGUF repo,
which is where new models and community fine-tunes show up first.

Hugging Face has a documented JSON API. ollama.com does not, so its search and
tags pages are read as HTML. That is the fragile half: when the markup changes,
the parser here finds nothing, and the page says so with a link to the site
rather than showing an empty list as if there were no models.

Everything is fetched by the server (the NucBox), never the browser, and kept
for an hour, so browsing does not hit either site on every keystroke.
"""

from __future__ import annotations

import html
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

import requests

from config import logger

OLLAMA = "https://ollama.com"
HF = "https://huggingface.co"
_TTL = 3600
_MAX_BYTES = 3_000_000
_TIMEOUT = (5, 15)
_HEADERS = {"User-Agent": "ollama-assistant-catalog/1", "Accept-Language": "en"}

_cache: Dict[str, Tuple[float, Any]] = {}
_cache_lock = threading.Lock()


class CatalogError(Exception):
    """The site could not be reached or read; the message says which."""


def _get(url: str, params: Optional[Dict[str, Any]] = None, as_json: bool = False) -> Any:
    key = url + "?" + "&".join(f"{k}={v}" for k, v in sorted((params or {}).items()))
    now = time.time()
    with _cache_lock:
        hit = _cache.get(key)
        if hit and now - hit[0] < _TTL:
            return hit[1]
    try:
        resp = requests.get(url, params=params, headers=_HEADERS, timeout=_TIMEOUT, stream=True)
        if resp.status_code == 404:
            raise CatalogError("not found")
        resp.raise_for_status()
        body = resp.raw.read(_MAX_BYTES + 1, decode_content=True)
    except CatalogError:
        raise
    except requests.RequestException as exc:
        raise CatalogError(f"could not reach {url.split('/')[2]}: {exc.__class__.__name__}") from exc
    if len(body) > _MAX_BYTES:
        raise CatalogError("the answer was too large")
    text = body.decode(resp.encoding or "utf-8", errors="replace")
    if as_json:
        import json
        try:
            value = json.loads(text)
        except ValueError as exc:
            raise CatalogError("the answer was not JSON") from exc
    else:
        value = text
    with _cache_lock:
        if len(_cache) > 200:
            _cache.clear()
        _cache[key] = (now, value)
    return value


def _text(fragment: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", fragment))).strip()


# --- ollama.com --------------------------------------------------------------

_NAME = r"[a-z0-9][a-z0-9._-]*(?:/[a-z0-9._-]+)?"
_SIZE = re.compile(r"\b(\d+(?:\.\d+)?)\s?(GB|MB|TB)\b", re.I)
_CONTEXT = re.compile(r"\b(\d+(?:\.\d+)?[KM])\b(?!B)")


def _attr_spans(block: str, attr: str) -> List[str]:
    return [_text(m) for m in re.findall(
        r"<[^>]*\b" + attr + r"\b[^>]*>(.*?)</", block, re.S | re.I)]


def parse_ollama_search(page: str) -> List[Dict[str, Any]]:
    """Models on an ollama.com search page, in the order shown."""
    results: List[Dict[str, Any]] = []
    blocks = re.split(r"<li\b[^>]*\bx-test-model\b", page)[1:]
    for block in blocks:
        block = block.split("</li>", 1)[0]
        link = re.search(r'href="/(?:library/)?(' + _NAME + r')"', block)
        titles = _attr_spans(block, "x-test-search-response-title")
        name = (titles[0] if titles else (link.group(1) if link else "")).strip()
        if not name:
            continue
        desc = re.search(r"<p\b[^>]*>(.*?)</p>", block, re.S)
        pulls = _attr_spans(block, "x-test-pull-count")
        updated = _attr_spans(block, "x-test-updated")
        path = link.group(1) if link else name
        results.append({
            "name": name,
            "description": _text(desc.group(1)) if desc else "",
            "capabilities": _attr_spans(block, "x-test-capability"),
            "sizes": _attr_spans(block, "x-test-size"),
            "pulls": pulls[0] if pulls else "",
            "updated": updated[0] if updated else "",
            "url": f"{OLLAMA}/library/{path}" if "/" not in path else f"{OLLAMA}/{path}",
        })
    if results:
        return results
    # The attributes went away: fall back to every distinct library link.
    seen = []
    for name in re.findall(r'href="/library/(' + _NAME + r')"', page):
        if name not in seen:
            seen.append(name)
    return [{"name": n, "description": "", "capabilities": [], "sizes": [],
             "pulls": "", "updated": "", "url": f"{OLLAMA}/library/{n}"} for n in seen]


def parse_ollama_tags(page: str, model: str) -> List[Dict[str, Any]]:
    """Every tag on a model's tags page, with its download size and context."""
    base = model.split(":")[0]
    pattern = re.compile(r'href="/(?:library/)?(' + re.escape(base) + r':[A-Za-z0-9._-]+)"')
    hits = list(pattern.finditer(page))
    tags: Dict[str, Dict[str, Any]] = {}
    for i, hit in enumerate(hits):
        name = hit.group(1)
        chunk = _text(page[hit.end(): hits[i + 1].start() if i + 1 < len(hits) else hit.end() + 3000])
        size = _SIZE.search(chunk)
        context = _CONTEXT.search(chunk[size.end():] if size else chunk)
        entry = tags.setdefault(name, {"name": name, "size": "", "bytes": 0, "context": ""})
        if size and not entry["size"]:
            entry["size"] = size.group(0).replace(" ", "")
            entry["bytes"] = _bytes(size.group(1), size.group(2))
            entry["context"] = context.group(1) if context else ""
    return list(tags.values())


def _bytes(number: str, unit: str) -> int:
    return int(float(number) * {"MB": 1e6, "GB": 1e9, "TB": 1e12}[unit.upper()])


def search_ollama(query: str) -> List[Dict[str, Any]]:
    page = _get(f"{OLLAMA}/search", {"q": query} if query else None)
    return parse_ollama_search(page)


def ollama_tags(model: str) -> List[Dict[str, Any]]:
    base = model.split(":")[0]
    return parse_ollama_tags(_get(f"{OLLAMA}/library/{quote(base)}/tags"), base)


# --- Hugging Face ------------------------------------------------------------

_QUANT = re.compile(
    r"(?:^|[-_.])((?:I?Q\d(?:_[0-9A-Z]+)*)|BF16|F16|F32|FP16)(?=\.gguf$|[-_.])", re.I)


def _short_count(n: Any) -> str:
    n = int(n or 0)
    for step, unit in ((1e6, "M"), (1e3, "K")):
        if n >= step:
            return f"{n / step:.1f}".rstrip("0").rstrip(".") + unit
    return str(n)


def parse_hf_search(data: Any) -> List[Dict[str, Any]]:
    out = []
    for m in data if isinstance(data, list) else []:
        repo = str(m.get("id") or m.get("modelId") or "")
        if not repo or "/" not in repo:
            continue
        tags = [t for t in m.get("tags") or [] if isinstance(t, str)]
        caps = [t for t in ("vision", "image-text-to-text", "conversational") if t in tags or m.get("pipeline_tag") == t]
        out.append({
            "name": repo,
            "description": str(m.get("pipeline_tag") or ""),
            "capabilities": ["vision" if c == "image-text-to-text" else c for c in caps],
            "sizes": [],
            "pulls": _short_count(m.get("downloads")) + " downloads/month" if m.get("downloads") else "",
            "updated": str(m.get("lastModified") or "")[:10],
            "url": f"{HF}/{repo}",
        })
    return out


def parse_hf_files(data: Any, repo: str) -> List[Dict[str, Any]]:
    """One downloadable quantization per GGUF file, as Ollama names it.

    Split files (``-00001-of-00003``) and vision projectors (``mmproj``) are
    left out: Ollama fetches a projector along with the model itself, and it
    cannot pull a split GGUF from Hugging Face.
    """
    files = data.get("siblings") if isinstance(data, dict) else None
    tags: Dict[str, Dict[str, Any]] = {}
    for f in files or []:
        path = str(f.get("rfilename") or "")
        name = path.rsplit("/", 1)[-1]
        if not name.lower().endswith(".gguf") or "mmproj" in name.lower() \
                or re.search(r"-\d{5}-of-\d{5}", name):
            continue
        quant = _QUANT.search(name)
        if not quant:
            continue
        q = quant.group(1).upper()
        size = int(f.get("size") or (f.get("lfs") or {}).get("size") or 0)
        if q not in tags:
            tags[q] = {"name": f"hf.co/{repo}:{q}", "size": _human(size), "bytes": size, "context": ""}
    return sorted(tags.values(), key=lambda t: t["bytes"])


def _human(size: int) -> str:
    return f"{size / 1e9:.1f}GB" if size >= 1e9 else (f"{size / 1e6:.0f}MB" if size else "")


def search_hf(query: str) -> List[Dict[str, Any]]:
    params = {"filter": "gguf", "sort": "downloads", "direction": "-1", "limit": "30"}
    if query:
        params["search"] = query
    return parse_hf_search(_get(f"{HF}/api/models", params, as_json=True))


def hf_files(repo: str) -> List[Dict[str, Any]]:
    return parse_hf_files(_get(f"{HF}/api/models/{repo}", {"blobs": "true"}, as_json=True), repo)


# --- What the routes call ----------------------------------------------------

SOURCES = {
    "ollama": ("Ollama library", f"{OLLAMA}/library", search_ollama, ollama_tags),
    "hf": ("Hugging Face (GGUF)", f"{HF}/models?library=gguf", search_hf, hf_files),
}


def fit(size_bytes: int, gpu_gb: float) -> str:
    """How a download of this size sits in the GPU, if its memory is known."""
    if not size_bytes or gpu_gb <= 0:
        return ""
    need = size_bytes / 1e9
    if need <= gpu_gb * 0.8:
        return "fits"
    if need <= gpu_gb:
        return "tight"
    return "too big"


def search(source: str, query: str) -> List[Dict[str, Any]]:
    try:
        return SOURCES[source][2](query.strip()[:100])
    except CatalogError:
        raise
    except Exception as exc:  # noqa: BLE001 - a parser surprise is a message, not a 500
        logger.exception("Catalog search failed")
        raise CatalogError(f"could not read the results: {exc}") from exc


def tags(source: str, name: str) -> List[Dict[str, Any]]:
    try:
        return SOURCES[source][3](name)
    except CatalogError:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("Catalog tags failed")
        raise CatalogError(f"could not read the sizes: {exc}") from exc
