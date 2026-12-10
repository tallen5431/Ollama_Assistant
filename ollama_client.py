#!/usr/bin/env python3
"""Thin HTTP client wrapper around an Ollama server.

Keeps all direct HTTP calls to Ollama in one place so ``app.py`` stays focused
on request/response shaping. Talks to the *native* Ollama API (``/api/chat``,
``/api/tags``).

Requests deliberately bypass any ambient HTTP proxy (``proxies=...``): the model
usually runs on your desktop reached over LAN/Tailscale, and a system proxy set
for internet traffic must not swallow that direct call.
"""

from __future__ import annotations

import json
import re
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

import requests

from config import get_ollama_base, get_timeouts, logger

# Never route Ollama calls through a proxy — the server is on the local
# network / tailnet and must be reached directly.
_NO_PROXY = {"http": None, "https": None}

# One pooled session, as web.py does: every call goes to the same host, and on
# a tailnet the TCP handshake is a meaningful share of a short request.
_SESSION = requests.Session()

# The installed-model list barely changes, and a single chat turn asks for it up
# to five times — once per /api/models field, then again from inside the
# streaming generator for vision routing. Each was a separate round trip to a
# desktop that may be asleep. Cached briefly, so pulling a model still shows up
# within seconds.
_TAGS_TTL = 5.0
_tags_cache: Optional[Tuple[float, List[Dict[str, Any]]]] = None
_tags_lock = threading.Lock()


def invalidate_models_cache() -> None:
    """Forget the cached tag list — for tests, and after anything that changes it."""
    global _tags_cache
    with _tags_lock:
        _tags_cache = None


def get_ollama(path: str, timeout: float | None = None) -> Dict[str, Any]:
    """GET JSON from Ollama and return parsed JSON, or raise ValueError."""
    url = get_ollama_base() + path
    # (connect, read): a generous read budget is right for a model that
    # thinks for minutes, but as a scalar it is also the connect budget —
    # and a sleeping tailnet peer drops the SYN rather than refusing it, so
    # the call hung for the whole five minutes before saying anything.
    timeout = get_timeouts() if timeout is None else timeout

    try:
        resp = _SESSION.get(url, timeout=timeout, proxies=_NO_PROXY)
    except requests.RequestException as exc:
        logger.error("Error calling Ollama at %s: %s", url, exc)
        raise ValueError(f"Could not reach Ollama at {get_ollama_base()}: {exc}") from exc

    return _parse(resp, url)


def post_ollama(path: str, payload: Dict[str, Any], timeout: float | None = None) -> Dict[str, Any]:
    """POST JSON to Ollama and return parsed JSON, or raise ValueError."""
    url = get_ollama_base() + path
    # (connect, read): a generous read budget is right for a model that
    # thinks for minutes, but as a scalar it is also the connect budget —
    # and a sleeping tailnet peer drops the SYN rather than refusing it, so
    # the call hung for the whole five minutes before saying anything.
    timeout = get_timeouts() if timeout is None else timeout

    try:
        resp = _SESSION.post(url, json=payload, timeout=timeout, proxies=_NO_PROXY)
    except requests.RequestException as exc:
        logger.error("Error calling Ollama at %s: %s", url, exc)
        raise ValueError(f"Could not reach Ollama at {get_ollama_base()}: {exc}") from exc

    return _parse(resp, url)


# ---------------------------------------------------------------------------
# Managing models: what is loaded, downloading, deleting, unloading
# ---------------------------------------------------------------------------

# A name as Ollama writes one: "qwen3:30b", "library/llama3.2:3b",
# "hf.co/user/repo:Q4_K_M". Nothing else reaches Ollama's model endpoints, so a
# typo is a clear refusal here rather than a confusing one from Ollama.
_MODEL_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]*(?:/[A-Za-z0-9._\-]+)*(?::[A-Za-z0-9._\-]+)?$")


def valid_model_name(name: str) -> bool:
    return bool(name) and len(name) <= 200 and bool(_MODEL_NAME.match(name))


def server_version(timeout: Any = None) -> str:
    """The desktop's Ollama version ("0.40.19"), or "" if it does not say."""
    data = get_ollama("/api/version", timeout=timeout or (get_timeouts()[0], 5))
    return str(data.get("version") or "")


_NEEDS = re.compile(r"requires? (?:a newer version of )?ollama(?: version)? v?(\d+(?:\.\d+)+)", re.I)


def needs_newer(message: str) -> str:
    """The Ollama version a download error asks for, or ""."""
    m = _NEEDS.search(message or "")
    return m.group(1) if m else ""


def loaded_models() -> List[Dict[str, Any]]:
    """Models in memory now, with how much VRAM each holds (Ollama /api/ps)."""
    data = get_ollama("/api/ps", timeout=(get_timeouts()[0], 10))
    models = data.get("models")
    return [m for m in models if isinstance(m, dict)] if isinstance(models, list) else []


def unload_model(name: str) -> None:
    """Drop a model from memory now rather than when its keep-alive runs out."""
    post_ollama("/api/generate", {"model": name, "keep_alive": 0},
                timeout=(get_timeouts()[0], 60))


def load_model(name: str, keep_alive: Any = None) -> None:
    """Load a model into memory now, so the first answer does not wait for it.

    An empty generate request is Ollama's way of saying "load this": no
    tokens are produced. The read timeout is long because a 20 GB model
    coming off disk can take most of a minute.
    """
    payload: Dict[str, Any] = {"model": name}
    if keep_alive not in (None, ""):
        payload["keep_alive"] = keep_alive
    post_ollama("/api/generate", payload, timeout=(get_timeouts()[0], 300))


def delete_model(name: str) -> None:
    """Remove a model from disk. Raises ValueError with Ollama's reason."""
    url = get_ollama_base() + "/api/delete"
    try:
        resp = _SESSION.delete(url, json={"model": name},
                               timeout=(get_timeouts()[0], 60), proxies=_NO_PROXY)
    except requests.RequestException as exc:
        raise ValueError(f"Could not reach Ollama at {get_ollama_base()}: {exc}") from exc
    invalidate_models_cache()
    if resp.status_code == 404:
        raise ValueError(f"{name} is not installed")
    if not resp.ok:
        raise ValueError(f"Ollama returned HTTP {resp.status_code}: {resp.text[:256]}")


def pull_model(name: str) -> Iterator[Dict[str, Any]]:
    """Download a model, yielding Ollama's progress lines as they arrive.

    Each line is ``{"status", "digest"?, "total"?, "completed"?}``; an
    ``{"error"}`` line is raised as ValueError. The read timeout is per chunk,
    not for the whole download — a 19 GB model takes as long as it takes, but
    a connection that goes silent for minutes has stopped.
    """
    url = get_ollama_base() + "/api/pull"
    try:
        resp = _SESSION.post(url, json={"model": name, "stream": True},
                             timeout=(get_timeouts()[0], 300), stream=True,
                             proxies=_NO_PROXY)
    except requests.RequestException as exc:
        raise ValueError(f"Could not reach Ollama at {get_ollama_base()}: {exc}") from exc
    try:
        if not resp.ok:
            raise ValueError(f"Ollama returned HTTP {resp.status_code}: {resp.text[:256]}")
        for raw in resp.iter_lines():
            if not raw:
                continue
            try:
                line = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(line, dict):
                continue
            if line.get("error"):
                raise ValueError(str(line["error"]))
            yield line
    except requests.RequestException as exc:
        raise ValueError(f"The download stopped: {exc}") from exc
    finally:
        resp.close()
        invalidate_models_cache()


def embed(model: str, inputs: List[str], timeout: float = 30.0) -> List[List[float]]:
    """One embedding vector per input, from an Ollama embedding model.

    Short timeout: this picks which parts of a page to keep, and a caller that
    gets nothing back falls back to keyword matching rather than waiting.
    """
    data = post_ollama("/api/embed", {"model": model, "input": list(inputs)},
                       timeout=(get_timeouts()[0], timeout))
    vectors = data.get("embeddings")
    if not isinstance(vectors, list):
        raise ValueError("Ollama returned no embeddings")
    return vectors


def _parse(resp: requests.Response, url: str) -> Dict[str, Any]:
    """Validate an Ollama HTTP response and return its JSON body."""
    if not resp.ok:
        logger.error("Ollama error (%s): %s", resp.status_code, resp.text[:512])
        raise ValueError(
            f"Ollama returned HTTP {resp.status_code}: {resp.text[:256]}"
        )
    try:
        data = resp.json()
    except ValueError as exc:
        logger.error("Invalid JSON from Ollama at %s: %s", url, resp.text[:512])
        raise ValueError("Invalid JSON from Ollama") from exc
    # Callers index this like an object; a bare array or string would raise
    # AttributeError past the ValueError handlers and become a bare 500.
    if not isinstance(data, dict):
        logger.error("Unexpected JSON shape from Ollama at %s: %s", url, type(data).__name__)
        raise ValueError("Unexpected JSON from Ollama (expected an object)")
    return data


def list_models(timeout: Any = None, fresh: bool = False) -> List[Dict[str, Any]]:
    """Return the list of installed models from Ollama's ``/api/tags``.

    Memoised for a few seconds. A single chat turn asked for this up to five
    times — three fields of /api/models, then vision routing from inside the
    streaming generator — and each was its own round trip to a machine that may
    be asleep. Pass ``fresh=True`` to force a call.

    ``timeout`` is for callers on a latency-sensitive path: the health probe
    runs on every page load and must not inherit the reply timeout, which is
    sized for a 30b model thinking, not for listing tags.

    A failure is not cached: the desktop waking up should show models on the
    next attempt, not after the TTL.
    """
    global _tags_cache
    if not fresh:
        cached = _tags_cache
        if cached is not None and (time.monotonic() - cached[0]) < _TAGS_TTL:
            return cached[1]

    data = get_ollama("/api/tags", timeout=timeout)
    models = data.get("models") or data.get("tags") or []
    models = models if isinstance(models, list) else []
    with _tags_lock:
        _tags_cache = (time.monotonic(), models)
    return models


def _rejected_think(exc: Exception) -> bool:
    """Whether this error is Ollama refusing the "think" field specifically.

    A transport failure and a 400 both surface as ValueError from post_ollama,
    and only the second is worth retrying. post_ollama puts the response body
    in the message, so the check is on that; a build that words it differently
    simply does not get the retry, which is the safe direction.
    """
    text = str(exc).lower()
    if "could not reach ollama" in text:
        return False
    return "think" in text


def chat(
    model: str,
    messages: List[Dict[str, str]],
    options: Dict[str, Any] | None = None,
    think: bool | None = None,
    keep_alive: Any = None,
) -> str:
    """Send a chat completion (non-streaming) and return the reply text.

    ``think=False`` asks a reasoning model to skip its scratchpad. For a short
    structured reply — a routing decision, a transcription — the reasoning is
    pure cost: it burns the token budget before the answer starts, so the reply
    comes back truncated mid-thought with nothing usable in it.

    ``keep_alive="0"`` unloads the model as soon as it replies. Helper models —
    the search planner, the image reader — otherwise sit in VRAM for Ollama's
    default five minutes after a one-shot call, which on a single-GPU desktop
    is VRAM the answering model wanted.

    Ollama only learned ``think`` in 0.9, and older builds reject an unknown
    key, so a rejection retries once without it rather than failing the call.
    """
    payload: Dict[str, Any] = {"model": model, "messages": messages, "stream": False}
    if options:
        payload["options"] = options
    if think is not None:
        payload["think"] = think
    if keep_alive is not None:
        payload["keep_alive"] = keep_alive

    try:
        data = post_ollama("/api/chat", payload)
    except ValueError as exc:
        # Only an Ollama that refused *this field* earns a second attempt.
        # Retrying on any ValueError meant an unreachable host — which raises
        # the same type — was dialled twice, doubling an already long connect
        # timeout on the one path (search planning) that runs before the user
        # sees a single token, and logging a misleading reason for it.
        if think is None or not _rejected_think(exc):
            raise
        logger.info("Ollama rejected think=%s for %s; retrying without it", think, model)
        payload.pop("think")
        data = post_ollama("/api/chat", payload)

    message = data.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    return content or data.get("response") or ""


def chat_stream(
    model: str,
    messages: List[Dict[str, str]],
    options: Dict[str, Any] | None = None,
    keep_alive: Any = None,
) -> Iterator[str]:
    """Stream a chat completion, yielding raw NDJSON lines from Ollama.

    Each line is a JSON object: incremental ``{"message": {"content": "..."}}``
    chunks (and ``"thinking"`` for reasoning models), ending with a
    ``{"done": true, "eval_count": ..., "eval_duration": ...}`` summary that
    carries the token-usage stats.

    ``keep_alive`` is how long Ollama holds the model in VRAM afterwards — set
    OLLAMA_KEEP_ALIVE to keep a big answering model resident between turns and
    skip its load time, at the cost of the VRAM.
    """
    url = get_ollama_base() + "/api/chat"
    payload: Dict[str, Any] = {"model": model, "messages": messages, "stream": True}
    if options:
        # e.g. {"num_ctx": 8192} — Ollama's default window is small, and an
        # attached web page will silently push the conversation out of it.
        payload["options"] = options
    if keep_alive is not None:
        payload["keep_alive"] = keep_alive

    try:
        resp = _SESSION.post(
            url, json=payload, stream=True, timeout=get_timeouts(), proxies=_NO_PROXY
        )
    except requests.RequestException as exc:
        logger.error("Error calling Ollama at %s: %s", url, exc)
        raise ValueError(f"Could not reach Ollama at {get_ollama_base()}: {exc}") from exc

    if not resp.ok:
        text = resp.text[:256]
        resp.close()
        logger.error("Ollama error (%s): %s", resp.status_code, text)
        raise ValueError(f"Ollama returned HTTP {resp.status_code}: {text}")

    # Decode explicitly rather than via iter_lines(decode_unicode=True): that
    # flag is a silent no-op when the response has no inferable encoding, and
    # Ollama streams "application/x-ndjson" with no charset, so requests would
    # hand back raw bytes. Always yield str so callers can treat it as text.
    with resp:
        for raw in resp.iter_lines():
            if raw:
                yield raw.decode("utf-8", errors="replace")


# Markers Ollama reports for models that accept images. "clip" covers the llava
# family, "mllama" covers llama3.2-vision; the name check catches builds whose
# details block is sparse, which varies by Ollama version.
# Deliberately no "gemma3": Ollama reports that family for the text-only
# gemma3:270m and :1b as well as the vision-capable sizes, so the family
# alone cannot tell them apart. The capability list below does.
_VISION_FAMILIES = {"clip", "mllama", "qwen2vl", "qwen2_5_vl", "siglip"}
_VISION_NAMES = ("llava", "vision", "minicpm-v", "moondream", "vl", "bakllava", "ocr")

# Models built to transcribe an image rather than reason about one. They are the
# best choice for pulling exact text out of a screenshot and a poor choice for
# answering a question about it, so the two roles are kept apart.
_OCR_NAMES = ("ocr", "got-ocr", "trocr", "donut")


def model_name(model: Dict[str, Any]) -> str:
    """The name Ollama would accept for this /api/tags entry."""
    if not isinstance(model, dict):
        return ""
    return str(model.get("name") or model.get("model") or "")


def is_ocr(model: Dict[str, Any]) -> bool:
    """Whether the model is a text-extraction specialist rather than a VLM."""
    return any(marker in model_name(model).lower() for marker in _OCR_NAMES)


def has_vision(model: Dict[str, Any]) -> bool:
    """Whether an /api/tags entry describes a model that can read images."""
    if not isinstance(model, dict):
        return False
    # Ollama's explicit capability list is authoritative wherever it is present,
    # so it is checked FIRST. Deciding on the family instead declares
    # gemma3:270m vision-capable, and being smallest it would then win both the
    # auto-switch and the reader role — sending a screenshot to a blind model.
    caps = model.get("capabilities")
    if isinstance(caps, list) and caps:
        return any(str(c).lower() == "vision" for c in caps)

    details = model.get("details")
    if isinstance(details, dict):
        families = details.get("families") or []
        if isinstance(families, list):
            if {str(f).lower() for f in families} & _VISION_FAMILIES:
                return True
        if str(details.get("family") or "").lower() in _VISION_FAMILIES:
            return True
    return any(marker in model_name(model).lower() for marker in _VISION_NAMES)


def vision_models(include_ocr: bool = True) -> List[str]:
    """Names of installed models that can read images, smallest first.

    Smallest first because both callers want a cheap pass rather than the best
    possible one, and because silently loading a 19 GB model because someone
    pasted a screenshot is a poor surprise.

    ``include_ocr=False`` drops the transcription specialists, which is what you
    want when choosing a model to *answer* a question about an image.
    """
    try:
        models = list_models()
    except ValueError:
        return []
    picked = [
        (m.get("size") or 0, model_name(m))
        for m in models
        if has_vision(m) and (include_ocr or not is_ocr(m))
    ]
    return [name for _, name in sorted(picked) if name]


def ocr_models() -> List[str]:
    """Installed text-extraction models, smallest first."""
    try:
        models = list_models()
    except ValueError:
        return []
    picked = [(m.get("size") or 0, model_name(m)) for m in models if is_ocr(m)]
    return [name for _, name in sorted(picked) if name]
