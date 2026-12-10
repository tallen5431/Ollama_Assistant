"""Daily copies of the database, so a log you have spent hours correcting
cannot be lost to one bad edit, a corrupt write or a deleted file.

One copy a day, made with SQLite's own backup (consistent even while the app
is writing), kept beside the database in ``backups/``, the newest
``CHAT_BACKUP_KEEP`` (default 14) of them kept. The first one is made at
startup, before the app tidies or rechecks anything, so there is always a
copy from before any automatic change.
"""

from __future__ import annotations

import os
import re
import sqlite3
import threading
import time
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

import store
from config import logger

_NAME = re.compile(r"^chat-(\d{4}-\d{2}-\d{2})\.db$")
_lock = threading.Lock()
_started = False


def keep_count() -> int:
    try:
        return max(0, int(os.getenv("CHAT_BACKUP_KEEP", "14")))
    except ValueError:
        return 14


def folder() -> Path:
    explicit = os.getenv("CHAT_BACKUP_DIR", "").strip()
    return Path(explicit).expanduser() if explicit else store.db_path().parent / "backups"


def existing() -> List[Path]:
    """Backups on disk, newest first."""
    where = folder()
    if not where.is_dir():
        return []
    return sorted((p for p in where.iterdir() if _NAME.match(p.name)), reverse=True)


def backup_now(today: Optional[date] = None) -> Optional[Path]:
    """Today's copy, made if it is not there yet. None when backups are off
    or there is nothing to back up."""
    if not keep_count() or not store.db_path().exists():
        return None
    today = today or date.today()
    target = folder() / f"chat-{today.isoformat()}.db"
    with _lock:
        if target.exists():
            return target
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(".partial")
        source = sqlite3.connect(str(store.db_path()), timeout=30)
        try:
            copy = sqlite3.connect(str(partial))
            try:
                source.backup(copy)
            finally:
                copy.close()
        finally:
            source.close()
        os.replace(partial, target)
        for old in existing()[keep_count():]:
            try:
                old.unlink()
            except OSError:
                pass
    logger.info("Backed up the database to %s", target)
    return target


def status() -> Dict[str, Any]:
    found = existing()
    return {"keep": keep_count(), "count": len(found),
            "latest": _NAME.match(found[0].name).group(1) if found else "",
            "folder": str(folder())}


def start() -> None:
    """Back up now, then check once an hour whether a new day needs a copy."""
    global _started
    if _started or not keep_count():
        return
    _started = True
    try:
        backup_now()
    except Exception:  # noqa: BLE001 - a backup failing must never stop the app
        logger.exception("Could not back up the database")

    def loop() -> None:
        while True:
            time.sleep(3600)
            try:
                backup_now()
            except Exception:  # noqa: BLE001
                logger.exception("Could not back up the database")

    threading.Thread(target=loop, name="backups", daemon=True).start()
