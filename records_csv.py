"""The records log as a spreadsheet, out and back in.

Out: units move to the headers and cells hold bare numbers, so a spreadsheet
can sum and sort them (``distance (mi)`` over ``93``).

In: the same file, corrected in Excel or Sheets, comes back as edits. Each
cell is compared with what the export would write for that record *now*, so
only the cells someone actually changed count. A spreadsheet's own habits are
not edits: 115.90 saved as 115.9, a start time rewritten as 11/18/2026 17:36,
a value rounded for display. Blank cells are left alone rather than clearing
a reading, and rows that match nothing become new records only when they
name a routine and hold something.

``plan`` only works out what would change; the route shows that first and
applies it when asked, so nothing is written from a file nobody has looked at.
"""

from __future__ import annotations

import csv
import io
import re
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import store
import values

ID_COLUMN = "record_id"
FIXED = ("taken_at", "trip_date", "routine", ID_COLUMN)
MAX_ROWS = 20000

# Excel and Sheets read a leading =, + or @ as a formula, so a value that
# arrived here as text becomes something that runs when the file is opened.
_CSV_FORMULA = ("=", "+", "@", "\t", "\r")
# "-" is the awkward one: "-5 °C" is a reading, "-2+3" opens as 1.
_FORMULA_CHARS = re.compile(r"[+*/()!|=&^\[\]{}]")


def safe(value: Any) -> str:
    """One cell, with a leading formula character defused."""
    text = str(value or "")
    if text.startswith(_CSV_FORMULA):
        return "'" + text
    if text.startswith("-") and _FORMULA_CHARS.search(text):
        return "'" + text
    return text


def unsafe(text: str) -> str:
    """Undo ``safe``: the quote is ours, not part of the reading."""
    if text.startswith("'") and (text[1:].startswith(_CSV_FORMULA) or
                                 (text[1:].startswith("-") and _FORMULA_CHARS.search(text))):
        return text[1:]
    return text


def layout(rows: List[Dict[str, Any]]) -> Tuple[List[str], Dict[str, str], Dict[str, str]]:
    """Columns, their kinds and their header units, for these records.

    Declared kinds first, inference only where nothing was declared — the
    same order the table and the record writer use.
    """
    columns = store.record_columns(rows)
    declared: Dict[str, str] = {}
    for routine in {r["routine_name"] for r in rows}:
        for name, kind in store.declared_kinds(routine).items():
            declared.setdefault(name, kind)
    kinds, units = {}, {}
    for name in columns:
        seen = [r["fields"].get(name, "") for r in rows]
        kinds[name] = declared.get(name) or values.column_kind(seen, name)
        units[name] = values.unit_label(kinds[name], seen)
    return columns, kinds, units


def export(rows: List[Dict[str, Any]]) -> str:
    """Annotated records (with ``trip``) as CSV text."""
    columns, kinds, units = layout(rows)
    heads = [f"{n} ({units[n]})" if units[n] else n for n in columns]
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    # trip_date beside taken_at: the day the work was done, which is what a
    # spreadsheet should sort and group by — taken_at is only when it was saved.
    # record_id last, so it is out of the way and the import can find the row.
    writer.writerow(["taken_at", "trip_date", "routine"] + heads + [ID_COLUMN])
    for row in rows:
        stamp = datetime.fromtimestamp(row["created_at"]).isoformat(timespec="seconds")
        writer.writerow(
            [stamp, (row.get("trip") or {}).get("date", ""), safe(row["routine_name"])] +
            [safe(values.number_of(row["fields"].get(n, ""), kinds[n], n)) for n in columns] +
            [row["id"]])
    return buffer.getvalue()


# --- Reading a spreadsheet's way of writing things ----------------------------

_MDY = re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{2,4})(?:[ T]+(.*))?$")
_CLOCK = re.compile(r"^(\d{1,2}):(\d{2})(?::\d{2}(?:\.\d+)?)?\s*([AaPp][Mm])?(.*)$")
_NUMBER = re.compile(r"^-?(?:\d{1,3}(?:,\d{3})+|\d+)?(?:\.\d+)?$")


def _clock(text: str) -> str:
    """"4:53 PM" and "16:53:00" as "16:53"; anything after is kept."""
    m = _CLOCK.match(text.strip())
    if not m:
        return text.strip()
    hour, minute, half, rest = int(m.group(1)), m.group(2), m.group(3), m.group(4)
    if half:
        hour = hour % 12 + (12 if half.lower() == "pm" else 0)
    return f"{hour:02d}:{minute}{rest}".strip()


def timestamp(text: str) -> str:
    """A spreadsheet's rendering of a date and time, back in ISO form."""
    text = text.strip()
    m = _MDY.match(text)
    if m:
        month, day, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
        year += 2000 if year < 100 else 0
        if 1 <= month <= 12 and 1 <= day <= 31:
            date = f"{year:04d}-{month:02d}-{day:02d}"
            return f"{date} {_clock(m.group(4))}".strip() if m.group(4) else date
    m = re.match(r"^(\d{4}-\d{2}-\d{2})[ T]+(.*)$", text)
    if m:
        return f"{m.group(1)} {_clock(m.group(2))}"
    return _clock(text) if _CLOCK.match(text) else text


def _core(text: str) -> str:
    """The date and minute a timestamp names, without offset or seconds."""
    m = re.search(r"(\d{4}-\d{2}-\d{2} )?\d{2}:\d{2}", timestamp(text))
    if m:
        return m.group(0)
    m = re.match(r"^\d{4}-\d{2}-\d{2}$", timestamp(text))
    return m.group(0) if m else ""


def _decimals(text: str) -> int:
    return len(text.split(".", 1)[1]) if "." in text else 0


def same(cell: str, exported: str, kind: str) -> bool:
    """Whether a cell still says what the export wrote, allowing for how a
    spreadsheet rewrites numbers and dates when it saves."""
    a, b = cell.strip(), exported.strip()
    if a == b:
        return True
    if kind == values.TIMESTAMP:
        ca, cb = _core(a), _core(b)
        return bool(ca) and ca == cb
    na, nb = a.replace(",", ""), b.replace(",", "")
    if na and nb and _NUMBER.match(na) and _NUMBER.match(nb):
        # Rounded for display is not an edit: 3.1333 saved as 3.13.
        tolerance = 0.5 * 10 ** -min(_decimals(na), _decimals(nb)) + 1e-9
        return abs(float(na) - float(nb)) <= tolerance
    return False


def restore(cell: str, kind: str, unit: str) -> str:
    """A changed cell, with the unit its header carried put back."""
    text = cell.strip()
    bare = bool(_NUMBER.match(text.replace(",", ""))) and text not in ("", "-", ".")
    if kind == values.TIMESTAMP:
        return timestamp(text)
    if not bare or not unit or "/" in unit:
        return text
    if kind == values.MONEY:
        symbol = {"USD": "$"}.get(unit, unit if unit in ("£", "€", "$") else "$")
        # A spreadsheet drops trailing zeros (95.50 → 95.5); put the cents back.
        if _decimals(text) <= 2:
            text = f"{float(text.replace(',', '')):.2f}"
        return f"-{symbol}{text[1:]}" if text.startswith("-") else f"{symbol}{text}"
    if kind in (values.DISTANCE, values.SPEED):
        return f"{text} {unit}"
    if kind == values.DURATION:
        return f"{text} hours"
    return text


# --- Working out what a file would change ------------------------------------

_HEAD = re.compile(r"^(.*\S)\s*\(([^()]*)\)$")


def _field(head: str, known: List[str]) -> Tuple[str, str]:
    """The field a header names, and the unit in it."""
    head = " ".join(head.split())
    if head in known:
        return head, ""
    m = _HEAD.match(head)
    if m:
        return m.group(1), m.group(2).strip()
    return head, ""


def _when(text: str) -> Optional[float]:
    text = timestamp(unsafe(text.strip()))
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, fmt).timestamp()
        except ValueError:
            continue
    return None


def plan(text: str) -> Dict[str, Any]:
    """What importing this CSV would do, without doing it.

    ``changes``: one per edited cell of an existing record.
    ``new``: rows that match no record and name a routine.
    ``skipped``: rows that could not be used, with why.
    ``notes``: things worth saying once (an edited trip_date, a blank cell).
    """
    text = text.lstrip("﻿")
    reader = csv.reader(io.StringIO(text))
    try:
        header = next(reader)
    except StopIteration:
        return {"error": "The file is empty."}
    except csv.Error as exc:
        return {"error": f"Not a CSV file: {exc}"}
    header = [" ".join(h.lstrip("﻿").split()) for h in header]
    lower = [h.lower() for h in header]
    if "routine" not in lower:
        return {"error": "No 'routine' column — export the records first and edit that file."}

    existing = store.annotate_records(store.list_records(limit=100000))
    by_id = {r["id"]: r for r in existing}
    columns, kinds, units = layout(existing) if existing else ([], {}, {})
    fields = []                      # (index, field name, unit from header)
    for i, head in enumerate(header):
        if lower[i] in FIXED:
            continue
        if not head:
            continue
        name, unit = _field(head, columns)
        fields.append((i, name, unit))
    at = {name: lower.index(name) if name in lower else -1 for name in FIXED}

    changes, new, skipped, notes = [], [], [], []
    blanks = trip_edits = rows_seen = 0
    for line, row in enumerate(reader, start=2):
        if not any(c.strip() for c in row):
            continue
        rows_seen += 1
        if rows_seen > MAX_ROWS:
            skipped.append({"line": line, "reason": f"more than {MAX_ROWS} rows — the rest were not read"})
            break
        cell = lambda i: unsafe(row[i]) if 0 <= i < len(row) else ""
        routine = cell(at["routine"]).strip()
        record = by_id.get(cell(at[ID_COLUMN]).strip())
        if record is None and at[ID_COLUMN] < 0:
            # An export from before record_id: find it by when it was saved.
            when = _when(cell(at["taken_at"]))
            if when is not None:
                near = [r for r in existing if r["routine_name"] == routine
                        and abs(r["created_at"] - when) < 60]
                record = near[0] if len(near) == 1 else None
        if record is None:
            values_in = {name: restore(cell(i), kinds.get(name, ""), unit)
                         for i, name, unit in fields if cell(i).strip()}
            if cell(at[ID_COLUMN]).strip():
                skipped.append({"line": line, "reason": "its record_id is not in the log (deleted?)"})
            elif not routine:
                skipped.append({"line": line, "reason": "no routine named"})
            elif not values_in:
                skipped.append({"line": line, "reason": "nothing in it"})
            else:
                new.append({"line": line, "routine": routine, "fields": values_in,
                            "created_at": _when(cell(at["taken_at"]))})
            continue
        trip_cell = cell(at["trip_date"]).strip()
        if trip_cell and timestamp(trip_cell)[:10] != (record.get("trip") or {}).get("date", ""):
            trip_edits += 1
        for i, name, unit in fields:
            value = cell(i)
            current = record["fields"].get(name, "")
            kind = kinds.get(name) or values.column_kind([current], name)
            if not value.strip():
                blanks += 1 if current else 0
                continue
            if same(value, values.number_of(current, kind, name), kind):
                continue
            changes.append({"line": line, "id": record["id"], "routine": record["routine_name"],
                            "trip": (record.get("trip") or {}).get("start") or
                                    (record.get("trip") or {}).get("date", ""),
                            "field": name, "old": current,
                            "new": restore(value, kind, unit or units.get(name, ""))})
    if trip_edits:
        notes.append(f"{trip_edits} trip_date cell(s) differ from the log. trip_date is worked out "
                     "from the start time, so edit that column instead — trip_date edits are ignored.")
    if blanks:
        notes.append(f"{blanks} blank cell(s) where the log has a value were left as they are. "
                     "Clear a value in the Records table if you mean to.")
    return {"changes": changes, "new": new, "skipped": skipped, "notes": notes,
            "rows": rows_seen}


def apply(planned: Dict[str, Any]) -> Dict[str, int]:
    """Write a plan: one update per edited record, one insert per new row."""
    per_record: Dict[str, Dict[str, str]] = {}
    for change in planned.get("changes", []):
        per_record.setdefault(change["id"], {})[change["field"]] = change["new"]
    updated = sum(1 for rid, edit in per_record.items() if store.update_record(rid, edit))
    added = 0
    for row in planned.get("new", []):
        kept = store.add_record(row["routine"], row["fields"])
        if kept:
            added += 1
            if row.get("created_at"):
                store.set_record_time(kept["id"], row["created_at"])
    return {"updated": updated, "cells": len(planned.get("changes", [])), "added": added}
