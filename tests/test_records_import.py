"""A corrected copy of the records CSV, back in as edits.

The point is fixing a log in a spreadsheet: export, correct the dates and the
amounts, import. What must not happen is a spreadsheet's own habits being
taken for edits — 115.90 saved as 115.9, a start time rewritten as
11/18/2026 17:36 — or a blank cell wiping a reading.
"""

from __future__ import annotations

import csv
import importlib
import io
from datetime import datetime

import pytest

import app as app_module
import chat_ui
import records_csv
import store

DECL = ["Start odometer: distance", "End odometer: distance",
        "Distance traveled = End odometer - Start odometer",
        "Start time: timestamp", "End time: timestamp",
        "Elapsed time = End time - Start time",
        "Total earnings: money"]


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setenv("CHAT_DB", str(tmp_path / "chat.db"))
    yield


@pytest.fixture
def client(monkeypatch):
    for key in ("CHAT_AUTH", "CHAT_AUTH_USER", "CHAT_AUTH_PASSWORD"):
        monkeypatch.delenv(key, raising=False)
    return importlib.reload(app_module).app.test_client()


def keep(start, odo, miles, money, kept):
    record = store.add_record("Trip", {
        "Start odometer": f"{odo} mi", "End odometer": f"{odo + miles} mi",
        "Start time": start, "End time": "", "Total earnings": f"${money:.2f}"})
    store.set_record_time(record["id"], datetime.fromisoformat(kept).timestamp())
    return record["id"]


@pytest.fixture
def log():
    store.create_routine("Trip", "b", record=DECL)
    return {
        "a": keep("2026-11-17 16:32", 110315, 77, 108.57, "2026-11-18 00:36"),
        "b": keep("2026-11-18 17:36", 110392, 130, 137.90, "2026-11-18 00:35"),
    }


def exported(client):
    return list(csv.reader(io.StringIO(client.get("/api/records.csv").get_data(as_text=True))))


def written(rows):
    buffer = io.StringIO()
    csv.writer(buffer).writerows(rows)
    return buffer.getvalue()


def column(rows, name):
    return next(i for i, h in enumerate(rows[0]) if h.startswith(name))


class TestAnUntouchedFileChangesNothing:
    def test_straight_back_in(self, client, log):
        planned = records_csv.plan(written(exported(client)))
        assert planned["changes"] == [] and planned["new"] == [] and planned["skipped"] == []
        assert planned["rows"] == 2

    def test_after_a_spreadsheet_rewrote_numbers_and_dates(self, client, log):
        rows = exported(client)
        start, money = column(rows, "Start time"), column(rows, "Total earnings")
        for row in rows[1:]:
            iso = row[start]
            row[start] = datetime.strptime(iso, "%Y-%m-%d %H:%M").strftime("%-m/%-d/%Y %-I:%M %p")
            row[money] = row[money].rstrip("0")          # 137.90 → 137.9
        assert records_csv.plan(written(rows))["changes"] == []

    def test_a_value_rounded_for_display_is_not_an_edit(self):
        assert records_csv.same("3.13", "3.1333", "duration")
        assert not records_csv.same("3.5", "3.1333", "duration")


class TestCorrectionsComeBackAsEdits:
    def test_the_impossible_start_time_is_fixed(self, client, log):
        rows = exported(client)
        start = column(rows, "Start time")
        ids = column(rows, "record_id")
        row = next(r for r in rows[1:] if r[ids] == log["b"])
        row[start] = "2026-11-17 17:36"
        planned = records_csv.plan(written(rows))
        assert [(c["id"], c["field"], c["new"]) for c in planned["changes"]] == [
            (log["b"], "Start time", "2026-11-17 17:36")]
        assert records_csv.apply(planned) == {"updated": 1, "cells": 1, "added": 0}
        fixed = next(r for r in store.annotate_records(store.list_records()) if r["id"] == log["b"])
        assert fixed["trip"]["date"] == "2026-11-17"
        assert fixed["checks"] == [] or all(c["level"] != "error" for c in fixed["checks"])

    def test_a_bare_number_gets_its_unit_back(self, client, log):
        rows = exported(client)
        money, odo = column(rows, "Total earnings"), column(rows, "End odometer")
        rows[1][money] = "140"
        rows[1][odo] = "110525"
        planned = records_csv.plan(written(rows))
        assert sorted(c["new"] for c in planned["changes"]) == ["$140.00", "110525 mi"]
        records_csv.apply(planned)
        rid = rows[1][column(rows, "record_id")]
        record = next(r for r in store.list_records() if r["id"] == rid)
        assert record["fields"]["Total earnings"].startswith("$140")
        assert record["fields"]["End odometer"] == "110525 mi"

    def test_a_blank_cell_never_clears_a_reading(self, client, log):
        rows = exported(client)
        rows[1][column(rows, "Total earnings")] = ""
        planned = records_csv.plan(written(rows))
        assert planned["changes"] == []
        assert any("blank" in n for n in planned["notes"])

    def test_editing_trip_date_is_pointed_at_start_time(self, client, log):
        rows = exported(client)
        rows[1][1] = "2026-01-01"
        planned = records_csv.plan(written(rows))
        assert planned["changes"] == []
        assert any("start time" in n for n in planned["notes"])


class TestRowsThatMatchNothing:
    def test_a_new_row_becomes_a_new_record_on_its_own_date(self, client, log):
        rows = exported(client)
        row = [""] * len(rows[0])
        row[0] = "2026-11-10T21:00:00"
        row[2] = "Trip"
        row[column(rows, "Start odometer")] = "110100"
        row[column(rows, "End odometer")] = "110150"
        rows.append(row)
        planned = records_csv.plan(written(rows))
        assert len(planned["new"]) == 1
        assert records_csv.apply(planned)["added"] == 1
        added = [r for r in store.list_records() if r["id"] not in log.values()]
        assert datetime.fromtimestamp(added[0]["created_at"]).date().isoformat() == "2026-11-10"

    def test_a_deleted_record_is_skipped_with_a_reason(self, client, log):
        rows = exported(client)
        store.delete_record(log["a"])
        planned = records_csv.plan(written(rows))
        assert [s["reason"] for s in planned["skipped"]] == ["its record_id is not in the log (deleted?)"]

    def test_an_export_from_before_record_id_matches_by_when_it_was_kept(self, client, log):
        rows = [r[:-1] for r in exported(client)]
        start = column(rows, "Start time")
        rows[1][start] = "2026-11-16 09:00"
        planned = records_csv.plan(written(rows))
        assert len(planned["changes"]) == 1 and planned["new"] == []

    def test_not_an_export_is_refused(self):
        assert "routine" in records_csv.plan("a,b\n1,2\n")["error"]


class TestTheSpreadsheetsQuirks:
    @pytest.mark.parametrize("cell, iso", [
        ("11/18/2026 17:36", "2026-11-18 17:36"),
        ("11/18/2026 5:36 PM", "2026-11-18 17:36"),
        ("2026-11-18 17:36:00", "2026-11-18 17:36"),
        ("16:53:00", "16:53"),
        ("11/18/26", "2026-11-18"),
    ])
    def test_dates_come_back_iso(self, cell, iso):
        assert records_csv.timestamp(cell) == iso

    def test_a_defused_formula_loses_only_our_quote(self):
        assert records_csv.unsafe(records_csv.safe("=1+1")) == "=1+1"
        assert records_csv.unsafe("'quoted on purpose") == "'quoted on purpose"

    def test_excels_byte_order_mark_is_not_part_of_the_header(self, client, log):
        planned = records_csv.plan("﻿" + written(exported(client)))
        assert planned["changes"] == [] and planned["rows"] == 2


class TestTheRoute:
    def test_preview_then_apply(self, client, log):
        rows = exported(client)
        rows[1][column(rows, "Total earnings")] = "150"
        body = {"csv": written(rows)}
        preview = client.post("/api/records/import", json=body).get_json()
        assert len(preview["changes"]) == 1 and "applied" not in preview
        rid = preview["changes"][0]["id"]
        assert next(r for r in store.list_records() if r["id"] == rid)["fields"]["Total earnings"] != "$150"
        done = client.post("/api/records/import", json=dict(body, apply=True)).get_json()
        assert done["applied"]["updated"] == 1
        assert next(r for r in store.list_records() if r["id"] == rid)["fields"]["Total earnings"].startswith("$150")

    def test_a_missing_body_is_refused(self, client):
        assert client.post("/api/records/import", json={}).status_code == 400

    def test_the_records_page_has_an_import_button(self):
        page = chat_ui.render_page("t")
        assert "⤒ Import CSV" in page
        assert "api/records/import" in page
