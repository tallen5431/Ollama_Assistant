"""Records that drift between models, and the four tools around them.

Cases come from a real log of 55 trips: start times written six different
ways, a trip saved twice with "Full Self-Driving Comp" as its start time,
elapsed times off by an hour, and a routine of plain names that left every
sum to whichever model answered.
"""

from __future__ import annotations

import importlib
import os
import sqlite3
from datetime import date, datetime

import pytest

import app as app_module
import backups
import chat_ui
import fields
import ollama_client
import records
import store
import totals
import values

NAMES = ["Start odometer", "End odometer", "Distance traveled", "Start time", "End time",
         "Elapsed time", "Average speed", "Total earnings", "Earnings per mile",
         "Earnings per hour"]


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setenv("CHAT_DB", str(tmp_path / "chat.db"))
    for key in ("CHAT_BACKUP_DIR", "CHAT_BACKUP_KEEP", "CHAT_AUTH", "CHAT_AUTH_USER",
                "CHAT_AUTH_PASSWORD", "MODEL_ADMIN"):
        monkeypatch.delenv(key, raising=False)
    yield tmp_path


@pytest.fixture
def client():
    return importlib.reload(app_module).app.test_client()


def keep(routine, kept, **values_):
    row = store.add_record(routine, {n: values_.get(n.replace(" ", "_").lower(), "") for n in NAMES})
    store.set_record_time(row["id"], datetime.fromisoformat(kept).timestamp())
    return row["id"]


class TestTimesWrittenSixWays:
    @pytest.mark.parametrize("text, iso", [
        ("17:35 (afternoon) (UTC-05:00) - 02 December 2026", "2026-12-02 17:35 UTC-05:00"),
        ("19:07 (Friday, November 20, 2026)", "2026-11-20 19:07"),
        ("04:00 (Saturday, November 21, 2026)", "2026-11-21 04:00"),
        ("2026-12-06 19:43 UTC-05:00", "2026-12-06 19:43 UTC-05:00"),
    ])
    def test_a_date_in_words_or_brackets_is_still_the_date(self, text, iso):
        assert values.parse_as(text, values.TIMESTAMP).text == iso

    @pytest.mark.parametrize("text", ["Full Self-Driving Comp", "16:08 (afternoon)"])
    def test_prose_and_bare_clocks_are_not_dates(self, text):
        assert values.parse_as(text, values.TIMESTAMP) is None

    def test_the_extraction_asks_for_one_shape(self):
        assert "YYYY-MM-DD HH:MM" in records._ASK_AS["timestamp"]


class TestTheSumsTheNamesImply:
    def test_all_five_from_plain_names(self):
        assert fields._sums_by_name(fields.parse(NAMES)) == [
            ("Distance traveled", "End odometer", "-", "Start odometer"),
            ("Elapsed time", "End time", "-", "Start time"),
            ("Average speed", "Distance traveled", "/", "Elapsed time"),
            ("Earnings per mile", "Total earnings", "/", "Distance traveled"),
            ("Earnings per hour", "Total earnings", "/", "Elapsed time"),
        ]

    def test_suggested_even_when_the_prompt_says_nothing(self):
        found = fields.suggest(NAMES, body="Read the trip screenshots")
        assert "Earnings per hour = Total earnings / Elapsed time" in found["record"]
        assert all("going by the names" in why for why in found["why"])

    def test_ambiguous_names_suggest_nothing(self):
        assert fields._sums_by_name(fields.parse(["Distance", "Time", "Notes"])) == []

    def test_the_preview_shows_the_corrections_without_writing_them(self):
        r = store.create_routine("Trip", "b", record=NAMES)
        rid = keep("Trip", "2026-09-26 21:46", start_odometer="105739 mi",
                   end_odometer="105811 mi", distance_traveled="72 mi",
                   start_time="2026-09-26 19:22", end_time="2026-09-26 21:42",
                   elapsed_time="2 hours", average_speed="36 mph", total_earnings="$75.71",
                   earnings_per_mile="$1.05", earnings_per_hour="$37.86")
        suggestion = store.routine_suggestion(r["id"])
        preview = store.preview_declaration("Trip", suggestion["record"])
        changed = {c["field"]: c["now"] for c in preview["changes"]}
        assert changed["Elapsed time"] == "2h 20m"
        assert changed["Earnings per hour"] == "$32.45"
        assert preview["of"] == 1
        stored = next(x for x in store.list_records() if x["id"] == rid)
        assert stored["fields"]["Elapsed time"] == "2h"

    def test_the_route_includes_the_preview_when_asked(self, client):
        r = store.create_routine("Trip", "b", record=NAMES)
        keep("Trip", "2026-11-02 22:46", start_odometer="108799 mi", end_odometer="108868 mi",
             distance_traveled="69 mi", total_earnings="$114.08",
             earnings_per_mile="1.651 miles per dollar")
        data = client.get(f"/api/routines/{r['id']}/suggestion?preview=1").get_json()
        assert any(c["now"] == "$1.65" for c in data["suggestion"]["preview"]["changes"])


class TestWhatTheLogCanShowByItself:
    def setup_log(self):
        # As the log is once the app does the arithmetic.
        store.create_routine("Trip", "b", record=fields.suggest(NAMES)["record"])
        ids = {}
        ids["good"] = keep("Trip", "2026-11-22 05:05", start_odometer="110960 mi",
                           end_odometer="111185 mi", start_time="2026-11-21 17:52",
                           end_time="2026-11-22 04:55", total_earnings="$289.16")
        ids["copy"] = keep("Trip", "2026-11-22 05:04", start_odometer="110960 mi",
                           end_odometer="111185 mi", start_time="Full Self-Driving Comp",
                           end_time="Traffic-Aware Cruise Control and Aut",
                           total_earnings="$289.16")
        ids["afternoon"] = keep("Trip", "2026-10-22 14:11", start_odometer="107423 mi",
                                end_odometer="107558 mi", start_time="13:49 (afternoon)",
                                end_time="21:14 (evening)", total_earnings="$177.61")
        ids["a"] = keep("Trip", "2026-10-21 06:03", start_odometer="107381 mi",
                        end_odometer="107414 mi", start_time="2026-10-20 18:34",
                        end_time="2026-10-20 21:35")
        ids["b"] = keep("Trip", "2026-10-21 06:01", start_odometer="107298 mi",
                        end_odometer="107375 mi", start_time="18:47", end_time="22:51")
        return ids

    def checks(self):
        return {r["id"]: r for r in store.annotate_records(store.list_records())}

    def test_a_trip_saved_twice_flags_the_worse_copy(self):
        ids = self.setup_log()
        got = self.checks()
        assert any("saved twice" in c["text"] for c in got[ids["copy"]]["checks"])
        assert not any("saved twice" in c["text"] for c in got[ids["good"]]["checks"])

    def test_text_where_a_time_should_be(self):
        ids = self.setup_log()
        texts = [c["text"] for c in self.checks()[ids["copy"]]["checks"]]
        assert any("“Full Self-Driving Comp” isn't a time" in t for t in texts)

    def test_a_trip_that_ends_after_it_was_saved_belongs_to_the_day_before(self):
        ids = self.setup_log()
        assert self.checks()[ids["afternoon"]]["trip"]["date"] == "2026-10-21"

    def test_overlapping_trips(self):
        ids = self.setup_log()
        assert any("Overlaps" in c["text"] for c in self.checks()[ids["b"]]["checks"])

    def test_the_copy_is_left_out_of_the_totals(self):
        self.setup_log()
        summary = store.records_summary("Trip")
        week = next(w for w in summary["weeks"] if w["key"] == "2026-11-16")
        assert week["count"] == 1

    def test_a_full_start_and_an_end_after_the_save(self):
        store.create_routine("Trip", "b", record=NAMES)
        rid = keep("Trip", "2026-10-22 14:11", start_odometer="1 mi", end_odometer="2 mi",
                   start_time="2026-10-22 13:49", end_time="2026-10-22 21:14")
        texts = [c["text"] for c in self.checks()[rid]["checks"]]
        assert any(t.startswith("Ends 22 Oct 21:14, after it was kept") for t in texts)


class TestBackups:
    def test_one_a_day_and_only_the_newest_kept(self, temp_db, monkeypatch):
        monkeypatch.setenv("CHAT_BACKUP_KEEP", "3")
        store.create_routine("Trip", "b", record=NAMES)
        for day in range(1, 6):
            backups.backup_now(date(2026, 12, day))
        names = [p.name for p in backups.existing()]
        assert names == ["chat-2026-12-05.db", "chat-2026-12-04.db", "chat-2026-12-03.db"]
        with sqlite3.connect(str(backups.existing()[0])) as conn:
            assert conn.execute("SELECT count(*) FROM routines").fetchone()[0] == 1

    def test_the_same_day_twice_is_one_copy(self):
        store.create_routine("Trip", "b", record=NAMES)
        first = backups.backup_now(date(2026, 12, 9))
        assert backups.backup_now(date(2026, 12, 9)) == first
        assert len(backups.existing()) == 1

    def test_off_means_off(self, monkeypatch):
        monkeypatch.setenv("CHAT_BACKUP_KEEP", "0")
        store.create_routine("Trip", "b", record=NAMES)
        assert backups.backup_now() is None

    def test_health_says_how_many(self, client):
        store.create_routine("Trip", "b", record=NAMES)
        backups.backup_now(date(2026, 12, 9))
        monkey = client.get("/api/health").get_json()["backups"]
        assert monkey["count"] == 1 and monkey["latest"] == "2026-12-09"


class TestTheDesktopsOllama:
    def test_a_version_error_says_what_to_do(self):
        message = ("pull model manifest: 412: model requires ollama version v0.40.21 or "
                   "newer (current version is v0.40.19)")
        assert ollama_client.needs_newer(message) == "0.40.21"
        assert ollama_client.needs_newer("file does not exist") == ""

    def test_the_download_error_is_rewritten(self, client, monkeypatch):
        def pull(name):
            raise ValueError("model requires ollama version v0.40.21 or newer "
                             "(current version is v0.40.19)")
            yield  # pragma: no cover
        monkeypatch.setattr(ollama_client, "pull_model", pull)
        body = client.post("/api/models/pull", json={"name": "qwen4:35b-a3b"}).get_data(as_text=True)
        assert "needs Ollama 0.40.21 or newer on the desktop" in body

    def test_health_carries_the_version_and_whats_loaded(self, client, monkeypatch):
        monkeypatch.setattr(app_module, "list_models", lambda *a, **k: [{"name": "qwen3:4b"}])
        monkeypatch.setattr(ollama_client, "get_ollama",
                            lambda path, timeout=None: {"version": "0.40.21"} if path == "/api/version"
                            else {"models": [{"name": "qwen3:4b", "size": 3e9, "size_vram": 3e9}]})
        desk = client.get("/api/health").get_json()["desktop"]
        assert desk["ollama_version"] == "0.40.21"
        assert desk["loaded"][0]["name"] == "qwen3:4b"


class TestThePage:
    def test_the_records_offer_and_chart(self):
        page = chat_ui.render_page("t")
        assert "The model is doing this log's arithmetic, and it drifts" in page
        assert "Let the app do the math" in page
        assert "/suggestion?preview=1" in page
        assert "function totalsChart(periods, columns)" in page

    def test_the_version_line_and_debug_report(self):
        page = chat_ui.render_page("t")
        assert 'id="mVersion"' in page
        assert '"Desktop: Ollama "' in page and '"Backups: "' in page
