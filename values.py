#!/usr/bin/env python3
"""Put a recorded value into a standard shape without changing what it says.

A routine's fields are written by whichever model answered, in whatever words
it reached for that day. One log of the same trip, twice, five minutes apart:

    "102,072"      "102,072 mi"       "100,409 miles"
    93             93 mi              66 miles
    $1.2465        $1.24 per mile     $0.55 per mile ($36.00 / 66 mi)
    21.2 mph       ≈ 23.21 mph        21.70 MPH

Every one of those is correct. None of them sorts, sums, or compares against
the row above it, which is what a log is for.

**The rule this module works to: normalise the presentation, never the number.**
`$1.2465` does not become `$1.25`, and `$36.00` does not become `$36`. Rounding
is a change to the data, and the whole point of a record is that it still says
in a year what it said today. What gets removed is only ever decoration — a
thousands separator, a repeated unit, an "approximately", a parenthetical
showing the working — and the caller keeps the original string alongside, so
even the decoration is recoverable.

Nothing here asks a model anything. It is ordinary parsing over values a model
already produced, which is the right tool once the shapes are this small and
this repetitive — and unlike the extraction step it cannot invent a figure.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Dict, List, NamedTuple, Optional

# The kinds a column can be. "text" is the honest fallback and the default:
# a value this cannot read is passed through untouched rather than mangled.
MONEY, DISTANCE, SPEED, DURATION, TIMESTAMP, NUMBER, TEXT = (
    "money", "distance", "speed", "duration", "timestamp", "number", "text")

KINDS = (MONEY, DISTANCE, SPEED, DURATION, TIMESTAMP, NUMBER, TEXT)

# What each kind is measured in, for a column header. Money is deliberately
# absent: the symbol is part of the value and there is no reason to assume USD.
UNITS = {DISTANCE: "mi", SPEED: "mph", DURATION: "hours"}


class Value(NamedTuple):
    """One parsed value.

    ``digits`` is the number exactly as it was written, minus separators — it
    is what gets rendered back out, so that precision survives a round trip.
    ``number`` is the same thing as a float, for arithmetic and for sorting,
    where the extra digits do not matter and being a number does.
    """
    kind: str
    digits: str
    number: float
    unit: str = ""
    text: str = ""          # the canonical rendering
    approximate: bool = False


# A model showing its working: "$0.55 per mile ($36.00 / 66 mi)". The answer is
# outside the bracket and the bracket is a second, differently-formatted copy of
# the inputs — which is exactly what a naive "first number" match would grab.
#
# Except a timezone, which arrives in brackets too: "at 20:06 (evening)
# (UTC-04:00)". Stripping that threw away the one part of a timestamp that
# cannot be recovered by looking at it again — a trip at 20:06 in an unstated
# zone is not the same fact as one at 20:06 UTC-04:00, and every row logged
# while travelling would have been quietly wrong.
_WORKING = re.compile(r"\s*\((?![^()]*(?:UTC|GMT))[^()]*\)", re.I)

# "or 3.35 hours", "≈", "about". The value is not less true without them.
_HEDGE = re.compile(r"(?:≈|~|\bapprox(?:\.|imately)?\b|\babout\b|\baround\b)\s*", re.I)

# A number, whole or fractional, with or without thousands separators, and
# with or without a leading minus. Both of the optional parts were missing at
# first and both silently changed the figure rather than failing to read it:
# "-$12.50" came out as "$12.50" — a refund recorded as income — and ".5 mi"
# came out as "5 mi", ten times the distance. A parser that cannot read a value
# must leave it alone; one that reads it wrongly is worse than not having one.
_NUM = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+"
_SIGNED = r"(-?\s*(?:" + _NUM + r"))"

# The sign may sit either side of the symbol: -$12.50 and $-12.50 both occur.
_MONEY_RE = re.compile(r"(-)?\s*([$£€])\s*(-)?\s*(" + _NUM + r")")
# Speed is every way of saying distance-over-time, not only the abbreviations.
# "18.6 miles per hour" and "36 mi/hour" were read as 18.6 and 36 *miles*: the
# distance pattern matched the front, and "per hour" is allowed to trail a
# quantity, so a speed became a distance with its denominator thrown away. In
# a column of speeds written that way the column voted "distance" and tidying
# rewrote every one of them as miles.
_PER_HOUR = r"(?:\s*/\s*|\s+per\s+|\s+an\s+)(?:h|hr|hour)s?\b"
_SPEED_RE = re.compile(
    _SIGNED + r"\s*(mph\b|kph\b|kmh\b"
    r"|(?:mi|miles?|km|kilomet(?:er|re)s?)" + _PER_HOUR + r")", re.I)
# And a distance is not followed by a time it is divided by.
_DISTANCE_RE = re.compile(
    _SIGNED + r"\s*(mi\b|miles?\b|km\b|kilometres?\b|kilometers?\b)(?!" + _PER_HOUR + r")",
    re.I)
_BARE_RE = re.compile(r"^\s*" + _SIGNED + r"\s*$")

# "4 hours 25 minutes", "3 hours and 8 minutes", "3.35 hours", "45 minutes".
_HOURS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:h\b|hr?s?\b|hours?\b)", re.I)
_MINS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:m\b|mins?\b|minutes?\b)", re.I)
_CLOCK_RE = re.compile(r"^\s*(\d{1,3}):([0-5]\d)\s*$")

_MONTHS = ("january february march april may june july august september "
           "october november december").split()
_MONTH_AT = {name[:3]: i + 1 for i, name in enumerate(_MONTHS)}

_WEEKDAY = re.compile(
    r"\b(mon|tues?|wed(?:nes)?|thur?s?|fri|sat(?:ur)?|sun)(?:day)?\b[,\s]*", re.I)
# "(evening)", "(morning)" — a label for the time already given.
_DAYPART = re.compile(r"\s*\((?:early |late )?(?:morning|afternoon|evening|night|noon|midnight)\)", re.I)
_OFFSET = re.compile(r"\(?\b(?:UTC|GMT)\s*([+-]\d{1,2})(?::?(\d{2}))?\b\)?", re.I)

_DMY = re.compile(r"\b(\d{1,2})\s+([A-Za-z]{3,9})\.?\s+(\d{4})\b")
_MDY = re.compile(r"\b([A-Za-z]{3,9})\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b")
# No trailing \b: an ISO stamp runs "2026-08-25T20:06", and there is no word
# boundary between a digit and a T, so the whole value failed to parse.
_ISO_DATE = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})")
# Same reason, plus a guard against starting mid-clock: without the colon in
# the lookbehind, "20:06" could also match at "0:06".
_TIME = re.compile(r"(?<![\d:])(\d{1,2}):(\d{2})(?::\d{2})?\s*(am|pm)?", re.I)
_ISO_T = re.compile(r"(\d)T(\d)")
_TAKEN = re.compile(r"^\s*(?:image\s*\d+\s*:\s*)?(?:taken|captured|shot)\b\s*(?:on\s+)?", re.I)


def _clean(text: str) -> str:
    """Whitespace collapsed, working and hedging removed."""
    flat = " ".join(str(text or "").split())
    return _HEDGE.sub("", _WORKING.sub("", flat)).strip()


# A date in brackets is the date, not working: models wrote "19:07 (Friday,
# November 20, 2026)" and "17:35 (afternoon) (UTC-05:00) - 02 December 2026",
# and stripping the brackets as working left a clock with no day.
_DATE_IN_BRACKETS = re.compile(r"\(([^()]*\b(?:19|20)\d{2}\b[^()]*)\)")
_DASH = re.compile(r"\s+[-–—]\s+")


def _clean_timestamp(text: str) -> str:
    flat = " ".join(str(text or "").split())
    flat = _DAYPART.sub("", flat)
    flat = _DATE_IN_BRACKETS.sub(r" \1 ", flat)
    flat = _DASH.sub(" ", flat)
    return _clean(flat)


# What may be left over once the quantity has been read out of a value, and
# still leave it a quantity. Anything else means the value is prose that merely
# *contains* a number — "54 miles to Brighton" — and prose must be left exactly
# as it was found. Rewriting that one to "54 mi" is not tidying, it is deleting
# where the trip went, and it took the word Brighton out of search with it.
_RESIDUE = re.compile(
    r"^(?:"
    r"per\s+(?:mile|mi|hour|hr|km|gallon|gal|day|week|trip)|"
    r"/\s*(?:mile|mi|hour|hr|km)|"
    r"an?\s+(?:mile|hour)|each|total|and|or|at|on|of|"
    r"[\s,.;:/()]"
    r")*$", re.I)


def _left_over(text: str, spans: List[tuple]) -> str:
    """What remains of ``text`` once the parts that were understood are cut."""
    keep, at = [], 0
    for start, end in sorted(spans):
        keep.append(text[at:start])
        at = max(at, end)
    keep.append(text[at:])
    return " ".join("".join(keep).split())


def _only_a_quantity(text: str, spans: List[tuple]) -> bool:
    """Whether the value is the quantity, rather than a sentence containing one."""
    return bool(_RESIDUE.match(_left_over(text, spans)))


def _digits(body: str) -> str:
    """A matched number, separators gone and every digit kept.

    ".5" is written back as "0.5". The zero is not a change to the figure and
    it stops a value being read back as 5 by anything less careful than this.
    """
    body = " ".join(str(body or "").split()).replace(" ", "").replace(",", "")
    if body.startswith("."):
        return "0" + body
    if body.startswith("-."):
        return "-0" + body[1:]
    return body


def _money(text: str) -> Optional[Value]:
    match = _MONEY_RE.search(text)
    if not match or not _only_a_quantity(text, [match.span()]):
        return None
    sign = "-" if (match.group(1) or match.group(3)) else ""
    digits = _digits(sign + match.group(4))
    symbol = match.group(2)
    # The sign goes outside the symbol, which is how a person writes it.
    body = digits[1:] if digits.startswith("-") else digits
    return Value(MONEY, digits, float(digits), symbol,
                 f"{'-' if digits.startswith('-') else ''}{symbol}{body}")


def _distance(text: str) -> Optional[Value]:
    match = _DISTANCE_RE.search(text)
    if not match or not _only_a_quantity(text, [match.span()]):
        return None
    unit = "km" if match.group(2).lower().startswith(("km", "kilom")) else "mi"
    digits = _digits(match.group(1))
    return Value(DISTANCE, digits, float(digits), unit, f"{digits} {unit}")


def _speed(text: str) -> Optional[Value]:
    match = _SPEED_RE.search(text)
    if not match or not _only_a_quantity(text, [match.span()]):
        return None
    unit = "km/h" if match.group(2).lower().startswith(("k", "km")) else "mph"
    digits = _digits(match.group(1))
    return Value(SPEED, digits, float(digits), unit, f"{digits} {unit}")


def _duration(text: str) -> Optional[Value]:
    clock = _CLOCK_RE.match(text)
    if clock:
        total = int(clock.group(1)) * 60 + int(clock.group(2))
        return Value(DURATION, f"{total / 60:.4f}".rstrip("0").rstrip("."),
                     total / 60, "hours", _hm(total))
    hours = _HOURS_RE.search(text)
    mins = _MINS_RE.search(text)
    if not hours and not mins:
        return None
    if not _only_a_quantity(text, [m.span() for m in (hours, mins) if m]):
        return None
    total = 0.0
    if hours:
        total += float(hours.group(1)) * 60
    if mins:
        total += float(mins.group(1))
    if total <= 0:
        return None
    as_hours = total / 60
    return Value(DURATION, f"{as_hours:.4f}".rstrip("0").rstrip("."),
                 as_hours, "hours", _hm(round(total)))


def _hm(minutes: int) -> str:
    """A duration the way a person says one: 4h 25m, or 45m under the hour."""
    hours, mins = divmod(int(minutes), 60)
    if not hours:
        return f"{mins}m"
    return f"{hours}h {mins:02d}m" if mins else f"{hours}h"


def _timestamp(text: str) -> Optional[Value]:
    """A date and time as ISO-ish, keeping only what was actually stated.

    No guessing: a value with a date and no time comes back as a date, and one
    with neither comes back as nothing at all. Inventing 00:00 for a missing
    time would put a trip at midnight and look like a reading rather than a gap.
    """
    # The T of an ISO stamp is a separator, not a word. Left in, it is residue
    # with a letter in it, and the whole value reads as prose about a date.
    body = _ISO_T.sub(r"\1 \2", text)
    # The app's own photo-details wording, copied back by a model: "taken
    # Sunday 20 September 2026 at 21:21 (evening) (UTC-04:00)". Three of
    # twenty-seven real records were exactly that, and this app could not read
    # the sentence it writes itself.
    body = _TAKEN.sub("", body)
    body = _DAYPART.sub("", _WEEKDAY.sub("", body))
    offset = ""
    off = _OFFSET.search(body)
    if off:
        offset = f"UTC{int(off.group(1)):+03d}:{off.group(2) or '00'}"
        body = _OFFSET.sub("", body)

    day = month = year = None
    iso = _ISO_DATE.search(body)
    dmy = _DMY.search(body)
    mdy = _MDY.search(body)
    if iso:
        year, month, day = int(iso.group(1)), int(iso.group(2)), int(iso.group(3))
    elif dmy and _MONTH_AT.get(dmy.group(2)[:3].lower()):
        day, month, year = (int(dmy.group(1)),
                            _MONTH_AT[dmy.group(2)[:3].lower()], int(dmy.group(3)))
    elif mdy and _MONTH_AT.get(mdy.group(1)[:3].lower()):
        month, day, year = (_MONTH_AT[mdy.group(1)[:3].lower()],
                            int(mdy.group(2)), int(mdy.group(3)))
    if not year or not 1 <= (month or 0) <= 12 or not 1 <= (day or 0) <= 31:
        return None
    # The date and the time are cut out of what is left after the weekday and
    # the offset have gone; anything still standing means this is a sentence
    # about a date rather than a date.
    spans = [m.span() for m in (iso, dmy, mdy, _TIME.search(body)) if m]
    if not _only_a_quantity(body, spans):
        return None

    stamp = f"{year:04d}-{month:02d}-{day:02d}"
    clock = _TIME.search(body)
    if clock:
        hour, minute = int(clock.group(1)), int(clock.group(2))
        meridiem = (clock.group(3) or "").lower()
        if meridiem == "pm" and hour < 12:
            hour += 12
        elif meridiem == "am" and hour == 12:
            hour = 0
        if hour < 24 and minute < 60:
            stamp += f" {hour:02d}:{minute:02d}"
    if offset:
        stamp += f" {offset}"
    # Sorts as a string, which is the whole reason for this shape — and carries
    # its instant as a number too, so one timestamp can be taken from another.
    # Without that, an elapsed time computed from a start and an end had
    # nothing to subtract and the app was back to asking a model to do it.
    return Value(TIMESTAMP, stamp, _epoch(year, month, day, clock, off), offset, stamp)


def _epoch(year: int, month: int, day: int,
           clock: Optional[re.Match], off: Optional[re.Match]) -> float:
    """The instant, in seconds, or NaN when there is no time of day.

    NaN rather than midnight: a date on its own does not say when in the day
    something happened, and treating it as 00:00 would produce a confident,
    wrong duration rather than no duration at all.
    """
    if not clock:
        return float("nan")
    hour, minute = int(clock.group(1)), int(clock.group(2))
    meridiem = (clock.group(3) or "").lower()
    if meridiem == "pm" and hour < 12:
        hour += 12
    elif meridiem == "am" and hour == 12:
        hour = 0
    if hour > 23 or minute > 59:
        return float("nan")
    shift = timedelta(0)
    if off:
        shift = timedelta(hours=int(off.group(1)), minutes=int(off.group(2) or 0))
    try:
        naive = datetime(year, month, day, hour, minute, tzinfo=timezone.utc)
    except ValueError:                     # 31 February and friends
        return float("nan")
    # An offset says how far local time is *ahead* of UTC, so it comes off.
    return (naive - shift).timestamp()


def _bare(text: str) -> Optional[Value]:
    match = _BARE_RE.match(text)
    if not match:
        return None
    digits = _digits(match.group(1))
    return Value(NUMBER, digits, float(digits), "", digits)


# Order matters. Money is first because "$1.24 per mile" also contains a bare
# number; speed before distance because "21 mph" must not read as 21 miles;
# timestamp before bare because a lone year would otherwise be a number.
_READERS = (_money, _speed, _distance, _duration, _timestamp, _bare)


def parse(text: str) -> Optional[Value]:
    """Read one value, or None when it is prose rather than a quantity."""
    body = _clean(text)
    if not body:
        return None
    approximate = bool(_HEDGE.search(" ".join(str(text or "").split())))
    for reader in _READERS:
        found = reader(body)
        if found:
            return found._replace(approximate=approximate)
    return None


# A rate written into the value: "per mile", "/h", "an hour". Recognised so it
# can be dropped where the column already says it, and only there.
_RATE_SUFFIX = re.compile(
    r"\s*(?:per\s+|/\s*|an?\s+)(mile|mi|hour|hr|h|km|kilomet(?:er|re))s?\b\.?\s*$", re.I)
_RATE_IN_NAME = re.compile(
    r"(?:\bper\s+|/\s*)(mile|mi|hour|hr|h|km|kilomet(?:er|re))s?\b|\b(hourly)\b", re.I)
_RATE_CLASS = {"mile": "mile", "mi": "mile", "hour": "hour", "hr": "hour", "h": "hour",
               "hourly": "hour", "km": "km", "kilometer": "km", "kilometre": "km"}
# Currency in words. "USD" and "dollars" say what "$" says; written as "$" the
# value sorts, sums and exports with the rest of its column.
_CURRENCY_WORD = re.compile(
    r"^(-?\s*(?:" + _NUM + r"))\s*(?:US\s*)?(?:dollars?|usd|bucks)\b"
    r"|^(?:US\s*\$|USD)\s*(-?\s*(?:" + _NUM + r"))", re.I)


_SYMBOL_AFTER = re.compile(r"^(-?\s*(?:" + _NUM + r"))\s*([$£€])\s*$")


def rate_of(name: str) -> str:
    """The rate a column name declares — "mile", "hour", "km" — or ""."""
    match = _RATE_IN_NAME.search(str(name or ""))
    if not match:
        return ""
    return _RATE_CLASS.get((match.group(1) or match.group(2)).lower(), "")


def _without_rate(body: str, name: str) -> Optional[str]:
    """``body`` with a rate suffix the column already states taken off.

    None means the value states a rate the column does not — "$21.91 per mile"
    under "Earnings per hour" — which is a contradiction to show, not tidy.
    Without a column name nothing changes here, which is how every caller
    behaved before names were passed in.
    """
    wants = rate_of(name)
    match = _RATE_SUFFIX.search(body)
    if not wants or not match:
        return body
    said = _RATE_CLASS.get(match.group(1).lower(), "")
    return body[:match.start()].strip() if said == wants else None


def parse_as(text: str, kind: str, name: str = "") -> Optional[Value]:
    """Read one value as a known kind, which is what a column gives us.

    A bare "93" in a column of miles is 93 miles — a fact only the column
    knows, and the single most common shape in a real log, because a model
    that has just written "Distance traveled" does not repeat the unit.

    ``name`` is the column's name, where the caller has it. A column called
    "Earnings per hour" already says per hour, so "23.70 per hour", "$21.91/h"
    and "37.86 dollars/hour" in it are all $ amounts — in a real log those
    three shapes sat beside 22 plain numbers, and as text none of them would
    sum. The rate is only dropped when it is the one the column states.
    """
    body = _clean_timestamp(text) if kind == TIMESTAMP else _clean(text)
    if not body or kind in (TEXT, ""):
        return None
    if kind == MONEY:
        body = _without_rate(body, name)
        if body is None:
            return None
        word = _CURRENCY_WORD.match(body)
        if word:
            amount = _digits(word.group(1) or word.group(2))
            body = f"-${amount[1:]}" if amount.startswith("-") else f"${amount}"
        else:
            # The symbol after the number, as a model sometimes writes it:
            # "168.23 $", or "1.60 $" once a "/mi" the column states is gone.
            after = _SYMBOL_AFTER.match(body)
            if after:
                amount = _digits(after.group(1))
                body = (f"-{after.group(2)}{amount[1:]}" if amount.startswith("-")
                        else f"{after.group(2)}{amount}")
    direct = {MONEY: _money, DISTANCE: _distance, SPEED: _speed,
              DURATION: _duration, TIMESTAMP: _timestamp}.get(kind)
    found = direct(body) if direct else None
    if not found:
        bare = _bare(body)
        if not bare:
            # Not this column's kind, and not a bare number either. Left alone
            # rather than re-read as whatever else it might be: a "20:06" in a
            # column of start times came back as a duration of twenty hours,
            # because a clock and a stopwatch are written identically and only
            # the column knows which one this is.
            return None
        if kind == MONEY:
            found = Value(MONEY, bare.digits, bare.number, "$", f"${bare.digits}")
        elif kind in (DISTANCE, SPEED):
            unit = UNITS[kind]
            found = Value(kind, bare.digits, bare.number, unit,
                          f"{bare.digits} {unit}")
        elif kind == DURATION:
            found = Value(DURATION, bare.digits, bare.number, "hours",
                          _hm(round(bare.number * 60)))
        else:
            found = bare
    approximate = bool(_HEDGE.search(" ".join(str(text or "").split())))
    return found._replace(approximate=approximate)


def column_kind(values: List[str], name: str = "") -> str:
    """One kind for a whole column, decided by what most of it looks like.

    Per value this cannot be done: "102,072" is a number and "102,072 mi" is a
    distance, and they are the same odometer written twice. A column is the
    unit of meaning here, so the column votes — and a bare number never
    outvotes a value that named its own unit, since naming it is evidence and
    omitting it is not.
    """
    votes: Dict[str, int] = {}
    filled = 0
    for raw in values:
        if not str(raw or "").strip():
            continue
        filled += 1
        found = parse(raw)
        if not found and _names_money(raw):
            # "37.86 dollars/hour" says it is money; asking whether it is
            # money, under this column's name, is how to hear it.
            found = parse_as(raw, MONEY, name)
        if found:
            votes[found.kind] = votes.get(found.kind, 0) + 1
    if not votes:
        return TEXT
    # A column of notes with one stray quantity in it is a column of notes.
    # Measured against how much of it did not parse *at all*, not against the
    # other quantities: a bare number sitting beside "3 mi" is the same column
    # written twice, while "quiet night" beside it is not.
    if filled - sum(votes.values()) > sum(votes.values()):
        return TEXT
    named = {k: n for k, n in votes.items() if k != NUMBER}
    if named:
        # Naming a unit is evidence; omitting one is not, so a single "3 mi"
        # decides a column of bare numbers rather than being outvoted by them.
        return max(named, key=lambda k: (named[k], -KINDS.index(k)))
    return NUMBER if votes.get(NUMBER) else TEXT


def _names_money(raw: str) -> bool:
    """Whether a value carries its own currency marker."""
    return bool(re.search(r"[$£€]|\b(?:dollars?|usd|bucks)\b", str(raw or ""), re.I))


def canonical(text: str, kind: str = "", name: str = "") -> str:
    """The standard rendering of one value; unchanged when it cannot be read."""
    flat = " ".join(str(text or "").split())
    if not flat:
        return ""
    found = parse_as(flat, kind, name) if kind else parse(flat)
    return found.text if found else flat


def canonical_column(values: List[str], kind: str = "") -> List[str]:
    """Every value in a column, rendered the same way as its neighbours."""
    kind = kind or column_kind(values)
    return [canonical(v, kind) for v in values]


def number_of(text: str, kind: str = "", name: str = "") -> str:
    """The bare number, for a spreadsheet cell. "" when there isn't one.

    A cell reading "$115.94" is text to a spreadsheet and will not sum; one
    reading 115.94 under a column headed "Total earnings (USD)" is a number
    and says exactly as much.
    """
    found = parse_as(text, kind, name) if kind else parse(text)
    if not found or found.kind == TIMESTAMP:
        return canonical(text, kind, name) if found else " ".join(str(text or "").split())
    return found.digits


def render(kind: str, number: float, symbol: str = "$", unit: str = "") -> str:
    """A number this app worked out itself, written the way the kind is written.

    Separate from ``canonical``, which re-renders something a model wrote and
    must not touch its precision. Here the precision is ours to choose, so it
    is chosen once and consistently: money to the cent, speed to a tenth, and
    a duration in hours and minutes rather than as a decimal nobody reads.

    ``unit`` is the unit the inputs were in. Without it this wrote every
    distance as miles, so a routine logging kilometres had "13 km" minus
    "5 km" written down as "8 mi" — the arithmetic right and the label a
    plain untruth, which is the one thing a log must never contain.
    """
    if number != number:                      # NaN — nothing to say
        return ""
    if kind == MONEY:
        sign = "-" if number < 0 else ""
        return f"{sign}{symbol}{abs(number):.2f}"
    if kind == SPEED:
        return f"{_trim(round(number, 1))} {unit or UNITS[SPEED]}"
    if kind == DURATION:
        return _hm(round(number * 60))
    if kind == DISTANCE:
        return f"{_trim(round(number, 2))} {unit or UNITS[DISTANCE]}"
    return _trim(round(number, 4))


def _trim(number: float) -> str:
    """A number without the trailing zeros that make it look computed."""
    text = f"{number:.4f}".rstrip("0").rstrip(".")
    return text or "0"


def unit_label(kind: str, values: List[str]) -> str:
    """What to put in a column header, or "" when the kind carries no unit."""
    if kind == MONEY:
        symbols = {parse(v).unit for v in values if parse(v)} - {""}
        return "USD" if symbols <= {"$"} else "/".join(sorted(symbols))
    if kind in (DISTANCE, SPEED):
        units = {parse_as(v, kind).unit for v in values if parse_as(v, kind)} - {""}
        return "/".join(sorted(units)) or UNITS[kind]
    return UNITS.get(kind, "")
