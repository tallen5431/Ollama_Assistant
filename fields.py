#!/usr/bin/env python3
"""What a routine records: the fields, their kinds, and which are worked out.

A routine used to declare a bare list of names, and a model was asked to
restate its own answer as all of them — including the ones that are arithmetic
over the others. That is the wrong job to give a language model, and a real log
shows why: one trip recorded twice, five minutes apart, came back as $26.23 an
hour and as $23.19 an hour. The second row had no start or end time in it at
all, so its rate had been worked out from nothing. The model was not asked to
divide; it was asked what the answer said, and it obliged.

So a field can now say what it is, and a field that is arithmetic can say so:

    Start odometer: distance
    End odometer: distance
    Distance traveled = End odometer - Start odometer
    Start time: timestamp
    End time: timestamp
    Elapsed time = End time - Start time
    Total earnings: money
    Earnings per mile = Total earnings / Distance traveled
    Earnings per hour = Total earnings / Elapsed time

Only the four plain fields are asked for. The rest are computed here, from
those, in Python — so a rate with nothing to divide by comes out **empty**
rather than invented, which is the whole point.

A bare name still means what it always did: read it from the answer, and let
the kind be inferred from the column. Every routine written before this reads
exactly as it did, because a list of names is a list of untyped fields.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import values

# Only these two shapes, and only two operands. A field is a reading or one
# arithmetic step over two readings; anything more belongs in a spreadsheet,
# and a small grammar is one whose failures are all visible.
_DECLARE = re.compile(r"^(?P<name>[^:=]+?)\s*:\s*(?P<kind>[A-Za-z]+)$")
_COMPUTE = re.compile(r"^(?P<name>[^=]+?)\s*=\s*(?P<left>.+?)\s*"
                      r"(?P<op>[-+*/])\s*(?P<right>.+)$")

# A value taken from the photo's own file rather than from anything a model
# said about it. The app already has these exactly — the browser reads the EXIF
# before the image is re-encoded — and it was rendering them to prose, asking a
# model to read that prose, and parsing the model's prose back. Four hops for a
# figure that started out exact, and the middle two can invent.
#
# Worse than lossy: the block labels its lines "Image 1" and "Image 2" while
# the photos themselves carry no labels at all, so the model has to align two
# lists across two messages by position. That join is what fails, and it fails
# on large models too, because it is a binding problem rather than a hard one.
_SOURCE = re.compile(
    r"^(?P<name>[^=]+?)\s*=\s*(?:"
    r"photo\s+(?P<index>\d{1,2})\s+taken"
    r"|(?P<order>earliest|first|latest|last)\s+photo\s+taken"
    r")$", re.I)

OPS = "-+*/"

# What comes out of combining two kinds. Absent means the sum has no meaning
# and is refused — money plus a distance used to fall through to "a number",
# so "$5" added to "3 mi" was written into the log as "8".
_RESULT = {
    (values.DISTANCE, "-", values.DISTANCE): values.DISTANCE,
    (values.DISTANCE, "+", values.DISTANCE): values.DISTANCE,
    (values.TIMESTAMP, "-", values.TIMESTAMP): values.DURATION,
    (values.DURATION, "-", values.DURATION): values.DURATION,
    (values.DURATION, "+", values.DURATION): values.DURATION,
    (values.MONEY, "-", values.MONEY): values.MONEY,
    (values.MONEY, "+", values.MONEY): values.MONEY,
    (values.MONEY, "/", values.DISTANCE): values.MONEY,
    (values.MONEY, "/", values.DURATION): values.MONEY,
    (values.MONEY, "/", values.NUMBER): values.MONEY,
    (values.MONEY, "*", values.NUMBER): values.MONEY,
    (values.DISTANCE, "/", values.DURATION): values.SPEED,
    (values.NUMBER, "-", values.NUMBER): values.NUMBER,
    (values.NUMBER, "+", values.NUMBER): values.NUMBER,
    # Scaling by a plain count keeps the kind: half the fare, twice the run.
    (values.DISTANCE, "/", values.NUMBER): values.DISTANCE,
    (values.DISTANCE, "*", values.NUMBER): values.DISTANCE,
    (values.DURATION, "/", values.NUMBER): values.DURATION,
    (values.DURATION, "*", values.NUMBER): values.DURATION,
    (values.SPEED, "/", values.NUMBER): values.SPEED,
    (values.SPEED, "*", values.NUMBER): values.SPEED,
    # Like over like is a ratio — how much of the month's mileage this trip was.
    (values.DISTANCE, "/", values.DISTANCE): values.NUMBER,
    (values.DURATION, "/", values.DURATION): values.NUMBER,
    (values.MONEY, "/", values.MONEY): values.NUMBER,
    (values.NUMBER, "*", values.NUMBER): values.NUMBER,
    (values.NUMBER, "/", values.NUMBER): values.NUMBER,
    # A speed held for a time is a distance.
    (values.SPEED, "*", values.DURATION): values.DISTANCE,
    (values.DURATION, "*", values.SPEED): values.DISTANCE,
}

# Kinds whose unit is a real unit of measurement, so two of them can only be
# added or taken from one another when they are the same unit. Money's "unit"
# is its currency symbol, and a duration is always held in hours. A timestamp's
# is its zone, which subtracts correctly *because* the two may differ.
_MUST_MATCH = (values.DISTANCE, values.SPEED, values.MONEY)

# Kinds that cannot be less than nothing. Money can: a refund, a loss, a
# balance owed are all real. A plain number can. You cannot drive minus ninety
# miles, take minus four hours, or average minus twenty miles an hour — those
# mean the two inputs were given the wrong way round.
_NEVER_NEGATIVE = (values.DISTANCE, values.DURATION, values.SPEED)

# A timestamp subtracts as seconds, so the difference has to be put back into
# the units a duration is counted in.
_SECONDS_TO_HOURS = {(values.TIMESTAMP, "-", values.TIMESTAMP): 1 / 3600.0}


class Field(NamedTuple):
    """One column of a routine's log."""
    name: str
    kind: str = ""            # "" means "work it out from the column"
    left: str = ""            # the other two are empty unless this is computed
    op: str = ""
    right: str = ""
    source: str = ""          # "photo 2 taken", "earliest photo taken"

    @property
    def computed(self) -> bool:
        return bool(self.op)

    @property
    def derived(self) -> bool:
        """Whether this comes from somewhere other than the model's answer."""
        return bool(self.op or self.source)

    def declaration(self) -> str:
        """The text this was written as, which is also how it is stored."""
        if self.source:
            return f"{self.name} = {self.source}"
        if self.computed:
            return f"{self.name} = {self.left} {self.op} {self.right}"
        return f"{self.name}: {self.kind}" if self.kind else self.name


def parse(raw: Any) -> List[Field]:
    """Read a declaration, however it arrives.

    A list of plain names — every routine written before this — comes back as
    untyped read fields, which is exactly what it used to mean.
    """
    out: List[Field] = []
    seen = set()
    for line in _lines(raw):
        field = _one(line)
        if not field or field.name.lower() in seen:
            continue
        seen.add(field.name.lower())
        out.append(field)
    return out


def _lines(raw: Any) -> List[str]:
    """Declarations, split on newlines or commas.

    Both, because the editor is one box and people use whichever separator is
    to hand — and a formula with spaces in its field names reads far better on
    a line of its own.
    """
    if isinstance(raw, str):
        parts: List[str] = [raw]
    elif isinstance(raw, (list, tuple)):
        parts = [str(item) for item in raw if item is not None]
    else:
        return []
    out: List[str] = []
    for part in parts:
        for line in re.split(r"[\n,]", str(part)):
            line = " ".join(line.split())
            if line:
                out.append(line)
    return out


def _one(line: str) -> Optional[Field]:
    """One declaration, or None when there is nothing usable in it."""
    taken = _SOURCE.match(line)
    if taken:
        name = taken.group("name").strip()
        if not name:
            return None
        where = (f"photo {int(taken.group('index'))} taken" if taken.group("index")
                 else f"{taken.group('order').lower()} photo taken")
        # Always a timestamp: it is a camera's record of when the shutter went.
        return Field(name, values.TIMESTAMP, source=where)
    computed = _COMPUTE.match(line)
    if computed:
        name = computed.group("name").strip()
        left = computed.group("left").strip()
        right = computed.group("right").strip()
        if name and left and right:
            return Field(name, "", left, computed.group("op"), right)
        return Field(name) if name else None
    declared = _DECLARE.match(line)
    if declared:
        kind = declared.group("kind").strip().lower()
        name = declared.group("name").strip()
        # An unknown kind is a typo, and guessing which one was meant is worse
        # than ignoring it: the column still works, it just infers as before.
        return Field(name, kind if kind in values.KINDS else "") if name else None
    return Field(line) if line else None


def problems(fields: List[Field], raw: Any = None) -> List[str]:
    """What is wrong with a declaration, in words, or [] when nothing is.

    Checked when a routine is *saved*, because the alternative is finding out
    much later and indirectly. A formula naming a field that does not exist —
    one typo, "Elapsed tme" — is not an error anywhere: it computes to nothing,
    every run, forever, and an empty column looks exactly like a run where
    there was no data. This is the difference between a mistake you fix in
    seconds and one you notice in a month of records.
    """
    known = {f.name.lower() for f in fields}
    out: List[str] = []
    # Said once per field. A self-referential formula is also, technically, a
    # cycle, and reporting it twice in different words reads as two faults.
    complained: set = set()

    for field in fields:
        if not field.computed:
            continue
        for side, operand in (("left", field.left), ("right", field.right)):
            if any(op in operand for op in OPS):
                # "Net = Gross - Fees - Tax". The grammar is two operands and
                # one operator, so the tail became part of a field name that
                # can never exist — a column permanently empty for a reason
                # nothing announced.
                out.append(
                    f"{field.name}: \"{operand}\" is more than one sum. This "
                    "understands one operator over two fields; give the middle "
                    "step a field of its own and build on it.")
            elif operand.lower() not in known:
                out.append(f"{field.name}: there is no field called \"{operand}\".")
            elif operand.lower() == field.name.lower():
                out.append(f"{field.name}: works itself out from itself.")
            else:
                continue
            complained.add(field.name.lower())

    # A line that was written as a formula and did not parse as one. It still
    # becomes a plain field, so the column works — but it does not do what was
    # typed, and silently keeping the name while dropping the rest is how you
    # end up with a field called "x" and no idea why.
    for line in _lines(raw if raw is not None else []):
        if "=" not in line or _SOURCE.match(line):
            continue
        match = _COMPUTE.match(line)
        if not match or not (match.group("left").strip()
                             and match.group("right").strip()):
            out.append(f"\"{line}\" is not a sum this understands, so it was "
                       "kept as an ordinary field name.")

    # Cycles, and anything else that cannot be reached. Resolution is by
    # dependency now, so the only computed fields left unresolvable are ones
    # that need each other.
    resolved = {f.name.lower() for f in fields if not f.computed}
    pending = [f for f in fields if f.computed]
    while pending:
        ready = [f for f in pending
                 if f.left.lower() in resolved and f.right.lower() in resolved]
        if not ready:
            break
        resolved |= {f.name.lower() for f in ready}
        pending = [f for f in pending if f not in ready]
    for field in pending:
        if field.name.lower() in complained:
            continue
        if all(o.lower() in known for o in (field.left, field.right)):
            out.append(f"{field.name}: this and \"{field.left}\" or "
                       f"\"{field.right}\" each wait on the other.")
    return out


def names(fields: List[Field]) -> List[str]:
    """Every column, in order, computed ones included."""
    return [f.name for f in fields]


def to_ask(fields: List[Field]) -> List[Field]:
    """The fields a model has to supply, which is the ones nothing can derive."""
    return [f for f in fields if not f.derived]


def declarations(fields: List[Field]) -> List[str]:
    """Back to the list of strings a routine stores."""
    return [f.declaration() for f in fields]


def kinds(fields: List[Field], rows: Optional[List[Dict[str, str]]] = None) -> Dict[str, str]:
    """The kind of each column: declared where it was, inferred where it wasn't.

    A declaration always wins. Inference is a good guess across a column and a
    good guess is still a guess, so when someone has said what a column holds,
    that is the answer.
    """
    out: Dict[str, str] = {}
    for field in fields:
        if field.kind:
            out[field.name] = field.kind
    if rows is not None:
        for field in fields:
            if field.name not in out:
                seen = [str(r.get(field.name, "")) for r in rows]
                out[field.name] = values.column_kind(seen, field.name)
    return out


# EXIF writes "2026:08:07 13:37:12"; the colons in the date are the giveaway.
_EXIF_TAKEN = re.compile(r"^\s*(\d{4})[:-](\d{2})[:-](\d{2})[ T](\d{2}):(\d{2})")
_EXIF_OFFSET = re.compile(r"^[+-]\d{2}:?\d{2}$")


def photo_time(meta: Any) -> str:
    """One photo's capture time, as a standard timestamp. "" if it has none."""
    if not isinstance(meta, dict):
        return ""
    match = _EXIF_TAKEN.match(" ".join(str(meta.get("taken") or "").split()))
    if not match:
        return ""
    stamp = (f"{match.group(1)}-{match.group(2)}-{match.group(3)} "
             f"{match.group(4)}:{match.group(5)}")
    offset = " ".join(str(meta.get("offset") or "").split())
    # Where the camera recorded one. Without it the time is still the time, it
    # just cannot be compared against a photo taken in another zone.
    if _EXIF_OFFSET.match(offset):
        stamp += f" UTC{offset}"
    return values.canonical(stamp, values.TIMESTAMP)


def from_photos(fields: List[Field],
                photos: Optional[List[Any]]) -> Dict[str, str]:
    """Fill the fields that come from a photo's own file rather than a model.

    This is the whole answer to "why does it get the times wrong": it does not
    have to read them. The browser read the EXIF before the image was
    re-encoded, so the exact capture time is already here — rendering it to
    prose and asking a model to read it back was three chances to lose it and
    one to invent it.

    ``earliest`` and ``latest`` sort by the recorded instant, which is what a
    trip actually needs: the photos are attached in whatever order they were
    picked, and the later one is the end of the trip whichever that was.
    """
    wanted = [f for f in fields if f.source]
    if not wanted or not photos:
        return {}
    times = [photo_time(meta) for meta in photos]
    # Sorted by the instant, not by the text: a stamp with an offset and one
    # without do not compare as strings in any useful way.
    ordered = sorted(
        (t for t in times if t),
        key=lambda t: (values.parse_as(t, values.TIMESTAMP) or
                       values.Value("", "", float("inf"))).number)
    out: Dict[str, str] = {}
    for field in wanted:
        match = re.match(r"^photo (\d+) taken$", field.source)
        if match:
            index = int(match.group(1)) - 1
            out[field.name] = times[index] if 0 <= index < len(times) else ""
        elif field.source.startswith(("earliest", "first")):
            out[field.name] = ordered[0] if ordered else ""
        else:
            out[field.name] = ordered[-1] if ordered else ""
    return out


def result_kind(left: str, op: str, right: str) -> str:
    """What kind the arithmetic produces, or "" when it produces nothing.

    "" is a refusal, not a shrug. This used to fall back to a bare number for
    anything it had not been taught, which meant a sum with no meaning still
    got an answer: adding "$5" to "3 mi" wrote "8" into the log, and a figure
    in a record is read as a fact about the world.
    """
    return _RESULT.get((left, op, right), "")


def compute(fields: List[Field], row: Dict[str, str],
            known: Optional[Dict[str, str]] = None) -> Tuple[Dict[str, str], List[str]]:
    """Fill in the computed fields of one row.

    Returns the values and a note for each one that could not be worked out.
    A field whose inputs are missing is left **empty** — never guessed, which
    is the failure this whole idea exists to prevent — and the note says which
    input was missing, so a gap in the log reads as a gap rather than a bug.

    Computed fields can build on one another and are resolved by what each
    needs, not by the order they were written in — an hourly rate may divide by
    an elapsed time declared below it.
    """
    known = dict(known or {})
    known.update(kinds(fields))
    filled: Dict[str, str] = {}
    notes: List[str] = []
    # Readings first, so a computed field can be built from another one.
    numbers: Dict[str, values.Value] = {}
    for field in fields:
        if field.computed:
            continue
        found = values.parse_as(row.get(field.name, ""), known.get(field.name, ""),
                                field.name)
        if found:
            numbers[field.name] = found

    # Resolved by what each one needs rather than by the order they were
    # written in. Declaration order used to decide it, so an hourly rate
    # written above the elapsed time it divides by came out empty while the
    # elapsed time right below it computed perfectly — a silent, order-dependent
    # blank, which is the least debuggable kind.
    pending = [f for f in fields if f.computed]
    while pending:
        stuck = []
        for field in pending:
            left, right = numbers.get(field.left), numbers.get(field.right)
            if not left or not right:
                stuck.append(field)
                continue
            _one_sum(field, left, right, numbers, filled, notes)
        if len(stuck) == len(pending):
            break                      # nothing moved; the rest cannot be done
        pending = stuck

    for field in pending:
        missing = [n for n in (field.left, field.right) if n not in numbers]
        filled[field.name] = ""
        notes.append(f"{field.name}: nothing recorded for "
                     + " or ".join(missing or [field.left, field.right]))
    return filled, notes


def recompute(fields: List[Field], row: Dict[str, str],
              known: Optional[Dict[str, str]] = None) -> Tuple[Dict[str, str], List[str]]:
    """The computed fields of a row already kept, worked out again from its readings.

    Returns only the fields whose stored value is **wrong**: a different
    number once both are written to the precision this app writes them in.
    A correct value is left exactly as it was written, so rechecking a tidy
    log changes nothing, and rechecking twice changes nothing the second time.

    Unlike compute(), a field that cannot be worked out is never emptied. A
    record kept is a record kept: where the inputs are missing — a start time
    written as "18:47" with no date, so nothing can be subtracted from it — the
    stored value stands, and it is used as the input for anything built on it.
    In a real log that is exactly what let a trip's speed be checked against
    an elapsed time its own clock times could not reproduce.
    """
    known = dict(known or {})
    known.update(kinds(fields))
    numbers: Dict[str, values.Value] = {}
    for field in fields:
        if field.computed:
            continue
        found = values.parse_as(row.get(field.name, ""), known.get(field.name, ""),
                                field.name)
        if found:
            numbers[field.name] = found

    changed: Dict[str, str] = {}
    notes: List[str] = []
    pending = [f for f in fields if f.computed]
    while pending:
        progress = False
        stuck = []
        for field in pending:
            left, right = numbers.get(field.left), numbers.get(field.right)
            if not left or not right:
                stuck.append(field)
                continue
            filled: Dict[str, str] = {}
            _one_sum(field, left, right, numbers, filled, notes)
            progress = True
            fresh = filled.get(field.name, "")
            if not fresh:
                # Refused — negative, unlike units, nothing to divide by. The
                # stored value stays, and is what anything built on it uses.
                _stored_as_input(field, row, known, numbers)
                continue
            stored = row.get(field.name, "")
            if not _same_figure(stored, numbers[field.name], known.get(field.name, ""),
                                field.name):
                changed[field.name] = _as_column(fresh, numbers[field.name],
                                                 known.get(field.name, ""))
        if not progress:
            # Nothing could be worked out this round. Fall back on what was
            # recorded — but only for the fields whose own inputs will never
            # arrive, not for the ones merely waiting on another stuck field.
            # Falling back on all of them at once kept a trip's recorded
            # 18.17 mph because its elapsed time could not be recomputed, when
            # that elapsed time, taken as recorded, gives 18.93.
            waiting = {f.name for f in stuck}
            first = [f for f in stuck
                     if f.left not in waiting and f.right not in waiting] or stuck
            for field in first:
                if _stored_as_input(field, row, known, numbers):
                    progress = True
            if not progress:
                break
            stuck = [f for f in stuck if f.name not in numbers]
        pending = stuck
    return changed, notes


def _stored_as_input(field: Field, row: Dict[str, str], known: Dict[str, str],
                     numbers: Dict[str, values.Value]) -> bool:
    """Use the recorded value of a field that could not be worked out."""
    stored = values.parse_as(row.get(field.name, ""), known.get(field.name, ""),
                             field.name) if known.get(field.name) else \
        values.parse(row.get(field.name, ""))
    if not stored:
        return False
    numbers[field.name] = stored
    return True


def _same_figure(stored: str, fresh: values.Value, kind: str, name: str) -> bool:
    """Whether a recorded value says the same number, at the precision shown.

    "$29.79" against a worked-out 29.8014 is a different figure; "1.2465"
    against 1.2467 is the same one written more precisely, and is left alone —
    rechecking is for values that are wrong, not for ones written differently.
    """
    was = values.parse_as(stored, kind or fresh.kind, name) if stored else None
    if not was:
        return False
    shown = values.render(fresh.kind, fresh.number, fresh.unit or "$", fresh.unit)
    again = values.render(fresh.kind, was.number, fresh.unit or "$", fresh.unit)
    return bool(shown) and shown == again


def _as_column(text: str, fresh: values.Value, kind: str) -> str:
    """A worked-out value, in the kind its column holds where that says more.

    Two bare numbers make a bare number, but in a column that holds miles the
    same figure is a distance; writing it bare would drop the unit every one
    of its neighbours carries.
    """
    if fresh.kind == values.NUMBER and kind in (values.DISTANCE, values.SPEED,
                                                values.MONEY, values.DURATION):
        return values.render(kind, fresh.number)
    return text


def _one_sum(field: Field, left: values.Value, right: values.Value,
             numbers: Dict[str, values.Value], filled: Dict[str, str],
             notes: List[str]) -> None:
    """Work out one computed field, or record why it could not be."""
    kind = result_kind(left.kind, field.op, right.kind)
    if not kind:
        filled[field.name] = ""
        notes.append(f"{field.name}: there is no such sum as {_a(left.kind)} "
                     f"{field.op} {_a(right.kind)}")
        return
    # Same kind, different unit. The numbers are not on the same scale, so
    # combining them is not arithmetic — "13 km" minus "5 mi" came out as
    # "8 mi", and "£10.00" plus "$2.00" as "£12.00". Refused rather than
    # converted: this app has no exchange rate and should not invent one, and
    # a mile is not a kilometre however confidently a total is written down.
    if field.op in "+-" and left.kind == right.kind and left.kind in _MUST_MATCH \
            and left.unit and right.unit and left.unit != right.unit:
        filled[field.name] = ""
        notes.append(f"{field.name}: \"{field.left}\" is in {left.unit} and "
                     f"\"{field.right}\" is in {right.unit} — the same unit "
                     "for both, or say which the column holds")
        return
    try:
        number = _apply(left.number, field.op, right.number)
    except ZeroDivisionError:
        filled[field.name] = ""
        notes.append(f"{field.name}: {field.right} is zero")
        return
    number *= _SECONDS_TO_HOURS.get((left.kind, field.op, right.kind), 1.0)
    if number != number:
        # One of the inputs had no number in it — a date with no time of day,
        # most often. Not a failure worth shouting about, but not a figure
        # either.
        filled[field.name] = ""
        notes.append(f"{field.name}: {field.left} or {field.right} has no "
                     "value to work with")
        return
    unit = _result_unit(kind, left, right)
    # A distance, a duration or a speed cannot be less than nothing. When one
    # comes out negative the arithmetic is fine and the *inputs were labelled
    # the wrong way round* — the end odometer given as the start, the two
    # photos assigned to the wrong readings. Reported rather than recorded,
    # and rather than quietly flipped: a trip of "-96 mi" is a false statement
    # about the world, and turning it into "96 mi" would paper over a swap
    # that also put the start and end times on the wrong readings.
    if number < 0 and kind in _NEVER_NEGATIVE:
        filled[field.name] = ""
        notes.append(f"{field.name}: \"{field.right}\" is larger than "
                     f"\"{field.left}\", so this came out negative — the two "
                     "look the wrong way round")
        return
    # A duration between two clock times that carry no zone is right only if
    # the clock did not move between them. EXIF very often records no offset,
    # so this is the ordinary case rather than the exotic one — and the warning
    # used to live in the routine's prompt, which is no longer where the
    # arithmetic happens.
    #
    # Said here, once the figure is known to be one worth recording. Said
    # earlier, a value being refused for a different reason still collected a
    # caveat about how to read it — two notes for one field, one of them about
    # a number that was never kept.
    if (left.kind, field.op, right.kind) == (values.TIMESTAMP, "-", values.TIMESTAMP) \
            and not (left.unit and right.unit):
        notes.append(f"{field.name}: worked out from clock times with no time "
                     "zone recorded — out by whole hours if the clock moved "
                     "between them")
    text = values.render(kind, number, unit if kind == values.MONEY else "$", unit)
    filled[field.name] = text
    # Carrying the unit, so a second field built on this one is in the same
    # units as the first. Left blank, a kilometre total became the input to the
    # next sum as though it were miles.
    numbers[field.name] = values.Value(kind, text, number, unit, text)


def _a(kind: str) -> str:
    """A kind, as it reads in a sentence."""
    return ("an " if kind[:1] in "aeiou" else "a ") + (kind or "value")


def _result_unit(kind: str, left: values.Value, right: values.Value) -> str:
    """The unit the answer is in, taken from whichever input decides it.

    Not the default for the kind: a routine logging kilometres asked for a
    distance and was handed miles.
    """
    if kind in (values.DISTANCE, values.MONEY):
        for side in (left, right):
            if side.kind == kind and side.unit:
                return side.unit
    if kind == values.SPEED:
        # Distance over time: "km" and "h" make "km/h". A speed straight from
        # an input keeps whatever it already said.
        for side in (left, right):
            if side.kind == values.SPEED and side.unit:
                return side.unit
        if left.kind == values.DISTANCE and left.unit:
            return "mph" if left.unit == "mi" else f"{left.unit}/h"
    return ""


def _apply(left: float, op: str, right: float) -> float:
    if op == "-":
        return left - right
    if op == "+":
        return left + right
    if op == "*":
        return left * right
    if right == 0:
        raise ZeroDivisionError
    return left / right


def mismatches(fields: List[Field], row: Dict[str, str]) -> Dict[str, str]:
    """Values that are not the kind their column was declared to hold.

    Reported, never corrected. A model that answered "unknown" where a price
    was wanted has told you something; overwriting it with a blank, or coercing
    it into a number, throws that away and leaves a log that looks complete.
    """
    out: Dict[str, str] = {}
    for field in fields:
        if not field.kind or field.computed:
            continue
        text = str(row.get(field.name, "")).strip()
        if not text:
            continue
        if not values.parse_as(text, field.kind, field.name):
            out[field.name] = (f"declared {field.kind}, but "
                               f"{text!r} does not read as one")
    return out


# --------------------------------------------------------------------------
# Suggesting the declaration a routine's own prompt already describes
# --------------------------------------------------------------------------

# A sum the way people write one in a prompt: as a list item, with the
# typographic operators, or in words. "÷" is not part of the grammar, so a
# routine whose prompt says "Average speed = distance ÷ exact elapsed hours"
# had its model do that division, every run, in prose.
_BULLET = re.compile(r"^\s*(?:[-*•·]|\d{1,2}[.)])\s*")
_IN_WORDS = ((re.compile(r"\s+divided\s+by\s+", re.I), " / "),
             (re.compile(r"\s+(?:multiplied\s+by|times)\s+", re.I), " * "),
             (re.compile(r"\s+minus\s+", re.I), " - "),
             (re.compile(r"\s+plus\s+", re.I), " + "))
_TYPOGRAPHIC = str.maketrans({"÷": "/", "×": "*", "−": "-", "–": "-"})
# The operator needs space round it here, unlike in a declaration: a prompt is
# prose, and "check-in time" is a field name, not a subtraction.
_PROSE_SUM = re.compile(r"^(?P<name>[^=]+?)\s*=\s*(?P<left>.+?)\s+(?P<op>[-+*/])\s+"
                        r"(?P<right>.+?)\s*[.;]?$")

# Words that name the same thing in a field name and in a description of it.
# "higher odometer" is the end one, "exact end camera timestamp" is the end
# time, and "exact elapsed hours" is the elapsed time.
_SAME_AS = {"higher": "end", "later": "end", "final": "end", "last": "end",
            "finish": "end", "finishing": "end", "ending": "end", "closing": "end",
            "lower": "start", "earlier": "start", "initial": "start",
            "first": "start", "begin": "start", "beginning": "start",
            "starting": "start", "opening": "start",
            "timestamp": "time", "clock": "time", "hour": "time",
            "minute": "time", "duration": "time"}
_FILLER = {"the", "a", "an", "of", "exact", "exactly", "typed", "recorded",
           "reading", "value", "camera", "photo", "image", "main", "in", "from"}


def _words(text: str) -> set:
    out = set()
    for word in re.findall(r"[a-z]+", text.lower()):
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        word = _SAME_AS.get(word, word)
        if word not in _FILLER:
            out.add(word)
    return out


def _operand(phrase: str, fields: List[Field], target: str) -> str:
    """The one declared field a description names, or "" if not exactly one."""
    exact = [f.name for f in fields if f.name.lower() == phrase.strip().lower()]
    if exact:
        return exact[0] if exact[0].lower() != target.lower() else ""
    said = _words(phrase)
    scored = []
    for field in fields:
        if field.name.lower() == target.lower():
            continue
        named = _words(field.name)
        shared = len(said & named)
        if shared:
            scored.append(((shared, -len(named - said)), field.name))
    if not scored:
        return ""
    scored.sort(reverse=True)
    if len(scored) > 1 and scored[0][0] == scored[1][0]:
        return ""                       # two equally good guesses is no answer
    return scored[0][1]


def _prose_sums(text: str) -> List[Tuple[str, str, str, str]]:
    """``(name, left, op, right)`` for every line of prose shaped like a sum."""
    out = []
    for line in str(text or "").splitlines():
        line = _BULLET.sub("", line.translate(_TYPOGRAPHIC)).strip()
        for pattern, op in _IN_WORDS:
            line = pattern.sub(op, line)
        match = _PROSE_SUM.match(line)
        if match:
            out.append((match.group("name").strip(), match.group("left").strip(),
                        match.group("op"), match.group("right").strip()))
    return out


def _sums_by_name(fields: List[Field]) -> List[Tuple[str, str, str, str]]:
    """The sums a set of field names implies on its own, in an order where
    each only uses fields that come before it or are read directly."""
    plain = [f for f in fields if not f.computed]

    def one(test) -> str:
        found = [f.name for f in plain if test(_words(f.name))]
        return found[0] if len(found) == 1 else ""

    money = lambda w: bool(w & {"earning", "fare", "pay", "income", "revenue", "wage"})
    start_odo = one(lambda w: "odometer" in w and w & {"start", "begin", "beginning"})
    end_odo = one(lambda w: "odometer" in w and w & {"end", "finish", "final"})
    start_time = one(lambda w: "time" in w and "start" in w and len(w) == 2)
    end_time = one(lambda w: "time" in w and "end" in w and len(w) == 2)
    distance = one(lambda w: "distance" in w and "odometer" not in w)
    # "hour" and "duration" both read as "time" here.
    elapsed = one(lambda w: "elapsed" in w) or one(lambda w: w == {"time"})
    speed = one(lambda w: "speed" in w)
    total = one(lambda w: money(w) and not w & {"mile", "time", "per"})
    per_mile = one(lambda w: money(w) and "mile" in w)
    per_hour = one(lambda w: money(w) and "time" in w)
    out = []
    if distance and start_odo and end_odo:
        out.append((distance, end_odo, "-", start_odo))
    if elapsed and start_time and end_time:
        out.append((elapsed, end_time, "-", start_time))
    if speed and distance and elapsed:
        out.append((speed, distance, "/", elapsed))
    if per_mile and total and distance:
        out.append((per_mile, total, "/", distance))
    if per_hour and total and elapsed:
        out.append((per_hour, total, "/", elapsed))
    return out


def _kind_by_name(name: str) -> str:
    words = _words(name)
    if words & {"odometer", "mileage"}:
        return values.DISTANCE
    if words & {"earning", "fare", "tip", "pay", "income", "revenue", "cost",
                "price", "fee", "wage"}:
        return values.MONEY
    if "time" in words and words & {"start", "end"} and len(words) == 2:
        return values.TIMESTAMP
    return ""


def suggest(raw: Any, body: str = "", photos: int = 0,
            seen: Optional[Dict[str, str]] = None) -> Optional[Dict[str, Any]]:
    """The declaration a routine's prompt already describes, or None.

    A real routine asked for ten plain fields and then, in its prompt, told the
    model how to work out five of them:

        - Distance traveled = higher odometer − lower odometer
        - Elapsed time = exact end camera timestamp − exact start camera timestamp
        - Earnings per hour = typed total earnings ÷ exact elapsed hours

    So the model did that arithmetic in prose on every run, and a fifth of the
    hourly rates it wrote were off by more than rounding. Everything needed to
    do it here was already written down; it just was not written in the shape
    this reads. This reads it in that shape — each description matched to the
    one declared field it names, or left alone if it names none or two — and
    hands back the declaration for a person to look at and save.

    Times come from the photos where the routine takes two or more, because
    the camera recorded them exactly and the prompt was spending a page of
    rules on getting a model to copy them. Readings get their kind where the
    log already shows it. Nothing is suggested that would not parse cleanly.
    """
    current = parse(raw)
    if not current:
        return None
    # "text" is what an empty column is read as, which says nothing about what
    # it will hold: a new log's Start time column was "text" and that sank
    # every sum built on it.
    seen = {k: v for k, v in (seen or {}).items() if v and v != values.TEXT}
    by_name = {f.name.lower(): f for f in current}
    proposed: Dict[str, Field] = {}
    why: List[str] = []

    # Sums written in the prompt, or written in the declaration in a shape it
    # did not understand — a line that is a whole formula kept as a field name.
    lines = [str(line) for line in _lines(raw) if not _COMPUTE.match(str(line))]
    for name, left, op, right in _prose_sums(body) + _prose_sums("\n".join(lines)):
        field = by_name.get(name.lower())
        whole = f"{name} = {left} {op} {right}"
        if field is None:
            # "Average speed = distance ÷ exact elapsed hours" as one name.
            field = next((f for f in current if not f.derived and "=" in f.name
                          and f.name.split("=")[0].strip().lower() == name.lower()), None)
        if field is None or field.computed or field.source or field.name in proposed:
            continue
        others = [f for f in current if f is not field]
        a, b = _operand(left, others, name), _operand(right, others, name)
        if not a or not b or a == b:
            continue
        proposed[field.name] = Field(name, "", a, op, b)
        why.append(f"{name} = {a} {op} {b} — worked out here, from “{whole}”")

    # Nothing in the prompt, but the names alone say it: a log with a start and
    # an end odometer and a "Distance traveled" has only one sensible sum. A
    # real routine listed just the names, the model did all five sums, and a
    # quarter of them were off — 19:22 to 21:42 written down as 2 hours.
    for name, a, op, b in _sums_by_name(current):
        field = by_name.get(name.lower())
        if field is None or field.computed or field.source or field.name in proposed:
            continue
        proposed[field.name] = Field(field.name, "", a, op, b)
        why.append(f"{field.name} = {a} {op} {b} — worked out here, going by the names")

    if photos >= 2 and not any(f.source for f in current):
        for field in current:
            if field.computed or field.name in proposed:
                continue
            words = _words(field.name)
            if "time" not in words or len(words) != 2:
                continue
            end = "end" in words
            if not end and "start" not in words:
                continue
            source = "latest photo taken" if end else "earliest photo taken"
            proposed[field.name] = Field(field.name, values.TIMESTAMP, source=source)
            why.append(f"{field.name} = {source} — read off the photo's own file, "
                       "not copied by the model")

    if not proposed:
        return None

    # A formula typed into the declaration was kept as one long field name;
    # what it becomes is called by the part before the "=", and anything
    # built on it has to say that name.
    renamed = {old: new.name for old, new in proposed.items() if old != new.name}
    out: List[Field] = []
    for field in current:
        field = proposed.get(field.name, field)
        if field.computed:
            field = field._replace(left=renamed.get(field.left, field.left),
                                   right=renamed.get(field.right, field.right))
        elif not field.derived and not field.kind:
            kind = (seen or {}).get(field.name, "")
            if kind not in (values.DISTANCE, values.MONEY, values.SPEED,
                            values.DURATION, values.TIMESTAMP):
                kind = _kind_by_name(field.name)
            if kind:
                field = field._replace(kind=kind)
        out.append(field)

    # Only sums that mean something with the kinds involved: a description
    # matched to the wrong field shows up as money minus a distance.
    known = dict(seen or {})
    known.update(kinds(out))
    for _ in out:
        for field in out:
            if field.computed:
                kind = result_kind(known.get(field.left, ""), field.op,
                                   known.get(field.right, ""))
                if kind:
                    known[field.name] = kind
    for at, field in enumerate(out):
        if field.computed and field.name != current[at].name or \
                field.computed and not current[at].computed:
            if known.get(field.left) and known.get(field.right) and \
                    not result_kind(known[field.left], field.op, known[field.right]):
                return None
    if problems(out) or declarations(out) == declarations(current):
        return None
    return {"record": declarations(out), "why": why}
