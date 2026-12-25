"""Check 90: a column's dates read in its declared form, against pandas and the operating system's month names.

Fieldwork's fepi-1: in Describe columns..., a column of Tabular data (0.36.0) or Point data (0.25.0) declares how its
dates are written, and the steps after read each cell to year-month-day. Nothing is guessed: 03/04/2026 is read only as
the column says. The fixture holds every day from 2020-01-01 to 2026-12-31 written in each form, Excel serial numbers 1
to 400, every DHIS2 week id of the three kinds from 2015 to 2030, and cells written to fail, each with what Fieldwork's
readDateIn read. The rules Fieldwork states are read here as the specification (`declaredParameters.semantics`).

References:

- **pandas** (`pd.Timestamp`, `pd.Timedelta`) for the calendar: whether a day exists, and the day a serial number or a
  week id is. The shape of a cell -- which separators, how many digits -- is the stated rule, written here.
- **The month names of the operating system's locales**, read through Python's `locale` and `time.strftime` for
  English, French, Spanish and Portuguese, full and abbreviated. Fieldwork's own table of names is declared in the
  fixture; this checks that every name the locales give is in it, for the same month. CPython only: Pyodide has no
  locales, and a Pyodide run says so and reads the names from the declared table alone.
- **Python's `datetime.date.fromisocalendar`** for a week from Monday (ISO 8601). A week from Sunday or Saturday has no
  reference outside the rule here: its first day is found from 4 January, the rule's other wording, with pandas.

Criteria, fixed before running:

1. **Each cell** Fieldwork reads to the day (and minute) the reference reads; refused where the reference refuses it,
   and read where the reference reads it.
2. **Every month name** the four locales give, accents and a trailing dot taken off, is in Fieldwork's table, for the
   same month; and no name in the table stands for two months.
3. **Every form** is in the fixture, with cells read and cells refused.
"""

import json
import locale
import pathlib
import platform
import re
import sys
import time
import unicodedata
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from .fixtures import load_fixture

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "date-forms-001.json"
RESULT = HERE.parent / "results" / "check-90-date-forms.json"
LOCALES = {"English": "en_US.UTF-8", "French": "fr_FR.UTF-8", "Spanish": "es_ES.UTF-8",
           "Portuguese (Brazil)": "pt_BR.UTF-8", "Portuguese (Portugal)": "pt_PT.UTF-8"}
ISO = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?$")
TIME = re.compile(r"^(\d{1,2}):(\d{2})(?::(\d{2}))?$")


def plain(word: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", word) if unicodedata.category(c) != "Mn").lower().rstrip(".")


def locale_names() -> dict | None:
    """Each locale's full and abbreviated month names, or None where the runtime has no locales."""
    names = {}
    try:
        for language, name in LOCALES.items():
            locale.setlocale(locale.LC_TIME, name)
            names[language] = [(m, time.strftime(f, (2026, m, 1, 0, 0, 0, 0, 1, 0))) for m in range(1, 13) for f in ("%B", "%b")]
    except (locale.Error, ValueError):
        return None
    finally:
        try:
            locale.setlocale(locale.LC_TIME, "C")
        except locale.Error:
            pass
    return names


def day(y: int, m: int, d: int):
    """The day, through pandas, or None where the calendar has no such day."""
    try:
        return pd.Timestamp(year=y, month=m, day=d)
    except ValueError:
        return None


def with_time(stamp, hm) -> str:
    return stamp.strftime("%Y-%m-%d") + (f"T{hm}" if hm else "")


def reference(raw: str, form: str, months: dict):
    """What the stated rule reads, the calendar from pandas: an ISO string, None for blank, or 'refused'."""
    text = raw.strip()
    if not text:
        return None
    if ISO.match(text):
        # Read as it is only where it is a day and its time of day is hh:mm (Gemini's review of PR #35): its shape alone
        # let 2026-02-30 and 25:99 through.
        stamp = day(int(text[:4]), int(text[5:7]), int(text[8:10]))
        if stamp is None:
            return "refused"
        if len(text) > 10:
            t = TIME.match(text[11:])
            if not t or int(t[1]) > 23 or int(t[2]) > 59 or (t[3] is not None and int(t[3]) > 59):
                return "refused"
            return with_time(stamp, f"{int(t[1]):02d}:{t[2]}")
        return with_time(stamp, None)
    if form == "excel-serial":
        if not re.fullmatch(r"\d+(?:\.\d+)?", text):
            return "refused"
        n = float(text)
        whole = int(n)
        if whole < 1 or whole == 60:
            return "refused"
        origin = pd.Timestamp("1899-12-31") if whole < 60 else pd.Timestamp("1899-12-30")
        minutes = round((n - whole) * 1440)
        stamp = origin + timedelta(days=whole) + timedelta(minutes=minutes)
        return stamp.strftime("%Y-%m-%d") if minutes % 1440 == 0 else stamp.strftime("%Y-%m-%dT%H:%M")
    if form == "dhis2-week":
        m = re.fullmatch(r"(\d{4})(Sun|Sat)?W(\d{1,2})", text)
        if not m:
            return "refused"
        year, kind, week = int(m[1]), m[2] or "", int(m[3])
        if kind == "":
            try:
                return date.fromisocalendar(year, week, 1).isoformat()
            except ValueError:
                return "refused"
        # From 4 January: week 1 is the week holding it, whatever day the week starts on.
        start = {"Sun": 6, "Sat": 5}[kind]  # pandas dayofweek: Monday 0, Saturday 5, Sunday 6
        jan4 = pd.Timestamp(year=year, month=1, day=4)
        first = jan4 - timedelta(days=(jan4.dayofweek - start) % 7)
        next_first = pd.Timestamp(year=year + 1, month=1, day=4)
        next_first -= timedelta(days=(next_first.dayofweek - start) % 7)
        stamp = first + timedelta(weeks=week - 1)
        return stamp.strftime("%Y-%m-%d") if week >= 1 and stamp < next_first else "refused"
    parts = re.split(r"\s+(?=\d{1,2}:)", text)
    hm = None
    if len(parts) > 2:
        return "refused"
    if len(parts) == 2:
        t = TIME.match(parts[1])
        if not t or int(t[1]) > 23 or int(t[2]) > 59 or (t[3] is not None and int(t[3]) > 59):
            return "refused"
        hm = f"{int(t[1]):02d}:{t[2]}"
    if form == "day month-name year":
        m = re.fullmatch(r"(\d{1,2})[-\s/.]([^\W\d_]+)\.?[-\s/.](\d{2}|\d{4})", parts[0])
        if not m or plain(m[2]) not in months or len(m[3]) != 4:
            return "refused"
        stamp = day(int(m[3]), months[plain(m[2])], int(m[1]))
    else:
        m = re.fullmatch(r"(\d{1,2})([/.-])(\d{1,2})\2(\d{2}|\d{4})", parts[0])
        if not m or len(m[4]) != 4:
            return "refused"
        a, b = int(m[1]), int(m[3])
        d, mo = (a, b) if form == "day/month/year" else (b, a)
        stamp = day(int(m[4]), mo, d)
    return with_time(stamp, hm) if stamp is not None else "refused"


def run(fixture_path: pathlib.Path = FIXTURE) -> dict:
    fixture, digest = load_fixture(fixture_path)
    table = fixture["declaredParameters"]["monthNames"]
    divergences = []
    months = {}
    for i, names in enumerate(table, start=1):
        for name in names:
            if months.get(name, i) != i:
                divergences.append({"where": "month names", "name": name, "fieldwork": [months[name], i], "reference": "one month"})
            months[name] = i
    found = locale_names()
    compared_names = 0
    if found is not None:
        for language, pairs in found.items():
            for month, name in pairs:
                compared_names += 1
                if months.get(plain(name)) != month:
                    divergences.append({"where": f"month names · {language}", "name": name, "fieldwork": months.get(plain(name)), "reference": month})
    counts = {}
    for raw, form, read in fixture["output"]["cells"]:
        expected = reference(raw, form, months)
        got = "refused" if isinstance(read, dict) else read
        kind = "blank" if got is None else "refused" if got == "refused" else "read"
        counts.setdefault(form, {"read": 0, "refused": 0, "blank": 0})[kind] += 1
        if got != expected:
            divergences.append({"where": f"{form} · {raw!r}", "fieldwork": read, "reference": expected})
    forms = ["day/month/year", "month/day/year", "day month-name year", "excel-serial", "dhis2-week"]
    for form in forms:
        if not counts.get(form, {}).get("read") or not counts.get(form, {}).get("refused"):
            divergences.append({"where": f"{form} · coverage", "fieldwork": counts.get(form), "reference": "cells read and cells refused"})
    return {
        "check": "90-date-forms",
        "ranAt": datetime.now(timezone.utc).isoformat(),
        "environment": {"runtime": f"{platform.python_implementation()} {platform.python_version()} on {platform.system()} {platform.machine()}",
                        "isPyodide": sys.platform == "emscripten", "pandas": pd.__version__, "locales": found is not None},
        "fixture": {"id": fixture["fixtureId"], "sha256": digest, "application": fixture["application"], "operation": fixture["operation"]},
        "criterion": {"cells": "each cell read to the day and minute the reference reads, refused where it refuses",
                      "monthNames": "every full and abbreviated month name of the English, French, Spanish and Portuguese locales is in Fieldwork's table for the same month; no name stands for two months",
                      "coverage": "every form has cells read and cells refused"},
        "cells": len(fixture["output"]["cells"]),
        "cellsByForm": counts,
        "localeMonthNamesCompared": compared_names,
        "divergences": divergences,
        "notEstablished": ["The shape of a cell -- its separators and digits -- is checked against the rule Fieldwork states, written again here; pandas decides only the calendar.",
                           "Month names in languages other than English, French, Spanish and Portuguese, and the names Fieldwork adds that no locale gives (setiembre, sept in English): only that none stands for two months.",
                           "A week from Sunday or Saturday against an outside implementation: only the rule's other wording, from 4 January.",
                           "Excel's 1904 date system, used by some Mac workbooks: Fieldwork reads the 1900 system only.",
                           "Pyodide against the locales: it has none, so a Pyodide run compares the cells with the declared table alone."],
        "agrees": not divergences,
    }


if __name__ == "__main__":
    result = run()
    RESULT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: result[k] for k in ("check", "cells", "localeMonthNamesCompared", "agrees")}))
    for d in result["divergences"][:20]:
        print(d)
    sys.exit(0 if result["agrees"] else 1)
