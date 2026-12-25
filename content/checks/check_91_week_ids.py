"""Check 91: each day's week and its DHIS2 period id, against Python's ISO calendar and the rule's other wording.

Fieldwork's fepi-1: Cases by period (0.18.0) counts by weeks from Monday, Sunday or Saturday, and writes each week's
DHIS2 period id in a `week` column: 2024W12, 2024SunW12, 2024SatW12. Week 1 of a year is the first week holding four or
more of its days, the rule DHIS2's WeeklyAbstractPeriodType applies to all three (WeekFields.of(firstDay, 4)); it is
ISO 8601's for Monday weeks and the MMWR's for Sunday weeks. The fixture holds every day from 2015-01-01 to 2030-12-31,
with the first day of its week and the week's id as Fieldwork wrote them, for each of the three. Fieldwork reads the
year from the week's fourth day; this check finds it from 4 January.

References:

- **Python's `datetime.date.isocalendar`** for weeks from Monday: ISO 8601, implemented by others.
- **epiweeks** (Mohammed Alshehri, MIT), `Week.fromdate(day, system="cdc")` for weeks from Sunday, the MMWR's, and
  `system="iso"` for weeks from Monday. It runs on CPython; where it is not installed, as in Pyodide unless micropip
  fetches it, it is not compared, and the result says so.
- **The rule's other wording, with pandas,** for all three: week 1 is the week holding 4 January, and a day's week is
  numbered from the latest such week 1 on or before it. For Saturday weeks this is the only reference here: neither
  epiweeks nor Python numbers them.

Criteria, fixed before running:

1. **Each day's week starts** on the day the reference finds: the latest Monday, Sunday or Saturday on or before it.
2. **Each week's id** is the one each reference writes: year, W, SunW or SatW, the number without a leading zero.
3. **Every day** from 2015 to 2030 is in the fixture, once, for each kind, and the years with a week 53 of each kind are
   listed.
"""

import json
import pathlib
import platform
import sys
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from .fixtures import load_fixture

try:
    import epiweeks
except ImportError:  # Pyodide, unless micropip has fetched it.
    epiweeks = None

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "week-ids-001.json"
RESULT = HERE.parent / "results" / "check-91-week-ids.json"
KINDS = {"week": ("W", 0), "week-sunday": ("SunW", 6), "week-saturday": ("SatW", 5)}  # pandas dayofweek: Monday 0


def week_one(year: int, start: int) -> pd.Timestamp:
    jan4 = pd.Timestamp(year=year, month=1, day=4)
    return jan4 - timedelta(days=(jan4.dayofweek - start) % 7)


def by_january_4(day: pd.Timestamp, kind: str) -> tuple[str, str]:
    tag, start = KINDS[kind]
    first = day - timedelta(days=(day.dayofweek - start) % 7)
    year = day.year + 1 if first >= week_one(day.year + 1, start) else day.year if first >= week_one(day.year, start) else day.year - 1
    number = (first - week_one(year, start)).days // 7 + 1
    return first.strftime("%Y-%m-%d"), f"{year}{tag}{number}"


def run(fixture_path: pathlib.Path = FIXTURE) -> dict:
    fixture, digest = load_fixture(fixture_path)
    out = fixture["output"]
    days = out["days"]
    divergences = []
    expected_days = [(date(2015, 1, 1) + timedelta(days=i)).isoformat() for i in range((date(2030, 12, 31) - date(2015, 1, 1)).days + 1)]
    if days != expected_days:
        divergences.append({"where": "days", "fieldwork": len(days), "reference": len(expected_days)})
    compared = {"ISO calendar": 0, "from 4 January": 0, "epiweeks": 0}
    EPI = {"week": ("iso", "W"), "week-sunday": ("cdc", "SunW")}
    week53 = {kind: [] for kind in KINDS}
    for kind in KINDS:
        if len(out["starts"][kind]) != len(days) or len(out["weeks"][kind]) != len(days):
            divergences.append({"where": f"{kind} · coverage", "fieldwork": len(out["weeks"][kind]), "reference": len(days)})
            continue
        for i, text in enumerate(days):
            day = pd.Timestamp(text)
            start, wid = by_january_4(day, kind)
            got_start, got_id = out["starts"][kind][i], out["weeks"][kind][i]
            compared["from 4 January"] += 1
            if (got_start, got_id) != (start, wid):
                divergences.append({"where": f"{kind} · {text} · from 4 January", "fieldwork": [got_start, got_id], "reference": [start, wid]})
            if kind == "week":
                iso = date.fromisoformat(text).isocalendar()
                monday = date.fromisoformat(text) - timedelta(days=iso.weekday - 1)
                compared["ISO calendar"] += 1
                if (got_start, got_id) != (monday.isoformat(), f"{iso.year}W{iso.week}"):
                    divergences.append({"where": f"week · {text} · ISO calendar", "fieldwork": [got_start, got_id], "reference": [monday.isoformat(), f"{iso.year}W{iso.week}"]})
            if epiweeks is not None and kind in EPI:
                system, tag = EPI[kind]
                w = epiweeks.Week.fromdate(date.fromisoformat(text), system=system)
                compared["epiweeks"] += 1
                if (got_start, got_id) != (w.startdate().isoformat(), f"{w.year}{tag}{w.week}"):
                    divergences.append({"where": f"{kind} · {text} · epiweeks {system}", "fieldwork": [got_start, got_id], "reference": [w.startdate().isoformat(), f"{w.year}{tag}{w.week}"]})
            if got_id.endswith(f"{KINDS[kind][0]}53") and got_id[:4] not in week53[kind]:
                week53[kind].append(got_id[:4])
    return {
        "check": "91-week-ids",
        "ranAt": datetime.now(timezone.utc).isoformat(),
        "environment": {"runtime": f"{platform.python_implementation()} {platform.python_version()} on {platform.system()} {platform.machine()}",
                        "isPyodide": sys.platform == "emscripten", "pandas": pd.__version__,
                        "epiweeks": __import__("importlib.metadata").metadata.version("epiweeks") if epiweeks else None},
        "fixture": {"id": fixture["fixtureId"], "sha256": digest, "application": fixture["application"], "operation": fixture["operation"]},
        "criterion": {"starts": "each day's week starts on the latest Monday, Sunday or Saturday on or before it",
                      "ids": "each week's id as each reference writes it: all three from 4 January; Monday weeks against Python's ISO calendar and epiweeks (iso); Sunday weeks against epiweeks (cdc)",
                      "coverage": "every day from 2015 to 2030 once, for each kind"},
        "days": len(days),
        "compared": compared,
        "epiweeksRan": epiweeks is not None,
        "yearsWithWeek53": week53,
        "divergences": divergences,
        "notEstablished": ["Saturday weeks against an implementation outside Fieldwork: only the rule's other wording, from 4 January, written here. Neither epiweeks nor Python numbers them.",
                           "Pyodide against epiweeks, where micropip has not fetched it: only the ISO calendar and the rule from 4 January.",
                           "That a ministry numbers Saturday weeks this way: DHIS2's period type is the only source found.",
                           "Days before 2015 or after 2030."],
        "agrees": not divergences,
    }


if __name__ == "__main__":
    result = run()
    RESULT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("check", "days", "compared", "yearsWithWeek53", "agrees")}))
    for d in result["divergences"][:20]:
        print(d)
    sys.exit(0 if result["agrees"] else 1)
