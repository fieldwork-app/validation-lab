"""Check 86: Cases by period, reporting completeness by period, against pandas.

A weekly count that falls because facilities stopped reporting reads as control. Cases by period 0.17.0 puts beside every
period the units that reported in it, against a register of the units expected to report, or, with none, the units seen
anywhere in the series (Fieldwork's fepi-4 finding).

The rules Fieldwork states, read here as the specification (the fixture's `declaredParameters.semantics`):

- Each record is in the period of its date: a week keyed by the Monday before (or the Sunday before, for weeks from
  Sunday), a month as YYYY-MM. A record with an end is in every period from its date to its end; a blank end runs to
  the date stated for it.
- A unit reports in a period where at least one of its records is there, a count of 0 included.
- The periods run from the first to the last with any record, an empty one kept.
- The expected units are the register's, trimmed, blanks left out; with no register, every unit seen in the series.
- Each period: the expected, the expected units reporting, completeness = reporting / expected x 100, the expected
  units silent in order, and below the target where completeness is under it (80 unless stated).
- A unit the register lacks is named and counted in no period. A dated record with no unit counts as no unit's
  report. An undated record is in no period and is not counted as one without a unit.

Criteria, fixed before running:

1. **The periods**, their keys, labels and order, equal those pandas makes from the dates.
2. **Each period's** expected and reporting counts, and its silent units in order, equal pandas'.
3. **Its completeness** within 1e-12 relative, and below the target exactly where pandas' is.
4. **The expected units** (how many, and from where), the units the register lacks, and the records with no unit,
   equal pandas'.
"""

import json
import pathlib
import platform
import sys
from datetime import datetime, timezone

import pandas as pd

from .fixtures import load_fixture

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "case-series-completeness-001.json"
RESULT = HERE.parent / "results" / "check-86-case-series-completeness.json"
REL = 1e-12


def period_of(dates: pd.Series, period: str) -> pd.Series:
    if period == "month":
        return dates.dt.strftime("%Y-%m")
    back = (dates.dt.weekday + 1) % 7 if period == "week-sunday" else dates.dt.weekday
    return (dates - pd.to_timedelta(back, unit="D")).dt.strftime("%Y-%m-%d")


def every_period(first: str, last: str, period: str) -> list[str]:
    if period == "month":
        return [p.strftime("%Y-%m") for p in pd.period_range(first, last, freq="M")]
    return [d.strftime("%Y-%m-%d") for d in pd.date_range(first, last, freq="7D")]


def reference(case: dict) -> dict:
    d = case["declared"]
    frame = pd.DataFrame(case["records"])
    frame["_date"] = pd.to_datetime(frame[d["dateField"]], format="%Y-%m-%d", errors="coerce")
    dated = frame[frame["_date"].notna()].copy()
    dated["_unit"] = dated[d["unitField"]].fillna("").astype(str).str.strip()
    dated["_first"] = period_of(dated["_date"], d["period"])
    if d.get("endField"):
        ends = dated[d["endField"]].fillna("").astype(str).str.strip().replace("", d.get("openUntil") or "")
        dated["_last"] = period_of(pd.to_datetime(ends, format="%Y-%m-%d"), d["period"])
    else:
        dated["_last"] = dated["_first"]
    # EACH RECORD IN EVERY PERIOD IT COVERS, then the units in each.
    dated["_periods"] = [every_period(a, b, d["period"]) for a, b in zip(dated["_first"], dated["_last"])]
    covered = dated.explode("_periods")
    periods = every_period(covered["_periods"].min(), covered["_periods"].max(), d["period"])
    with_unit = covered[covered["_unit"] != ""]
    here = with_unit.groupby("_periods")["_unit"].agg(set).to_dict()
    seen = set(with_unit["_unit"])
    if "register" in d:
        expected = sorted({str(u).strip() for u in d["register"] if str(u).strip()})
    else:
        expected = sorted(seen)
    target = d.get("target", 80)
    rows = []
    for key in periods:
        units = here.get(key, set())
        reporting = [u for u in expected if u in units]
        share = len(reporting) / len(expected) * 100 if expected else None
        rows.append({"key": key, "label": key if d["period"] == "month" else f"Week beginning {key}",
                     "expected": len(expected), "reported": len(reporting), "completeness": share,
                     "silent": [u for u in expected if u not in units],
                     "belowTarget": share is not None and share < target})
    return {"expectedFrom": "register" if "register" in d else "series", "expectedUnits": len(expected), "target": target,
            "notInRegister": sorted(seen - set(expected)) if "register" in d else [],
            "unitlessRecords": int((dated["_unit"] == "").sum()), "periods": rows}


def close(a, b):
    return (a is None and b is None) or (a is not None and b is not None and abs(a - b) <= REL * max(abs(b), 1e-300))


def compare(case: dict, divergences: list, counted: dict) -> None:
    name, got, want = case["name"], case["fieldwork"], reference(case)
    for key in ("expectedFrom", "expectedUnits", "target", "notInRegister", "unitlessRecords"):
        if got[key] != want[key]:
            divergences.append({"where": f"{name} · {key}", "fieldwork": got[key], "reference": want[key]})
    if [p["key"] for p in got["periods"]] != [p["key"] for p in want["periods"]]:
        divergences.append({"where": f"{name} · the periods", "fieldwork": [p["key"] for p in got["periods"]],
                            "reference": [p["key"] for p in want["periods"]]})
        return
    for g, w in zip(got["periods"], want["periods"]):
        counted["periods"] += 1
        same = all(g[k] == w[k] for k in ("label", "expected", "reported", "silent", "belowTarget")) and close(g["completeness"], w["completeness"])
        if not same:
            divergences.append({"where": f"{name} · {w['key']}", "fieldwork": g, "reference": w})


def run(fixture_path: pathlib.Path = FIXTURE) -> dict:
    fixture, digest = load_fixture(fixture_path)
    divergences, counted = [], {"periods": 0}
    for case in fixture["output"]["cases"]:
        compare(case, divergences, counted)
    return {
        "check": "86-case-series-completeness",
        "ranAt": datetime.now(timezone.utc).isoformat(),
        "environment": {"runtime": f"{platform.python_implementation()} {platform.python_version()} on {platform.system()} {platform.machine()}",
                        "isPyodide": sys.platform == "emscripten", "pandas": pd.__version__},
        "fixture": {"id": fixture["fixtureId"], "sha256": digest, "application": fixture["application"], "operation": fixture["operation"]},
        "criterion": {"periods": "keys, labels and order equal to those pandas makes from the dates",
                      "each period": "expected and reporting counts and the silent units in order equal pandas'",
                      "completeness": f"within {REL} relative; below the target exactly where pandas' is",
                      "units": "the expected units (how many, from where), those the register lacks, and the records with no unit equal pandas'"},
        "cases": len(fixture["output"]["cases"]), "periodsCompared": counted["periods"],
        "divergences": divergences,
        "notEstablished": ["That a record means a report: in a list of cases alone, a unit with no case in a period has no record either, and reads as silent.",
                           "That the register is right: the practitioner supplies it.",
                           "The order of the units where it would differ between JavaScript's localeCompare and Python's sort: these names sort the same in both.",
                           "Cases by period's counts themselves: check 22 holds the series to pandas.",
                           "Pyodide: this run is CPython unless the result says otherwise."],
        "agrees": not divergences,
    }


if __name__ == "__main__":
    result = run()
    RESULT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("check", "cases", "periodsCompared", "agrees")}))
    for d in result["divergences"]:
        print(d)
    sys.exit(0 if result["agrees"] else 1)
