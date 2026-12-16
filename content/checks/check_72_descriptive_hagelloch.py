"""Check 72: Descriptive statistics of Hagelloch's 188 children, against numpy and R.

Descriptive statistics 0.1.0 (Fieldwork, 2026-12-15), in Hagelloch's "Who fell ill?" workflow, describes age, a column of
numbers, and complications, of categories, by gender and by school class. Here every figure is worked out again from
the fixture's records:

- numbers: n, not recorded, the mean, the sample standard deviation (n - 1), the median, the mode and the values tied
  as mode, the lower and upper quartiles by Hyndman and Fan's type 7 (numpy's "linear", R's quantile type 7), the
  minimum and the maximum. The mode is the smallest of the values that occur most often and "values tied as mode" how
  many occur that often, 1 where it is unique; where nothing repeats neither has a value. Descriptive statistics 0.2.0
  added the two (2026-12-16), and this is the first time they have been checked against anything;
- categories: each value's n and its percent of the group;
- the groups: All, every record; each value of the by column; and "not recorded" for a blank by value.

Criteria, fixed before running:

1. The same rows, keyed by column, kind, value, group and statistic, no more and no fewer.
2. Every count exactly equal; every other figure within 1e-9 relative of numpy's.
3. **Another opinion:** where R is installed, every figure of numbers within 1e-9 relative of R's `mean`, `sd`,
   `median`, `quantile(type = 7)`, `min` and `max`, and each category's count equal to R's `table`.

What this cannot establish: a tie for the mode - every group of Hagelloch's ages has a single most common value, so
the smallest-of-the-tied rule is not exercised here, and only Fieldwork's own unit tests exercise it; check 73's
distance column does exercise no mode at all. Nor: that age is the column to describe, or gender and class the groups,
which are the workflow's choices; any other quartile type, which Fieldwork does not offer; a column with values not recorded, which
Hagelloch's age and complications do not have (gender's 11 blanks are a group here, not missing values).

Design record: fieldwork experiment 257, D10.
"""
import json
import math
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

import numpy as np

from .fixtures import load_fixture

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "descriptive-hagelloch-001.json"
RESULT = HERE.parent / "results" / "check-72-descriptive-hagelloch.json"
NUMBER_STATISTICS = ["n", "not recorded", "mean", "standard deviation", "median", "mode", "values tied as mode",
                     "lower quartile", "upper quartile", "minimum", "maximum"]


def blank(v):
    return v is None or (isinstance(v, str) and v.strip() == "")


def groups_of(records, by):
    seen = []
    for r in records:
        if not blank(r[by]) and str(r[by]).strip() not in seen:
            seen.append(str(r[by]).strip())
    out = [("All", lambda r: True)] + [(v, lambda r, v=v: not blank(r[by]) and str(r[by]).strip() == v) for v in seen]
    if any(blank(r[by]) for r in records):
        out.append(("not recorded", lambda r: blank(r[by])))
    return out


def mode_of(present):
    """The smallest of the values that occur most often, and how many occur that often.

    A wide row holds one cell for each statistic, so a tie cannot be a list: Fieldwork reports the smallest tied value
    and says how many tied. Where nothing repeats, or there is no value at all, neither has a value.
    """
    if not len(present):
        return None, None
    values, counts = np.unique(present, return_counts=True)
    most = int(counts.max())
    if most == 1:
        return None, None
    tied = values[counts == most]
    return float(tied.min()), int(len(tied))


def numbers(values):
    present = np.array([float(v) for v in values if not blank(v)])
    n = len(present)
    mode, tied = mode_of(present)
    return {"n": n, "not recorded": len(values) - n, "mean": float(np.mean(present)),
            "standard deviation": float(np.std(present, ddof=1)) if n > 1 else None,
            "median": float(np.median(present)), "mode": mode, "values tied as mode": tied,
            "lower quartile": float(np.quantile(present, 0.25, method="linear")),
            "upper quartile": float(np.quantile(present, 0.75, method="linear")),
            "minimum": float(np.min(present)), "maximum": float(np.max(present))}


def expected(records, columns, by):
    rows = {}
    for column in columns:
        kind = "numbers" if all(blank(r[column]) or isinstance(r[column], (int, float)) for r in records) else "categories"
        for label, holds in groups_of(records, by):
            members = [r for r in records if holds(r)]
            if kind == "numbers":
                for statistic, v in numbers([r[column] for r in members]).items():
                    rows[(column, kind, "", label, statistic)] = v
            else:
                values = [str(r[column]).strip() for r in members if not blank(r[column])]
                for value in sorted(set(str(r[column]).strip() for r in records if not blank(r[column]))):
                    k = values.count(value)
                    rows[(column, kind, value, label, "n")] = k
                    rows[(column, kind, value, label, "percent")] = 100 * k / len(values) if values else None
    return rows


def r_opinion(records, columns, by):
    if sys.platform == "emscripten":
        return {"status": "not available", "reason": "the browser kernel has no R"}
    if not shutil.which("Rscript"):
        return {"status": "not available", "reason": "Rscript is not installed"}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump({"records": records, "columns": columns, "by": by}, f)
        path = f.name
    try:
        out = subprocess.run(["Rscript", str(HERE / "r_describe.R"), path], capture_output=True, text=True, timeout=120,
                             env={**os.environ, "LANGUAGE": "en"})
    except subprocess.TimeoutExpired:
        return {"status": "failed", "reason": "r_describe.R took longer than 120 s"}
    finally:
        os.unlink(path)
    if out.returncode == 3:
        return {"status": "not available", "reason": out.stdout.strip()}
    if out.returncode != 0:
        err = [line.strip() for line in out.stderr.splitlines() if line.strip()]
        return {"status": "failed", "reason": " ".join(err[-3:]) or f"exit {out.returncode}"}
    rows = {}
    for line in out.stdout.splitlines():
        column, kind, value, group, statistic, number = line.split("\t")
        rows[(column, kind, value, group, statistic)] = None if number == "NA" else float(number)
    return {"status": "answered", "rows": rows}


def same(a, b):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= 1e-9 * max(1.0, abs(b))


def run(fixture_path=FIXTURE):
    fixture, digest = load_fixture(fixture_path)
    records = fixture["input"]["records"]
    steps, divergences = [], []
    for request, made in zip(fixture["input"]["steps"], fixture["output"]["steps"]):
        columns, by = request["settings"]["columns"], request["settings"]["by"]
        want = expected(records, columns, by)
        got = {(r["key"]["column"], r["key"]["kind"], r["key"]["value"], r["key"][by], r["key"]["statistic"]): r["value"]
               for r in made["table"]["rows"]}
        missing, extra = sorted(set(want) - set(got)), sorted(set(got) - set(want))
        wrong = [{"row": list(k), "fieldwork": got[k], "here": want[k]} for k in want if k in got and not same(got[k], want[k])]
        r = r_opinion(records, columns, by)
        entry = {"id": request["id"], "by": by, "rows": len(got), "missing": [list(k) for k in missing],
                 "extra": [list(k) for k in extra], "wrong": wrong, "r": {"status": r["status"]}}
        if r["status"] == "answered":
            compared = [k for k in r["rows"] if k in got]
            r_wrong = [{"row": list(k), "fieldwork": got[k], "r": r["rows"][k]} for k in compared if not same(got[k], r["rows"][k])]
            entry["r"].update({"compared": len(compared), "wrong": r_wrong, "notInFieldwork": [list(k) for k in r["rows"] if k not in got]})
        elif r["status"] != "not available" or "reason" in r:
            entry["r"]["reason"] = r.get("reason")
        entry["agrees"] = not missing and not extra and not wrong and r["status"] != "failed" and \
            (r["status"] != "answered" or (not entry["r"]["wrong"] and not entry["r"]["notInFieldwork"]))
        steps.append(entry)
        if not entry["agrees"]:
            divergences.append(entry)
    report = {"check": "72-descriptive-hagelloch", "fixture": {"id": fixture["fixtureId"], "sha256": digest, "application": fixture["application"],
                          "operation": fixture["operation"]},
              "release": fixture["operation"]["release"], "agrees": not divergences, "steps": steps,
              "divergences": divergences,
              "environment": {"python": platform.python_version(), "numpy": np.__version__},
              "ranAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "notEstablished": ["That age is the column to describe, or gender and class the groups: the workflow's choices.",
                                 "A tie for the mode: every group of Hagelloch's ages has one value ahead of the rest, so "
                                 "the smallest-of-the-tied rule is unexercised by this fixture. Check 73's distance column "
                                 "does exercise no mode at all.",
                                 "Any quartile type but 7, which Fieldwork does not offer.",
                                 "A column with values not recorded: Hagelloch's age and complications have none."]}
    if sys.platform != "emscripten":
        RESULT.parent.mkdir(parents=True, exist_ok=True)
        RESULT.write_text(json.dumps(report, indent=1) + "\n")
    return report


if __name__ == "__main__":
    rep = run()
    print("agrees:", rep["agrees"])
    for s in rep["steps"]:
        print(" ", s["id"], s["rows"], "rows; R:", s["r"])
    for d in rep["divergences"]:
        print(" ", json.dumps(d)[:600])
