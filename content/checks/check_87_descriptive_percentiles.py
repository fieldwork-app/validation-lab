"""Check 87: Descriptive statistics, percentiles beyond the quartiles, against pandas and numpy.

The median says when half the reports are in; a surveillance officer also needs to know when nearly all are. Descriptive
statistics 0.3.0 gives the percentiles asked of a column of numbers, beside the median and quartiles that checks 72 and
73 already hold to pandas (Fieldwork's fepi-4 finding: an onset-to-report lag read by its 90th and 95th percentiles).

The rules Fieldwork states, read here as the specification (the fixture's `declaredParameters.semantics`):

- Each percentile asked, Hyndman and Fan's type 7 (R's default, numpy's `linear`), over the recorded values in each
  group and in All; none where there is no value.
- Asked out of order or twice, the percentiles are put in order and kept once, each named "<p>th percentile" as
  English writes it. A percentile is above 0 and below 100; one outside is refused, with the reason.
- A blank is not recorded and is not a value.

The lag is recomputed here from the two dates in each record, and must equal the value Fieldwork described.

Criteria, fixed before running:

1. **Each record's lag** equals the days from its visit to its diagnosis arriving, blank where none arrived.
2. **Each group** given is one the records hold, every one of them and All, and has n and not recorded equal to pandas' counts.
3. **Each percentile** within 1e-12 relative (absolute where below 1) of `numpy.percentile(..., method="linear")`, and of pandas' `quantile`;
   exactly the percentiles asked, in order, once each, by their names.
4. **Each refusal** has a reason in words, and the refusals reach 0, 100, below 0, above 100 and not a number.
"""

import json
import math
import pathlib
import platform
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .fixtures import load_fixture

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "descriptive-percentiles-001.json"
RESULT = HERE.parent / "results" / "check-87-descriptive-percentiles.json"
REL = 1e-12


def name_of(p: float) -> str:
    if p != int(p):
        return f"{p}th percentile"
    p = int(p)
    suffix = "th" if 11 <= p % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(p % 10, "th")
    return f"{p}{suffix} percentile"


def close(a, b):
    return a is not None and b is not None and abs(a - b) <= REL * max(abs(b), 1.0)


def check_case(case: dict, divergences: list, counted: dict) -> None:
    name = case["name"]
    frame = pd.DataFrame(case["records"])
    if "date" in frame:
        received = pd.to_datetime(frame["received"].replace("", None), format="%Y-%m-%d")
        lag = (received - pd.to_datetime(frame["date"], format="%Y-%m-%d")).dt.days
        mismatched = ~((lag.isna() & frame["value"].isna()) | (lag == frame["value"]))
        counted["lags"] += len(frame)
        if mismatched.any():
            divergences.append({"where": f"{name} · the lag", "fieldwork": frame.loc[mismatched, "value"].head(5).tolist(),
                                "reference": lag[mismatched].head(5).tolist()})
    asked = sorted(set(case["settings"]["percentiles"]))
    got = {(r["group"], r["statistic"]): r["value"] for r in case["fieldwork"]}
    groups = {"All": frame["value"], **{g: part["value"] for g, part in frame.groupby("group")}}
    given = {r["group"] for r in case["fieldwork"]}
    if given != set(groups):
        divergences.append({"where": f"{name} · the groups", "fieldwork": sorted(given), "reference": sorted(groups)})
    for group, values in groups.items():
        recorded = values.dropna().astype(float)
        for stat, want in (("n", len(recorded)), ("not recorded", int(values.isna().sum()))):
            if got.get((group, stat)) != want:
                divergences.append({"where": f"{name} · {group} · {stat}", "fieldwork": got.get((group, stat)), "reference": want})
        # FROM THE ROWS, NOT THE DICTIONARY: a percentile given twice is two rows, and a dictionary would keep one.
        named = [r["statistic"] for r in case["fieldwork"] if r["group"] == group and r["statistic"].endswith("percentile")]
        if named != [name_of(p) for p in asked]:
            divergences.append({"where": f"{name} · {group} · the percentiles named", "fieldwork": named, "reference": [name_of(p) for p in asked]})
        for p in asked:
            counted["percentiles"] += 1
            value = got.get((group, name_of(p)))
            if recorded.empty:
                if value is not None:
                    divergences.append({"where": f"{name} · {group} · {name_of(p)}", "fieldwork": value, "reference": None})
                continue
            by_numpy = float(np.percentile(recorded.to_numpy(), p, method="linear"))
            by_pandas = float(recorded.quantile(p / 100, interpolation="linear"))
            if not (close(value, by_numpy) and close(value, by_pandas)):
                divergences.append({"where": f"{name} · {group} · {name_of(p)}", "fieldwork": value, "reference": [by_numpy, by_pandas]})


def run(fixture_path: pathlib.Path = FIXTURE) -> dict:
    fixture, digest = load_fixture(fixture_path)
    divergences, counted = [], {"lags": 0, "percentiles": 0, "refusals": 0}
    for case in fixture["output"]["cases"]:
        check_case(case, divergences, counted)
    # Each class of percentile that must be refused: 0, 100, below 0, above 100, and not a number.
    classes = {"zero": lambda p: p == 0, "hundred": lambda p: p == 100, "below 0": lambda p: p < 0,
               "above 100": lambda p: p > 100, "not a number": math.isnan}
    reached = set()
    for r in fixture["output"]["refused"]:
        counted["refusals"] += 1
        p = float(r["asked"])
        reached |= {k for k, test in classes.items() if test(p)}
        should = math.isnan(p) or not (0 < p < 100)
        if should and not (isinstance(r["refused"], str) and r["refused"].strip()):
            divergences.append({"where": f"the percentile {r['asked']}", "fieldwork": r["refused"], "reference": "a reason, in words"})
        elif should != bool(r["refused"]):
            divergences.append({"where": f"the percentile {r['asked']}", "fieldwork": r["refused"], "reference": "refused, with a reason" if should else "accepted"})
    if reached != set(classes):
        divergences.append({"where": "the refusals", "fieldwork": sorted(reached), "reference": sorted(classes)})
    return {
        "check": "87-descriptive-percentiles",
        "ranAt": datetime.now(timezone.utc).isoformat(),
        "environment": {"runtime": f"{platform.python_implementation()} {platform.python_version()} on {platform.system()} {platform.machine()}",
                        "isPyodide": sys.platform == "emscripten", "pandas": pd.__version__, "numpy": np.__version__},
        "fixture": {"id": fixture["fixtureId"], "sha256": digest, "application": fixture["application"], "operation": fixture["operation"]},
        "criterion": {"lag": "each record's lag equal to the days between its two dates, blank where no diagnosis arrived",
                      "counts": "n and not recorded equal to pandas' in each group and All",
                      "percentiles": f"within {REL} relative (absolute below 1) of numpy.percentile (linear) and pandas quantile; exactly those asked, in order, once, by name",
                      "refusals": "a reason for 0, 100, below 0, above 100 and not a number"},
        "cases": len(fixture["output"]["cases"]), "lagsCompared": counted["lags"],
        "percentilesCompared": counted["percentiles"], "refusalsCompared": counted["refusals"],
        "divergences": divergences,
        "notEstablished": ["That a lag's percentiles say when reports will be in: they describe the reports already in, and a lag still running is not among them.",
                           "Apply ruleset's own date difference: the lag here is the builder's, held to the dates by this check, not the ruleset step's.",
                           "Type 7 against the other eight definitions: it is the one Fieldwork states, and it is not the only defensible one.",
                           "Pyodide: this run is CPython unless the result says otherwise."],
        "agrees": not divergences,
    }


if __name__ == "__main__":
    result = run()
    RESULT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("check", "cases", "lagsCompared", "percentilesCompared", "refusalsCompared", "agrees")}))
    for d in result["divergences"]:
        print(d)
    sys.exit(0 if result["agrees"] else 1)
