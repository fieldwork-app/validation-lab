"""Check 84: Rate with a denominator, standardized by age, against pandas and scipy.

Two areas whose people differ in age have crude rates that differ for that reason alone. Rate 0.11.0 standardizes on a
stratum column, such as an age band, against a reference connected as a table: directly (each stratum's rate weighted
by the reference's people) or indirectly (the events observed over those the reference's rates expect). Fieldwork's
fepi-3 finding.

Neither scipy nor statsmodels standardizes rates, so the reference here is written from the methods as published, read
as the specification (the fixture's `declaredParameters.semantics`), with scipy supplying only the quantiles:

- **Direct.** y = sum of w_i x_i / n_i, w_i the reference's share of people in stratum i, x_i and n_i the events and
  people here. Fay and Feuer's gamma interval (Stat Med 1997;16:791-801; open copy not found): with v = sum of
  w_i^2 x_i / n_i^2 and wM the largest w_i / n_i, lower = Gamma^-1(alpha/2; shape y^2/v, scale v/y), 0 where y is 0;
  upper = Gamma^-1(1 - alpha/2; shape (y+wM)^2/(v+wM^2), scale (v+wM^2)/(y+wM)).
- **Indirect.** E = sum of n_i D_i / N_i, D_i and N_i the reference's events and people; the ratio O / E, O the events
  here. The exact Poisson interval on O: chi2(alpha/2; 2O)/2/E, 0 where O is 0, and chi2(1 - alpha/2; 2O + 2)/2/E; none
  where O is not whole.
- No figure where a stratum here is not in the reference, a record has no stratum, (direct) a reference stratum has no
  people here, or (indirect) nothing is expected. Over every group, the same from the strata summed across groups.

Half the scenarios are Western Cape DR-TB's records tested by age group and sex (McIntosh et al. 2018, CC0), as that
example's sixth workflow standardizes them; the rest are synthetic, made so that every rule is reached.

Criteria, fixed before running:

1. **The groups and their crude rates**: every group pandas finds is reported once, its crude rate within 1e-12
   relative of the summed events over the summed people.
2. **The reference**: for the Western Cape scenarios, each stratum's people equal pandas' sum over the records.
3. **Each standardized figure**, and the one over every group, within 1e-12 relative; none exactly where the rules
   give none, and then with a reason. Indirectly, the observed and expected counts within 1e-12 too.
4. **Each interval** within 1e-9 relative of the bounds above; none where the events are not whole (indirect), and
   then with a reason; no bounds where there is no figure.

What this cannot establish: that the reference suits the question, which the practitioner chooses; that the strata
are fine enough to remove the confounding; and Fay and Feuer's interval against an implementation other than the one
written here from the paper.
"""
import json
import math
import pathlib
import platform
import sys
from datetime import datetime, timezone

import pandas as pd
import scipy
from scipy.stats import chi2, gamma

from .fixtures import load_fixture

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "rate-standardized-001.json"
RESULT = HERE.parent / "results" / "check-84-rate-standardized.json"
REL, REL_INTERVAL = 1e-12, 1e-9


def close(a, b, rel=REL):
    return a is not None and b is not None and abs(a - b) <= rel * max(abs(b), 1e-300)


def figure(strata, unstratified, reference, method, multiplier, level, interval=True):
    """The standardized figure from the stated rules; a dict with value None where they give none."""
    alpha = 1 - level / 100
    known = {r["stratum"] for r in reference}
    if unstratified:
        return {"value": None}
    if set(strata) - known:
        return {"value": None}
    if method == "direct":
        total = sum(r["people"] for r in reference)
        if any(r["people"] > 0 and strata.get(r["stratum"], (0, 0))[1] <= 0 for r in reference):
            return {"value": None}
        terms = [(r["people"] / total, *strata[r["stratum"]]) for r in reference if r["people"] > 0]
        y = sum(w * x / n for w, x, n in terms)
        v = sum(w * w * x / (n * n) for w, x, n in terms)
        wm = max(w / n for w, x, n in terms)
        lower = 0.0 if y == 0 else gamma.ppf(alpha / 2, y * y / v, scale=v / y)
        upper = gamma.ppf(1 - alpha / 2, (y + wm) ** 2 / (v + wm * wm), scale=(v + wm * wm) / (y + wm))
        if not interval:
            return {"value": y * multiplier, "noBounds": True}
        return {"value": y * multiplier, "lower": lower * multiplier, "upper": upper * multiplier}
    rates = {r["stratum"]: (r["events"], r["people"]) for r in reference}
    if any(rates[s][1] == 0 and n > 0 for s, (x, n) in strata.items()):
        return {"value": None}
    expected = sum(n * rates[s][0] / rates[s][1] for s, (x, n) in strata.items() if n > 0)
    observed = sum(x for x, n in strata.values())
    if expected == 0:
        return {"value": None, "observed": observed}
    out = {"value": observed / expected, "observed": observed, "expected": expected}
    if not interval:
        out["noBounds"] = True
    elif observed == math.floor(observed):
        out["lower"] = 0.0 if observed == 0 else chi2.ppf(alpha / 2, 2 * observed) / 2 / expected
        out["upper"] = chi2.ppf(1 - alpha / 2, 2 * observed + 2) / 2 / expected
    else:
        out["noInterval"] = True
    return out


def compare(where, got, want, divergences, counted):
    counted["figures"] += 1
    if want["value"] is None:
        if got is None or got.get("value") is not None or not got.get("reason") or "lower" in got or "upper" in got:
            divergences.append({"where": where, "fieldwork": got, "reference": "no figure, with a reason and no bounds"})
        elif "observed" in want and not close(got.get("observed"), want["observed"]):
            divergences.append({"where": f"{where} · the events observed", "fieldwork": got, "reference": want})
        return
    same = got is not None and close(got.get("value"), want["value"])
    for key in ("observed", "expected"):
        if same and key in want:
            same = close(got.get(key), want[key])
    if same and want.get("noBounds"):
        same = "lower" not in got and "upper" not in got
    elif same and want.get("noInterval"):
        same = "lower" not in got and "upper" not in got and bool(got.get("intervalReason"))
    elif same:
        counted["intervals"] += 1
        same = close(got.get("lower"), want["lower"], REL_INTERVAL) if want["lower"] else got.get("lower") == 0
        same = same and close(got.get("upper"), want["upper"], REL_INTERVAL)
    if not same:
        divergences.append({"where": where, "fieldwork": got, "reference": want})


def scenario(s, level, divergences, counted):
    d, name = s["declared"], s["name"]
    frame = pd.DataFrame(s["records"])
    num, den, group, stratum = d["numeratorField"], d["denominatorField"], d["groupBy"], d["stratumField"]
    frame["_stratum"] = frame[stratum].fillna("").astype(str).str.strip()  # null is blank, as Fieldwork reads it
    frame["_blank"] = frame["_stratum"] == ""
    m, minimum, interval = d["multiplier"], d.get("minimumDenominator", 0), d.get("interval", False)
    reference = s["reference"]
    if name.startswith("Western Cape"):
        sums = frame.groupby("_stratum")[den].sum()
        if {r["stratum"]: r["people"] for r in reference} != {k: int(v) for k, v in sums.items()}:
            divergences.append({"where": f"{name} · the reference", "fieldwork": reference, "reference": sums.to_dict()})
    rows = {row["group"]: row for row in s["output"]["rows"]}
    groups = sorted(frame[group].astype(str).unique())
    if sorted(rows) != groups or len(s["output"]["rows"]) != len(groups):
        divergences.append({"where": f"{name} · the groups", "fieldwork": sorted(rows), "reference": groups})

    def strata_of(part):
        stratified = part[~part["_blank"]].groupby("_stratum")[[num, den]].sum()
        return ({k: (float(v[num]), float(v[den])) for k, v in stratified.iterrows()}, int(part["_blank"].sum()))

    for g, part in frame.groupby(frame[group].astype(str)):
        row = rows.get(g)
        if row is None:
            continue
        n, p = float(part[num].sum()), float(part[den].sum())
        if p < minimum:
            if row["rate"] is not None:
                divergences.append({"where": f"{name} · {g} · below the minimum", "fieldwork": row["rate"], "reference": None})
            compare(f"{name} · {g}", row["standardized"], {"value": None}, divergences, counted)
            continue
        if not close(row["rate"], n / p * m):
            divergences.append({"where": f"{name} · {g} · the crude rate", "fieldwork": row["rate"], "reference": n / p * m})
        compare(f"{name} · {g}", row["standardized"], figure(*strata_of(part), reference, d["standardize"], m, level, interval),
                divergences, counted)
    compare(f"{name} · every group", s["output"]["standardizedOverall"],
            figure(*strata_of(frame), reference, d["standardize"], m, level, interval), divergences, counted)


def run(fixture_path: pathlib.Path = FIXTURE) -> dict:
    fixture, digest = load_fixture(fixture_path)
    level = fixture["declaredParameters"]["intervalLevel"]
    divergences, counted = [], {"figures": 0, "intervals": 0}
    for s in fixture["output"]["scenarios"]:
        scenario(s, level, divergences, counted)
    return {
        "check": "84-rate-standardized",
        "ranAt": datetime.now(timezone.utc).isoformat(),
        "environment": {"runtime": f"{platform.python_implementation()} {platform.python_version()} on {platform.system()} {platform.machine()}",
                        "isPyodide": sys.platform == "emscripten", "pandas": pd.__version__, "scipy": scipy.__version__},
        "fixture": {"id": fixture["fixtureId"], "sha256": digest, "application": fixture["application"], "operation": fixture["operation"]},
        "criterion": {"groups": "every group pandas finds reported once, its crude rate within 1e-12 relative; none, and no standardized figure, below the minimum denominator",
                      "reference": "the Western Cape reference's people equal pandas' sums by stratum",
                      "figures": f"within {REL} relative, observed and expected too; none exactly where the rules give none, with a reason",
                      "intervals": f"within {REL_INTERVAL} relative of Fay and Feuer's gamma bounds (direct) and the exact Poisson bounds (indirect), written here from the methods; none where the events are not whole, with a reason; none at all without the interval"},
        "scenarios": len(fixture["output"]["scenarios"]),
        "figuresCompared": counted["figures"], "intervalsCompared": counted["intervals"],
        "divergences": divergences,
        "notEstablished": ["That the reference suits the question: the practitioner chooses it.",
                           "That the strata are fine enough to remove the confounding by age.",
                           "Fay and Feuer's interval against an implementation other than the one written here from the paper: neither scipy nor statsmodels has one.",
                           "Pyodide: this run is CPython unless the result says otherwise."],
        "agrees": not divergences,
    }


if __name__ == "__main__":
    result = run()
    RESULT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("check", "scenarios", "figuresCompared", "intervalsCompared", "agrees")}))
    for d in result["divergences"]:
        print(d)
    sys.exit(0 if result["agrees"] else 1)
