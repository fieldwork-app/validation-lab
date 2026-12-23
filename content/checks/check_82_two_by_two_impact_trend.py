"""Check 82: Two-by-two's impact measures and its chi-square for trend, against statsmodels and the formulas' papers.

Two-by-two 0.11.0 (Fieldwork `fepi-2`) reports what a contrast means for the cases, and grades a scored exposure. Here
the cells are counted again from the fixture's rows, and every figure recomputed:

- **The ratio the fractions are read from**: statsmodels' `Table2x2`, the risk ratio with its log interval (Katz) under
  a declared cohort design, the odds ratio with its log interval (Woolf) under a declared case-control design.
- **The share of cases exposed**, a / (a + c); the **attributable fraction among the exposed**, (R - 1) / R, its bounds
  the ratio's carried through; the **population attributable fraction**, a/(a+c) x (R - 1) / R (Miettinen 1974, the
  case-based form, which holds for a cohort's risk ratio and a case-control study's odds ratio alike), its bounds from
  ln(1 - PAF) and its standard error as check 85 fits them in statsmodels (Two-by-two 0.11.0 gives them; this check was
  written before, and its re-run of 2026-12-23 found its reference still without them); and, where R is
  below 1, the **prevented fraction among the exposed**, 1 - R, its bounds 1 - U and 1 - L. Written here from the
  formulas, not from Fieldwork's code.
- **The chi-square for trend**: statsmodels' `Table.test_ordinal_association`, the linear-by-linear test with the
  level's score as the row score and case 1, non-case 0 as the column score; its z squared. And Mantel's (1963) extension
  written here: (T1 - m1 T2 / N)^2 over m1 m0 (N T3 - T2^2) / (N^2 (N - 1)), T1 = sum of cases x score, T2 = sum of
  subjects x score, T3 = sum of subjects x score^2. Its p from scipy's chi-square on one degree of freedom.
- **Each level's odds ratio** against the lowest-scored level: a_k d_0 / (b_k c_0), written here.

Criteria, fixed before running:

1. **The cells**, and each level's cases and non-cases, counted here equal Fieldwork's exactly.
2. **Each ratio, bound, fraction, statistic and p** within 1e-9 relative of the reference (absolute below 1).
3. **Which fractions are reported**: the attributable pair where R > 1, the prevented fraction where R < 1, none at 1.

What this cannot establish: that a fraction means anything causal, which rests on the design and on confounding no table
shows; a misreading of Miettinen shared by both sides, which take the formula from the same paper; the population
fraction's interval independently of check 85, whose reference this check borrows; that a level's score is the right one, which is the
practitioner's; anything about matched data, which the trend here reads unmatched.

Design record: fieldwork/docs/audits/field_epidemiology_audit.md, fepi-2
"""
import json
import math
import pathlib
import platform
import sys
from datetime import datetime, timezone

import numpy as np
import scipy
import statsmodels
from scipy.stats import chi2
from statsmodels.stats.contingency_tables import Table, Table2x2

from scipy.stats import norm

from .check_85_two_by_two_paf_screening import log_one_minus_paf
from .fixtures import load_fixture

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "two-by-two-impact-001.json"
RESULT = HERE.parent / "results" / "check-82-two-by-two-impact-trend.json"
REL = 1e-9


def near(a, b):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= REL * max(1.0, abs(b))


def rows_of(fixture, case):
    """The input rows the case reads: a worked example's line list, or a table written in the fixture."""
    source = case["source"]
    for key, name in (("oswego", "oswego-church-supper"), ("endometrial", "los-angeles-endometrial"),
                      ("measles", "sierra-leone-measles")):
        if name in source:
            return fixture["input"][key]
    return fixture["input"][case["name"]] if case["name"] in fixture["input"] else fixture["input"]["the kernel's reference rows"]


def count(rows, request, exposure, outcome):
    """A cell: rows that agree, in a line list; the one row's count, in a table of counts."""
    e, o = request["exposureColumn"], request["outcomeColumn"]
    hits = [r for r in rows if str(r["key"].get(e, "")) == exposure and str(r["key"].get(o, "")) == outcome]
    if request.get("rowsAreSubjects"):
        return len(hits)
    assert len(hits) == 1, f"{exposure} {outcome}: {len(hits)} rows"
    return hits[0]["value"]


def impact_case(fixture, c):
    figures = []

    def add(what, a, b, agrees):
        figures.append({"what": what, "fieldwork": a, "reference": b, "agrees": bool(agrees)})

    req, f = c["declared"], c["fieldwork"]
    rows = rows_of(fixture, c)
    a = count(rows, req, req["exposed"], req["caseValue"])
    b = count(rows, req, req["exposed"], req["nonCaseValue"])
    cc = count(rows, req, req["unexposed"], req["caseValue"])
    d = count(rows, req, req["unexposed"], req["nonCaseValue"])
    add("the four cells", f["cells"], [a, b, cc, d], f["cells"] == [a, b, cc, d])
    share = a / (a + cc)
    add("cases exposed, a/(a+c)", f["casesExposed"], share, near(f["casesExposed"], share))
    # No half added to a zero cell, which Fieldwork refuses (PR #24's review), and the level the step declares.
    t = Table2x2(np.array([[a, b], [cc, d]], dtype=float), shift_zeros=False)
    alpha = 1 - req.get("level", 95) / 100
    if c["design"] == "case-control":
        name, R = "odds ratio", t.oddsratio
        L, U = t.oddsratio_confint(alpha=alpha, method="normal")
    else:
        name, R = "risk ratio", t.riskratio
        L, U = t.riskratio_confint(alpha=alpha, method="normal")
    ratio = f["ratio"]
    add(f"the {name}", ratio["value"], R, near(ratio["value"], R))
    add(f"the {name}'s bounds", [ratio["lower"], ratio["upper"]], [L, U], near(ratio["lower"], L) and near(ratio["upper"], U))
    expected = {}
    if c["design"] is None:
        # No design declared: the share alone, no fraction, and the reason said.
        add("no design: a reason given", bool(f.get("unavailable")), True, bool(f.get("unavailable")))
    elif R > 1:
        af = lambda r: (r - 1) / r
        expected["attributable fraction among the exposed"] = (af(R), af(L), af(U))
        centre, se = log_one_minus_paf([a, b, cc, d], c["design"])
        z = norm.ppf(1 - alpha / 2)
        expected["population attributable fraction"] = (share * af(R), 1 - math.exp(centre + z * se),
                                                         1 - math.exp(centre - z * se))
    elif R < 1:
        expected["prevented fraction among the exposed (vaccine effectiveness where the exposure is vaccination)"] = (1 - R, 1 - U, 1 - L)
    given = {m["name"]: m for m in f["measures"]}
    add("the fractions reported", sorted(given), sorted(expected), sorted(given) == sorted(expected))
    for key, (v, lo, hi) in expected.items():
        m = given.get(key)
        if not m:
            continue
        add(key, [m["value"], m["lower"], m["upper"]], [v, lo, hi],
            near(m["value"], v) and near(m["lower"], lo) and near(m["upper"], hi))
    return {"name": c["name"], "kind": "impact", "design": c["design"], "cells": [a, b, cc, d], "ratio": {name: R},
            "casesExposed": share, "fractions": {k: v[0] for k, v in expected.items()}, "figures": figures,
            "agrees": all(x["agrees"] for x in figures)}


def mantel_extension(levels):
    """Mantel (1963): the extended Mantel-Haenszel chi-square for linear trend, variance with N - 1."""
    t1 = sum(cs * s for s, cs, _ in levels)
    t2 = sum((cs + ns) * s for s, cs, ns in levels)
    t3 = sum((cs + ns) * s * s for s, cs, ns in levels)
    m1 = sum(cs for _, cs, _ in levels)
    m0 = sum(ns for _, _, ns in levels)
    n = m1 + m0
    variance = m1 * m0 * (n * t3 - t2 * t2) / (n * n * (n - 1))
    return (t1 - m1 * t2 / n) ** 2 / variance


def trend_case(fixture, c):
    figures = []

    def add(what, a, b, agrees):
        figures.append({"what": what, "fieldwork": a, "reference": b, "agrees": bool(agrees)})

    req, f = c["declared"], c["fieldwork"]
    rows = rows_of(fixture, c)
    scores = sorted(req["trendScores"], key=lambda x: x["score"])
    levels = [(s["score"], count(rows, req, s["value"], req["caseValue"]), count(rows, req, s["value"], req["nonCaseValue"]))
              for s in scores]
    given = [(l["score"], l["cases"], l["nonCases"]) for l in f["levels"]]
    add("each level's score, cases and non-cases, in order of score", given, levels, given == levels)
    s0, a0, b0 = levels[0]
    # (a_k b_0) / (b_k a_0): none where a divisor is 0; a level with no cases has an odds ratio of 0 (PR #24's review).
    ors = [None if a0 == 0 or b0 == 0 or ns == 0 else (cs * b0) / (ns * a0) for _, cs, ns in levels]
    add("each level's odds ratio against the lowest", [l["oddsRatio"] for l in f["levels"]], ors,
        all(near(x, y) for x, y in zip([l["oddsRatio"] for l in f["levels"]], ors)))
    table = np.array([[cs, ns] for _, cs, ns in levels], dtype=float)
    # No half added to a zero cell here either: with it, a level of no cases moved the statistic (44.25 to 43.66).
    lbl = Table(table, shift_zeros=False).test_ordinal_association(row_scores=np.array([s for s, _, _ in levels], dtype=float),
                                                col_scores=np.array([1.0, 0.0]))
    by_statsmodels = float(lbl.zscore) ** 2
    by_mantel = mantel_extension(levels)
    add("chi-square for trend, statsmodels' linear-by-linear z squared", f["chiSquare"], by_statsmodels,
        near(f["chiSquare"], by_statsmodels))
    add("chi-square for trend, Mantel's formula written here", f["chiSquare"], by_mantel, near(f["chiSquare"], by_mantel))
    p = float(chi2.sf(by_mantel, 1))
    add("its p on one degree of freedom", f["p"], p, near(f["p"], p))
    add("statsmodels' two-sided p, the same test", f["p"], float(lbl.pvalue), near(f["p"], float(lbl.pvalue)))
    return {"name": c["name"], "kind": "trend", "levels": [list(l) for l in levels], "chiSquare": by_mantel, "p": p,
            "figures": figures, "agrees": all(x["agrees"] for x in figures)}


def run(fixture_path: pathlib.Path = FIXTURE) -> dict:
    fixture, digest = load_fixture(fixture_path)
    cases = []
    for c in fixture["output"]["cases"]:
        cases.append(impact_case(fixture, c) if c["kind"] == "impact" else trend_case(fixture, c))
    if not cases:
        cases.append({"name": "the cases", "figures": [{"what": "cases in the fixture", "fieldwork": 0,
                      "reference": "at least 1", "agrees": False}], "agrees": False})
    return {
        "check": "82-two-by-two-impact-trend",
        "ranAt": datetime.now(timezone.utc).isoformat(),
        "environment": {"runtime": f"{platform.python_implementation()} {platform.python_version()} on {platform.system()} {platform.machine()}",
                        "isPyodide": sys.platform == "emscripten", "statsmodels": statsmodels.__version__,
                        "scipy": scipy.__version__, "numpy": np.__version__},
        "fixture": {"id": fixture["fixtureId"], "sha256": digest, "application": fixture["application"],
                    "operation": fixture["operation"]},
        "criterion": {"cells": "every cell and level count equal, counted again from the fixture's rows",
                      "figures": f"every ratio, bound, fraction, chi-square and p within {REL} relative (absolute below 1)",
                      "reported": "the attributable pair where R > 1, the prevented fraction where R < 1, none at 1"},
        "cases": cases,
        "agrees": bool(cases) and all(c["agrees"] for c in cases),
        "notEstablished": [
            "That a fraction means anything causal: it rests on the design and on confounding no table shows.",
            "A misreading of Miettinen (1974) shared by both sides, which take the formula from the same paper.",
            "The population attributable fraction's interval independently of check 85, whose reference this check borrows.",
            "That a level's score is the right one, which is the practitioner's.",
            "Anything about matched data: the endometrial trend here reads the 126 subjects unmatched.",
            "A level whose reference has a zero cell. No case here has one.",
            "Pyodide: this run is CPython unless the result says otherwise.",
        ],
    }


if __name__ == "__main__":
    report = run()
    RESULT.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("AGREES" if report["agrees"] else "DIVERGES")
    for c in report["cases"]:
        bad = [f for f in c["figures"] if not f["agrees"]]
        print(f"  {c['name'][:64]:64} {len(c['figures']) - len(bad)}/{len(c['figures'])}")
        for f in bad[:10]:
            print("    DIVERGES", f)
    print(f"Wrote {RESULT.relative_to(HERE.parent.parent)}")
