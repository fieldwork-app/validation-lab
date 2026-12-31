"""Check 70: Two-by-two's measures of a test against its reference standard, against statsmodels and scipy.

Two-by-two 0.10.0, under Study design 0.9.0's diagnostic accuracy design (Fieldwork, 2026-12-15), reads the rows as
the test's result, positive then negative, and the columns as the reference standard's, present then absent. It
reports sensitivity a/(a+c), specificity d/(b+d), the positive predictive value a/(a+b) and the negative predictive
value d/(c+d), each with a 95% interval: exact (Clopper-Pearson) below a denominator of 300, the Wilson score from 300
— except where the numerator is the whole denominator, which from 300 is reported as 100% to 100% by the reference
program's convention and named as that. This check's first run (2026-12-15) found 300 of 300 reported as 100% to 100%
under the name "Wilson score", whose own lower bound there is 0.987357; the convention was then named in Fieldwork
rather than changed, and the last case here holds a table where all four measures meet it.

Here each is computed again from the fixture's four cells:

- the value, by the formula above;
- the exact interval from scipy's beta distribution (Clopper and Pearson, 1934), and by statsmodels'
  `proportion_confint(method="beta")`;
- the Wilson interval (Wilson, 1927), written here from the paper's formula, with no continuity correction, at
  z = 1.96, the value Fieldwork's kernel uses for 95%; and statsmodels' `proportion_confint(method="wilson")`, which
  takes the exact quantile, z = 1.959964..., recorded beside it;
- which method each denominator should take, by the rule declared in the fixture.

Criteria, fixed before running:

1. Each value within 1e-12 of a/(a+c) and the like; a denominator of 0 gives no value, and Fieldwork says why.
2. Each interval's method the one the rule names for its denominator.
3. Each exact bound within 1e-9 relative of statsmodels' and of scipy's. Each Wilson bound within 1e-9 relative of
   the formula at z = 1.96, and within 1e-6 absolute of statsmodels' at the exact quantile: THE KERNEL ROUNDS z TO 1.96
   (found by this check's first run, 2026-12-15), as the program its frequency tables are checked against does, so its
   Wilson bounds differ from statsmodels' in the seventh decimal. Recorded for each Wilson bound as
   `zRounding`; whether the kernel should take the exact quantile is the practitioner's decision.

THE LIKELIHOOD RATIOS (Two-by-two 0.21.0, 2026-12-30): the positive [a/(a+c)]/[b/(b+d)] and the negative
[c/(a+c)]/[d/(b+d)], each with the Katz log interval of a ratio of two proportions. Each is the risk ratio of the
table read down its columns, so statsmodels' `Table2x2` on [[a, c], [b, d]] (and [[c, a], [d, b]] for the negative)
computes it again, `riskratio` and `riskratio_confint(method="normal")`, its log-normal interval, at the exact
quantile; the fixture declares that Fieldwork uses the same one.

4. Each likelihood ratio within 1e-12 relative of statsmodels' and each bound within 1e-9 relative, its method "Katz
   log". Where the ratio's denominator proportion is 0, or a column is empty, Fieldwork gives no value and says why;
   where its numerator is 0, the value 0 and no interval, and says why.

What this cannot establish: that the rows and columns were named the right way round, which is the practitioner's
declaration; whether the predictive values should be reported, which follows how people were enrolled and is the
practitioner's answer; a table with an empty group, which the two-by-two refuses before any measure is computed.

Design record: fieldwork TODO, 0.232 item 8.
"""
import copy
import json
import math
import pathlib
import platform
import sys
from datetime import datetime, timezone

import numpy as np
import scipy
import statsmodels
from scipy.stats import beta
from statsmodels.stats.contingency_tables import Table2x2
from statsmodels.stats.proportion import proportion_confint

from .fixtures import load_fixture

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "diagnostic-accuracy-001.json"
RESULT = HERE.parent / "results" / "check-70-diagnostic-accuracy.json"
REL = 1e-9
# WHERE A MEASURE'S NUMERATOR IS ITS WHOLE DENOMINATOR, at or above 300, the kernel keeps the reference program's
# convention of 100% to 100% instead of Wilson's interval, and names it. Added to Fieldwork on 2026-12-16 after this
# check's first run found a 1.26-point difference reported as "Wilson score" (PR #60 review).
CONVENTION = "all observations (100% by convention)"
FORMULA = {"sensitivity": ("a", ("a", "c")), "specificity": ("d", ("b", "d")),
           "positive predictive value": ("a", ("a", "b")), "negative predictive value": ("d", ("c", "d"))}


def near(a, b, rel=REL):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= rel * max(1.0, abs(b))


def wilson(k, n, z):
    """Wilson (1927): the interval whose bounds are the proportions p at which |k/n - p| = z sqrt(p(1-p)/n)."""
    p, c = k / n, z * z / n
    mid = (p + c / 2) / (1 + c)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + c)
    return max(0.0, mid - half), min(1.0, mid + half)


def clopper_pearson(k, n, level=0.95):
    alpha = 1 - level
    lo = 0.0 if k == 0 else beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - alpha / 2, k + 1, n - k)
    return float(lo), float(hi)


LIKELIHOOD_RATIOS = {"positive likelihood ratio": ("a", "c", "b", "d"), "negative likelihood ratio": ("c", "a", "d", "b")}
KATZ = "Katz log"


def likelihood_ratio(e, cells):
    """One likelihood ratio against statsmodels' risk ratio of the table read down its columns."""
    w, x, y, z = (cells[k] for k in LIKELIHOOD_RATIOS[e["name"]])
    # The method is named on every likelihood ratio Fieldwork returns, with a value or without (PR #53 review).
    if w + x == 0 or y + z == 0 or y == 0:
        # No column to divide by, or a denominator proportion of 0: no finite value.
        ok = (e["value"] is None and e["lower"] is None and e["upper"] is None and bool(e["unavailable"])
              and e["method"] == KATZ)
        return {"name": e["name"], "method": e["method"], "expectedMethod": KATZ,
                "fieldwork": [e["value"], e["lower"], e["upper"]], "expected": "no value, and why", "agrees": ok}
    if w == 0:
        # A numerator of 0: the ratio is 0 and its log interval is undefined.
        ok = (e["value"] == 0 and e["lower"] is None and e["upper"] is None and bool(e["unavailable"])
              and e["method"] == KATZ)
        return {"name": e["name"], "method": e["method"], "expectedMethod": KATZ,
                "fieldwork": [e["value"], e["lower"], e["upper"]], "expected": "0, no interval, and why", "agrees": ok}
    # NO HALF ADDED TO THE CELLS: statsmodels adds 0.5 to every cell of a table with a zero unless told not to, and
    # Fieldwork adds nothing (the first run, 2026-12-30, disagreed on exactly the two tables with a zero cell).
    t = Table2x2(np.array([[w, x], [y, z]], dtype=float), shift_zeros=False)
    lo, hi = t.riskratio_confint(alpha=0.05, method="normal")
    want = [float(t.riskratio), float(lo), float(hi)]
    got = [e["value"], e["lower"], e["upper"]]
    ok = near(got[0], want[0], 1e-12) and near(got[1], want[1]) and near(got[2], want[2]) and e["method"] == KATZ
    return {"name": e["name"], "method": e["method"], "expectedMethod": KATZ, "fieldwork": got, "statsmodels": want, "agrees": ok}


# EVERY TABLE MUST CARRY EVERY MEASURE: a measure missing from the fixture was compared with nothing and passed
# (PR #53 review: deleting all 16 likelihood ratios still agreed). The fixture's tables are all read as people
# came, so the predictive values are expected too.
EXPECTED = set(FORMULA) | set(LIKELIHOOD_RATIOS)


def evaluate(fixture):
    """Every table's figures and the divergences, from a fixture already loaded."""
    exact_below = fixture["declaredParameters"]["exactBelow"]
    divergences, cases = [], []
    inputs = {t["name"]: t for t in fixture["input"]["tables"]}
    for table in fixture["output"]["tables"]:
        cells = inputs[table["name"]]
        figures = []
        names = [e["name"] for e in table["estimates"]]
        for name in sorted(EXPECTED - set(names)):
            divergences.append({"case": table["name"], "what": name, "expected": "the measure", "fieldwork": "missing"})
        for name in sorted({n for n in names if names.count(n) > 1} | (set(names) - EXPECTED)):
            divergences.append({"case": table["name"], "what": name, "expected": "once, by a known name",
                                "fieldwork": f"{names.count(name)} times"})
        for e in table["estimates"]:
            if e["name"] in LIKELIHOOD_RATIOS:
                figure = likelihood_ratio(e, cells)
                figures.append(figure)
                if not figure["agrees"]:
                    divergences.append({"case": table["name"], "what": e["name"], "figure": figure})
                continue
            of, over = FORMULA[e["name"]]
            k, n = cells[of], sum(cells[x] for x in over)
            if n == 0:
                ok = e["value"] is None and bool(e["unavailable"])
                figures.append({"name": e["name"], "denominator": 0, "agrees": ok})
                if not ok:
                    divergences.append({"case": table["name"], "what": e["name"], "fieldwork": e, "expected": "no value, and why"})
                continue
            whole = k == n
            method = ("exact (Clopper-Pearson)" if n < exact_below
                      else CONVENTION if whole else "Wilson score")
            sm = proportion_confint(k, n, alpha=0.05, method="beta" if n < exact_below else "wilson")
            got = [e["value"], e["lower"], e["upper"]]
            if n < exact_below:
                want = [k / n, float(sm[0]), float(sm[1])]
            elif whole:
                want = [1.0, 1.0, 1.0]
            else:
                want = [k / n, *wilson(k, n, 1.96)]
            ok = near(got[0], want[0], 1e-12) and near(got[1], want[1]) and near(got[2], want[2]) and e["method"] == method
            rounding, convention = None, None
            if n >= exact_below and whole:
                # WHAT THE CONVENTION COSTS, measured rather than assumed: Wilson's own lower bound at k = n.
                convention = {"wilson": list(wilson(k, n, 1.96)), "statsmodels": [float(sm[0]), float(sm[1])],
                              "reported": [got[1], got[2]], "lowerBoundGivenUp": 1.0 - wilson(k, n, 1.96)[0]}
            elif n >= exact_below:
                rounding = {"statsmodels": [float(sm[0]), float(sm[1])], "difference": [got[1] - float(sm[0]), got[2] - float(sm[1])]}
                ok = ok and all(abs(x) <= 1e-6 for x in rounding["difference"])
            if n < exact_below:
                ok = ok and all(near(g, w) for g, w in zip(got[1:], clopper_pearson(k, n)))
            figure = {"name": e["name"], "denominator": n, "method": e["method"], "expectedMethod": method,
                      "fieldwork": got, "independent": want, "agrees": ok, **({"zRounding": rounding} if rounding else {}),
                      **({"conventionInsteadOfWilson": convention} if convention else {})}
            figures.append(figure)
            if not ok:
                divergences.append({"case": table["name"], "what": e["name"], "figure": figure})
        cases.append({"name": table["name"], "cells": cells, "figures": figures})
    return cases, divergences


def probes(fixture):
    """Wrong answers planted in a copy of the fixture; each must be caught. True means caught."""
    def caught(change):
        planted = copy.deepcopy(fixture)
        change(planted["output"]["tables"])
        return bool(evaluate(planted)[1])

    def estimate(tables, table, name):
        return next(e for t in tables if t["name"] == table for e in t["estimates"] if e["name"] == name)

    def finite_bound(tables):
        estimate(tables, "moderate", "positive likelihood ratio")["upper"] *= 1 + 1e-6

    def wrong_method(tables):
        estimate(tables, "moderate", "positive likelihood ratio")["method"] = "Wald"

    def swapped(tables):
        for t in tables:
            if t["name"] == "moderate":
                p, n = (next(e for e in t["estimates"] if e["name"] == k) for k in LIKELIHOOD_RATIOS)
                for k in ("value", "lower", "upper"):
                    p[k], n[k] = n[k], p[k]

    def value_where_none(tables):
        for t in tables:
            for e in t["estimates"]:
                if e["name"] in LIKELIHOOD_RATIOS and e["value"] is None:
                    e["value"] = 1.0
                    return

    def interval_at_zero(tables):
        for t in tables:
            for e in t["estimates"]:
                if e["name"] in LIKELIHOOD_RATIOS and e["value"] == 0:
                    e["lower"], e["upper"] = 0.0, 0.5
                    return

    def half_added(tables):
        cells = {t["name"]: t for t in fixture["input"]["tables"]}["a zero false negative"]
        a, b, c, d = (cells[k] + 0.5 for k in "abcd")
        estimate(tables, "a zero false negative", "positive likelihood ratio")["value"] = (a / (a + c)) / (b / (b + d))

    def ratios_deleted(tables):
        for t in tables:
            t["estimates"] = [e for e in t["estimates"] if e["name"] not in LIKELIHOOD_RATIOS]

    def method_at_zero_cell(tables):
        for t in tables:
            for e in t["estimates"]:
                if e["name"] in LIKELIHOOD_RATIOS and e["value"] in (None, 0):
                    e["method"] = "WRONG"
                    return

    def measure_twice(tables):
        t = tables[0]
        t["estimates"].append(copy.deepcopy(t["estimates"][0]))

    return {"a bound off by one part in a million": caught(finite_bound),
            "the wrong method on a finite ratio": caught(wrong_method),
            "the two ratios swapped": caught(swapped),
            "a value where there is none": caught(value_where_none),
            "an interval at a ratio of 0": caught(interval_at_zero),
            "the half added to the cells": caught(half_added),
            "the likelihood ratios deleted": caught(ratios_deleted),
            "the wrong method at a zero cell": caught(method_at_zero_cell),
            "a measure given twice": caught(measure_twice)}


def run(fixture_path=FIXTURE):
    fixture, digest = load_fixture(fixture_path)
    cases, divergences = evaluate(fixture)
    planted = probes(fixture)
    report = {"check": "70-diagnostic-accuracy", "fixture": {"id": fixture["fixtureId"], "sha256": digest, "application": fixture["application"],
                          "operation": fixture["operation"]},
              "release": fixture["operation"]["release"], "agrees": not divergences and all(planted.values()),
              "cases": cases, "divergences": divergences, "probes": planted,
              "environment": {"python": platform.python_version(), "scipy": scipy.__version__, "statsmodels": statsmodels.__version__},
              "ranAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "notEstablished": ["That the rows and columns were named the right way round: the practitioner's declaration.",
                                 "Whether the predictive values should be reported: it follows how people were enrolled, the practitioner's answer.",
                                 "A table with an empty group, which the two-by-two refuses before any measure is computed.",
                                 "The likelihood ratios' intervals at 90% and 99%, which Fieldwork computes but this fixture "
                                 "holds at 95% only.",
                                 "A table read with the predictive values withheld (people not enrolled as they came): every "
                                 "table in this fixture carries all six measures, and the check expects all six.",
                                 "Whether 100% to 100% is the right interval where every observation is in the numerator: it is a "
                                 "convention taken from the reference program, and what it gives up against Wilson's interval is "
                                 "measured here (conventionInsteadOfWilson), not judged."]}
    if sys.platform != "emscripten":
        RESULT.parent.mkdir(parents=True, exist_ok=True)
        RESULT.write_text(json.dumps(report, indent=1) + "\n")
    return report


if __name__ == "__main__":
    r = run()
    print("agrees:", r["agrees"])
    print("planted errors caught:", r["probes"])
    for d in r["divergences"]:
        print(" ", d)
