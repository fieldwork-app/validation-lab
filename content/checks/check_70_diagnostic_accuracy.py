"""Check 70: Two-by-two's measures of a test against its reference standard, against statsmodels, scipy and epiR.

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
  takes z = qnorm(0.975) = 1.959964..., recorded beside it;
- which method each denominator should take, by the rule declared in the fixture.

Criteria, fixed before running:

1. Each value within 1e-12 of a/(a+c) and the like; a denominator of 0 gives no value, and Fieldwork says why.
2. Each interval's method the one the rule names for its denominator.
3. Each exact bound within 1e-9 relative of statsmodels' and of scipy's. Each Wilson bound within 1e-9 relative of
   the formula at z = 1.96, and within 1e-6 absolute of statsmodels' at z = qnorm(0.975): THE KERNEL ROUNDS z TO 1.96
   (found by this check's first run, 2026-12-15), as the program its frequency tables are checked against does, so its
   Wilson bounds differ from R's and statsmodels' in the seventh decimal. Recorded for each Wilson bound as
   `zRounding`; whether the kernel should take the exact quantile is the practitioner's decision.
4. **Another opinion, where R is installed:** epiR's `epi.tests(method = "exact")` (Stevenson and others) for every
   measure Fieldwork gives an exact interval, each bound within 1e-6 relative. epiR gives exact intervals only, so a
   Wilson interval is not compared with it. A failure is recorded with R's own error; "not available" means only that
   R or epiR is not installed, as in the browser.

What this cannot establish: that the rows and columns were named the right way round, which is the practitioner's
declaration; whether the predictive values should be reported, which follows how people were enrolled and is the
practitioner's answer; a table with an empty group, which the two-by-two refuses before any measure is computed.

Design record: fieldwork TODO, 0.232 item 8.
"""
import json
import math
import os
import pathlib
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone

import scipy
import statsmodels
from scipy.stats import beta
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


def epir(table):
    """epiR's exact intervals for se, sp, pv.pos and pv.neg, or why there are none."""
    if sys.platform == "emscripten":
        return {"status": "not available", "reason": "the browser kernel has no R"}
    if not shutil.which("Rscript"):
        return {"status": "not available", "reason": "Rscript is not installed"}
    try:
        out = subprocess.run(["Rscript", str(HERE / "epir_tests.R")], input=",".join(str(table[k]) for k in "abcd"),
                             capture_output=True, text=True, timeout=120, env={**os.environ, "LANGUAGE": "en"})
    except subprocess.TimeoutExpired:
        return {"status": "failed", "reason": "epir_tests.R took longer than 120 s"}
    if out.returncode == 3:
        return {"status": "not available", "reason": out.stdout.strip()}
    if out.returncode != 0:
        err = [line.strip() for line in out.stderr.splitlines() if line.strip()]
        return {"status": "failed", "reason": " ".join(err[-3:]) or f"exit {out.returncode}"}
    words = out.stdout.split()
    vals = [None if w == "NA" else float(w) for w in words[:12]]
    names = ["sensitivity", "specificity", "positive predictive value", "negative predictive value"]
    return {"status": "answered", "epiR": words[12], "values": {n: vals[3 * i:3 * i + 3] for i, n in enumerate(names)}}


def run(fixture_path=FIXTURE):
    fixture, digest = load_fixture(fixture_path)
    exact_below = fixture["declaredParameters"]["exactBelow"]
    divergences, cases = [], []
    inputs = {t["name"]: t for t in fixture["input"]["tables"]}
    for table in fixture["output"]["tables"]:
        cells = inputs[table["name"]]
        opinion = epir(cells)
        figures = []
        for e in table["estimates"]:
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
            if opinion["status"] == "answered" and n < exact_below:
                theirs = opinion["values"][e["name"]]
                figure["epiR"] = theirs
                figure["agreesWithEpiR"] = all(near(g, t, 1e-6) for g, t in zip(got, theirs))
                ok = ok and figure["agreesWithEpiR"]
                figure["agrees"] = ok
            figures.append(figure)
            if not ok:
                divergences.append({"case": table["name"], "what": e["name"], "figure": figure})
        if opinion["status"] == "failed":
            divergences.append({"case": table["name"], "what": "epiR failed", "reason": opinion["reason"]})
        cases.append({"name": table["name"], "cells": cells, "figures": figures,
                      "epiR": {k: v for k, v in opinion.items() if k != "values"}})
    report = {"check": "70-diagnostic-accuracy", "fixture": {"id": fixture["fixtureId"], "sha256": digest, "application": fixture["application"],
                          "operation": fixture["operation"]},
              "release": fixture["operation"]["release"], "agrees": not divergences, "cases": cases,
              "divergences": divergences,
              "environment": {"python": platform.python_version(), "scipy": scipy.__version__, "statsmodels": statsmodels.__version__},
              "ranAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "notEstablished": ["That the rows and columns were named the right way round: the practitioner's declaration.",
                                 "Whether the predictive values should be reported: it follows how people were enrolled, the practitioner's answer.",
                                 "A table with an empty group, which the two-by-two refuses before any measure is computed.",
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
    for d in r["divergences"]:
        print(" ", d)
