"""Check 103: Two-by-two's exact odds ratio across strata against an exact computation written here.

Two-by-two 0.17.0 reports, with Stratify by, the conditional maximum likelihood estimate of the common odds ratio
over every stratum, with Fisher's exact interval (Fieldwork's TODO, 0.238 item 11). Given each stratum's margins, the
exposed cases in it follow a noncentral hypergeometric distribution, and their total over the strata follows the
convolution of those distributions. The estimate is the common odds ratio psi at which the total's expected value is
the total seen; the interval's ends are where each tail of that distribution, at the total seen, is half of one less
the level.

Fieldwork holds the convolution's coefficients as logarithms in doubles and leaves out, in each sum, the terms more
than 40 + ln(range) below its peak; it finds each root by 192 bisection steps on log psi. Written here, independently:

- **The coefficients as exact integers**: each stratum's comb(m1, x) comb(n0, n1 - x), convolved in Python's integers,
  with nothing left out and nothing rounded.
- **The distribution at a psi in decimal arithmetic** of 80 digits, from those integers.
- **Each root by Brent's method** (scipy's `brentq`) on log psi, to within scipy's least tolerance.

Criteria, fixed before running:

1. **The cells**: each stratum's four counted here from the fixture's rows equal Fieldwork's exactly.
2. **The estimate and both ends** within REL = 1e-9 relative of those computed here, at the level each case declares.
   At the lower boundary, where the exposed cases are as few as the margins allow, the estimate and its lower end are
   0 on both sides. At the upper boundary, where they are as many, the estimate and the upper end are infinite here,
   and Fieldwork reports neither, with a reason that says infinite; its lower end is finite and must agree as any other
   does. (Changed 2026-12-29, before this PR was merged: until then Fieldwork reported nothing there, the lower end
   included, and the practitioner decided it should report the lower end, as it does for a single table.) An infinite
   end elsewhere must be infinite on both sides.
3. **Eight wrong answers planted** in a copy of Fieldwork's are each caught: the estimate off by 1e-8, mid-P's lower end
   for Fisher's, a 90% lower end for a 95%, Mantel-Haenszel's estimate for the conditional MLE, a stratum's cell
   miscounted, the boundary of 0 written as a number, the upper boundary given an estimate, and the upper boundary's
   lower end dropped.

What this cannot establish: that the conditional MLE is the estimate to read, which is the practitioner's judgement
beside Mantel-Haenszel's; a misreading of the conditional likelihood that both sides share, since both are written
from the same definition (Breslow and Day, 1980, chapter 4); tables wider than the fixture's, where Python's exact
integers grow too slow to run here, so the cutoff is compared at ranges up to 3,980 only, about a minute (Fieldwork's
own kernel test compares it with every term taken up to 13,000).

Design record: fieldwork/TODO.md, 0.238 item 11.
"""
import copy
import json
import math
import pathlib
import platform
import sys
from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal, localcontext
from math import comb

import scipy
from scipy.optimize import brentq

from .fixtures import load_fixture

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "two-by-two-strata-exact-001.json"
RESULT = HERE.parent / "results" / "check-103-strata-exact.json"
REL = 1e-9
DIGITS = 80
# THE ROOT'S BRACKET, on log psi: an odds ratio from e^-40 to e^40. A root outside it is reported, not searched for.
BRACKET = 40.0


def near(a, b):
    if a is None or b is None:
        return a is None and b is None
    if math.isinf(a) or math.isinf(b):
        return a == b
    if b == 0.0:
        return a == 0.0
    return abs(a - b) <= REL * abs(b)


def cells_of(rows, d):
    """Each stratum's a, b, c, d, counted here from the rows."""
    cells = defaultdict(lambda: [0, 0, 0, 0])
    for row in rows:
        k = row["key"]
        s = str(k.get(d["stratumColumn"], "")).strip()
        e, o = k.get(d["exposureColumn"]), k.get(d["outcomeColumn"])
        if not s or e not in (d["exposed"], d["unexposed"]) or o not in (d["caseValue"], d["nonCaseValue"]):
            continue
        cells[s][(0 if e == d["exposed"] else 2) + (0 if o == d["caseValue"] else 1)] += row["value"]
    return {s: tuple(v) for s, v in cells.items()}


def coefficients(tables):
    """The convolution of every stratum's coefficients, as exact integers, and where the total seen falls in it."""
    poly, low, seen = [1], 0, 0
    for a, b, c, d in tables:
        m1, n0, n1 = a + c, b + d, a + b
        lo, hi = max(0, n1 - n0), min(n1, m1)
        stratum = [comb(m1, x) * comb(n0, n1 - x) for x in range(lo, hi + 1)]
        out = [0] * (len(poly) + len(stratum) - 1)
        for i, p in enumerate(poly):
            for j, q in enumerate(stratum):
                out[i + j] += p * q
        poly, low, seen = out, low + lo, seen + a
    return poly, seen - low


def weights_at(poly_d, log_psi):
    """Each coefficient times psi to its power, psi raised by one multiplication a term: at 80 digits the rounding over
    3,981 terms stays near 1e-76, far below the 1e-9 compared."""
    psi, p, out = Decimal(log_psi).exp(), Decimal(1), []
    for c in poly_d:
        out.append(c * p)
        p *= psi
    return out


def moments(poly_d, seen, log_psi):
    weights = weights_at(poly_d, log_psi)
    total = sum(weights)
    return (sum(k * w for k, w in enumerate(weights)) / total, sum(weights[: seen + 1]) / total,
            sum(weights[seen:]) / total)


def exact(tables, level):
    """The estimate and Fisher's ends at a level. The decimal precision is set for this computation only."""
    with localcontext() as ctx:
        ctx.prec = DIGITS
        poly, seen = coefficients(tables)
        poly_d, width = [Decimal(c) for c in poly], len(poly) - 1
        half = Decimal(str((1 - level) / 2))
        root = lambda f: math.exp(brentq(f, -BRACKET, BRACKET, xtol=1e-15, rtol=8.9e-16, maxiter=500))
        estimate = 0.0 if seen == 0 else math.inf if seen == width else root(lambda lp: float(moments(poly_d, seen, lp)[0] - seen))
        lower = 0.0 if seen == 0 else root(lambda lp: float(moments(poly_d, seen, lp)[2] - half))
        upper = math.inf if seen == width else root(lambda lp: float(moments(poly_d, seen, lp)[1] - half))
    return {"value": estimate, "lower": lower, "upper": upper, "width": width, "upperBoundary": seen == width}


def decode(v):
    """Fieldwork's JSON writes no infinity; a string of one is read as one."""
    return math.inf if v == "Infinity" else v


def compare(fixture_cases, inputs, independent):
    """Each case's cells and figures against those counted and computed here; the divergences found."""
    divergences, cases = [], []
    for case in fixture_cases:
        d, out = case["declared"], case["fieldwork"]
        cells = cells_of(inputs[case["name"]], d)
        theirs = {s["value"]: tuple(s["cells"]) for s in out["strata"]}
        if theirs != cells:
            divergences.append({"case": case["name"], "what": "strata cells", "fieldwork": out["strata"], "counted": cells})
        mine, est, figures = independent[case["name"]], out["estimate"], []
        # AT THE UPPER BOUNDARY the estimate and the upper end are infinite: Fieldwork reports neither, with a reason that
        # says so. The lower end is finite there and agrees as anywhere else.
        boundary = mine["upperBoundary"]
        for part in ("value", "lower", "upper"):
            fw = decode(est.get(part))
            if boundary and part != "lower":
                ok = fw is None and "infinite" in (est.get("unavailable") or "")
            else:
                ok = fw is not None and near(fw, mine[part])
            figures.append({"what": part, "fieldwork": est.get(part),
                            "independent": "Infinity" if math.isinf(mine[part]) else mine[part], "agrees": ok})
            if not ok:
                divergences.append({"case": case["name"], "what": part, "fieldwork": est.get(part), "independent": mine[part]})
        cases.append({"name": case["name"], "level": d["level"], "strata": mine["strata"], "width": mine["width"],
                      "figures": figures, "unavailable": est.get("unavailable")})
    return cases, divergences


def mid_p_lower(tables, level):
    """The lower end of the mid-P interval: the upper tail with half the observed total's weight."""
    with localcontext() as ctx:
        ctx.prec = DIGITS
        poly, seen = coefficients(tables)
        poly_d, half = [Decimal(c) for c in poly], Decimal(str((1 - level) / 2))

        def tail(lp):
            w = weights_at(poly_d, lp)
            return float((sum(w[seen + 1:]) + w[seen] / 2) / sum(w) - half)
        return math.exp(brentq(tail, -BRACKET, BRACKET, xtol=1e-15, rtol=8.9e-16, maxiter=500))


def mantel_haenszel(tables):
    return sum(a * d / (a + b + c + d) for a, b, c, d in tables) / sum(b * c / (a + b + c + d) for a, b, c, d in tables)


def probes(fixture, inputs, independent, tables_of):
    """Wrong answers planted in a copy of Fieldwork's, each of which the comparison must catch."""
    first = "two strata of (18, 6, 4, 20), the kernel's reference"
    boundary = "the exposed cases as few as the margins allow"
    upper_boundary = "the exposed cases as many as the margins allow"

    def at(c, name):
        return next(x for x in c if x["name"] == name)["fieldwork"]

    def estimate_off(c):
        at(c, first)["estimate"]["value"] *= 1 + 1e-8

    def mid_p_for_fisher(c):
        at(c, first)["estimate"]["lower"] = mid_p_lower(tables_of[first], 0.95)

    def ninety_for_ninety_five(c):
        at(c, first)["estimate"]["lower"] = exact(tables_of[first], 0.90)["lower"]

    def mantel_haenszel_for_mle(c):
        at(c, first)["estimate"]["value"] = mantel_haenszel(tables_of[first])

    def a_cell_miscounted(c):
        at(c, first)["strata"][0]["cells"][0] += 1

    def boundary_as_a_number(c):
        at(c, boundary)["estimate"]["value"] = 1e-6

    def upper_boundary_given_an_estimate(c):
        at(c, upper_boundary)["estimate"].update(value=1e6, unavailable=None)

    def upper_boundary_lower_end_dropped(c):
        at(c, upper_boundary)["estimate"]["lower"] = None

    out = {}
    for name, plant in [("the estimate off by 1e-8", estimate_off), ("mid-P's lower end for Fisher's", mid_p_for_fisher),
                        ("a 90% lower end for a 95%", ninety_for_ninety_five),
                        ("Mantel-Haenszel's estimate for the conditional MLE", mantel_haenszel_for_mle),
                        ("a stratum's cell miscounted", a_cell_miscounted), ("the boundary as a number", boundary_as_a_number),
                        ("the upper boundary given an estimate", upper_boundary_given_an_estimate),
                        ("the upper boundary's lower end dropped", upper_boundary_lower_end_dropped)]:
        planted = copy.deepcopy(fixture["output"]["cases"])
        plant(planted)
        out[name] = bool(compare(planted, inputs, independent)[1])
    return out


def run(fixture_path: pathlib.Path = FIXTURE) -> dict:
    fixture, digest = load_fixture(fixture_path)
    inputs, independent, tables_of = fixture["input"], {}, {}
    for case in fixture["output"]["cases"]:
        # THE STRATA IT READS: every stratum with someone in each group, as the Mantel-Haenszel figures do. A stratum
        # without a case or a non-case has one possible value, so it moves neither side.
        cells = cells_of(inputs[case["name"]], case["declared"])
        tables = [t for t in cells.values() if t[0] + t[1] and t[2] + t[3]]
        tables_of[case["name"]] = tables
        independent[case["name"]] = {**exact(tables, case["declared"]["level"] / 100), "strata": len(tables)}
    cases, divergences = compare(fixture["output"]["cases"], inputs, independent)
    planted = probes(fixture, inputs, independent, tables_of)
    return {
        "check": "103-strata-exact",
        "ranAt": datetime.now(timezone.utc).isoformat(),
        "environment": {"runtime": f"{platform.python_implementation()} {platform.python_version()} on {platform.system()} {platform.machine()}",
                        "isPyodide": sys.platform == "emscripten", "scipy": scipy.__version__},
        "fixture": {"id": fixture["fixtureId"], "sha256": digest, "application": fixture["application"], "operation": fixture["operation"]},
        "criterion": {"cells": "each stratum's cells, counted here, equal exactly",
                      "figures": f"the estimate and both ends within {REL} relative of exact integer coefficients, "
                                 f"{DIGITS}-digit decimal arithmetic and Brent's method; at the lower boundary 0 on both sides, "
                                 "at the upper boundary none from Fieldwork, with its reason"},
        "cases": cases,
        "divergences": divergences,
        "probes": planted,
        "notEstablished": [
            "That the conditional MLE is the estimate to read beside Mantel-Haenszel's: the practitioner's judgement.",
            "A misreading of the conditional likelihood shared by both sides, each written from the same definition "
            "(Breslow and Day, 1980, chapter 4).",
            "Ranges wider than 3,980: Python's exact integers take about a minute there, so Fieldwork's cutoff is compared "
            "here only at the fixture's widths.",
        ],
        "agrees": not divergences and all(planted.values()),
    }


if __name__ == "__main__":
    report = run()
    RESULT.write_text(json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print("AGREES" if report["agrees"] else "DIVERGES")
    for c in report["cases"]:
        print(f"  {c['name']:50} width {c['width']:5} {sum(f['agrees'] for f in c['figures'])}/{len(c['figures'])}")
    print("  probes caught", report["probes"])
    for d in report["divergences"][:10]:
        print("  DIVERGES", d)
    print(f"Wrote {RESULT.relative_to(HERE.parent.parent)}")
