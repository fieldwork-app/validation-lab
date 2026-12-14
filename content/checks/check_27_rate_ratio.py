"""Check 27: Fieldwork Rate ratio with an interval against statsmodels.

A ratio of two rates and a 95% interval, over John Snow's 1855 figures: deaths among houses
supplied by two water companies, and deaths among the people of sub-districts grouped by the
supply their published table declares.

**Why this widget and why now.** It is the epidemiological claim the South London example is
built to make -- an epidemiologist reading that figure will check the ratio against their own
calculation before they trust anything else on the screen -- and it carried no independent
evidence at all. Every number in it rested on this project's own tests.

**Genuinely independent.** `statsmodels.stats.rates.confint_poisson_2indep` is a separate
implementation by separate authors of the same estimator, and the estimator matters here: a rate
ratio is NOT a risk ratio. Fieldwork states `ln(RR) ± z·sqrt(1/a + 1/b)`, which is the Poisson
interval over event counts; a risk ratio over the same table uses
`sqrt(1/a - 1/n1 + 1/b - 1/n2)` and gives different bounds. Comparing against the wrong one would
have produced a confident disagreement about nothing. `method='wald-log'` is the one Fieldwork
declares. The `score` method (W2A) is carried as a third opinion: a different statistic with its
variance estimated under the null rather than from the observed rates, so the distance between
the two is what the declared choice costs. `exact-cond` was wanted for that role and statsmodels
documents it as NOT YET implemented, which is recorded here rather than worked around -- a
hand-rolled exact interval would have been this author's arithmetic checking this author's
arithmetic.

Criteria, fixed before running:

1. **The ratio** to within 1e-9. It is one division and there is nothing to approximate.
2. **Both interval bounds** to within 1e-6 of statsmodels at `wald-log`.
3. **The z quantile Fieldwork used**, read back from each of its bounds as
   `|ln(bound) - ln(ratio)| / sqrt(1/a + 1/b)` over its own counts, within 1e-9 relative of
   `scipy.stats.norm.ppf` at the declared level. Until 2026-12-13 this compared scipy with the
   literal 1.9600, which tests scipy, not Fieldwork (audit lab-checks-hardening, hardening-4).
4. **Dimensionlessness**: the rate's multiplier must not reach the ratio. Recomputed from raw
   counts here, so a multiplier leaking in would show as disagreement.
5. **The score interval** is reported beside the declared one, never asserted equal.
6. **The counts**, where the fixture holds the input tables: each group's events and units at
   risk summed here from the table's rows for the comparison's request, equal to Fieldwork's
   exactly, and the groups left out named alike. The ratio and its interval are then worked out
   from the counts summed here, not from Fieldwork's. Until 2026-12-13 they came from Fieldwork's
   output, so a wrong sum in Fieldwork was compared with itself (hardening-4). The retired
   widget's fixture, rate-ratio-snow-001, holds no input tables: its counts are still
   Fieldwork's, and the result says so.

What this cannot establish: **that the comparison is fair.** The two companies' customers were
not randomised and no interval speaks to confounding; Snow's own argument rests on the
intermixing of supplies within the same streets, which is a fact about the setting. Nor that the
log-normal interval is adequate at small counts -- 18 events in the Lambeth-only group is where
`exact-cond` is reported for exactly that reason.

Design record: fieldwork/docs/experiments/139-a-rate-ratio-with-an-interval.md
"""
import json
import math
import pathlib
import platform
import sys
from datetime import datetime, timezone

import scipy
import statsmodels
from scipy.stats import norm
from statsmodels.stats.rates import confint_poisson_2indep

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "rate-ratio-snow-001.json"
RESULT = HERE.parent / "results" / "check-27-rate-ratio.json"
# FROM 2026-11-05 THE RATE RATIO IS THE TWO-BY-TWO'S. Fieldwork retired its Rate ratio widget into the two-by-two,
# which reads a table as events and units at risk (Fieldwork experiment 161, step 6). The same four comparisons, made
# by that widget from tables the South London workflows produce, are checked by the same criteria. The first fixture
# stays: it is the record of what the retired widget was checked against.
TWO_BY_TWO_FIXTURE = HERE.parent / "fixtures" / "two-by-two-rates-snow-001.json"
TWO_BY_TWO_RESULT = HERE.parent / "results" / "check-27-two-by-two-rates.json"

RATIO_TOL = 1e-9
BOUND_TOL = 1e-6
Z_TOL = 1e-9


def counts_from(tables: dict, request: dict) -> tuple[dict, list[str]]:
    """Each group's events and units at risk, summed from the input table the request reads, and the groups left
    out. The table is the one whose keys hold the request's exposure and outcome columns."""
    exposure, outcome = request["exposureColumn"], request["outcomeColumn"]
    table = next(t for t in tables.values() if exposure in t["keys"] and outcome in t["keys"])
    sums = {(g, m): 0 for g in (request["exposed"], request["unexposed"])
            for m in (request["caseValue"], request["unitsAtRiskValue"])}
    left_out = set()
    for row in table["rows"]:
        group, measure = row["key"][exposure], row["key"][outcome]
        if (group, measure) in sums:
            sums[(group, measure)] += row["value"]
        elif group not in (request["exposed"], request["unexposed"]):
            left_out.add(group)
    return ({"comparedEvents": sums[(request["exposed"], request["caseValue"])],
             "comparedUnits": sums[(request["exposed"], request["unitsAtRiskValue"])],
             "referenceEvents": sums[(request["unexposed"], request["caseValue"])],
             "referenceUnits": sums[(request["unexposed"], request["unitsAtRiskValue"])]}, sorted(left_out))


def z_used(c: dict) -> list[float]:
    """The z quantile Fieldwork's own bounds imply, over its own counts: one per bound."""
    se = math.sqrt(1 / c["compared"]["events"] + 1 / c["reference"]["events"])
    # SIGNED, as check 30 keeps them: bounds the wrong way round give a negative z here, not the same one.
    return [math.log(c["ratio"] / c["lower"]) / se, math.log(c["upper"] / c["ratio"]) / se]


def run(fixture_path: pathlib.Path = FIXTURE) -> dict:
    """The report, so a notebook and a headless run read the same numbers."""
    text = fixture_path.read_text(encoding="utf-8")
    fixture = json.loads(text)
    import hashlib

    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()

    comparisons = []
    divergences = []
    has_input = "input" in fixture
    z_rows = []
    for c in fixture["output"]["comparisons"]:
        fieldwork_counts = {"comparedEvents": c["compared"]["events"], "comparedUnits": c["compared"]["unitsAtRisk"],
                            "referenceEvents": c["reference"]["events"], "referenceUnits": c["reference"]["unitsAtRisk"]}
        if has_input:
            counts, left_out = counts_from(fixture["input"], c["request"])
            counts_agree = counts == fieldwork_counts and left_out == sorted(c.get("strataLeftOut", []))
            if not counts_agree:
                divergences.append({"note": c["note"], "what": "counts",
                                    "fieldwork": [fieldwork_counts, c.get("strataLeftOut")], "summed": [counts, left_out]})
        else:
            counts, left_out, counts_agree = fieldwork_counts, None, None
        a, na = counts["comparedEvents"], counts["comparedUnits"]
        b, nb = counts["referenceEvents"], counts["referenceUnits"]

        # Recomputed from the raw counts, never from Fieldwork's rates: a multiplier that leaked
        # into the ratio would show up here as disagreement rather than being reproduced.
        ratio = (a / na) / (b / nb)
        f = float  # statsmodels returns numpy scalars; record plain numbers.
        lo, hi = (f(v) for v in confint_poisson_2indep(a, na, b, nb, method="wald-log", alpha=0.05))
        score_lo, score_hi = (f(v) for v in confint_poisson_2indep(a, na, b, nb, method="score", alpha=0.05))

        agrees = bool(
            abs(ratio - c["ratio"]) <= RATIO_TOL
            and abs(lo - c["lower"]) <= BOUND_TOL
            and abs(hi - c["upper"]) <= BOUND_TOL
        )
        if not agrees:
            divergences.append(
                {
                    "note": c["note"],
                    "fieldwork": [c["ratio"], c["lower"], c["upper"]],
                    "statsmodels": [ratio, lo, hi],
                }
            )
        comparisons.append(
            {
                "note": c["note"],
                "denominatorUnit": c["denominatorUnit"],
                "counts": {"from": "summed here from the fixture's input" if has_input
                           else "Fieldwork's output: this fixture holds no input tables",
                           "fieldwork": fieldwork_counts, "used": counts, "leftOut": left_out, "agrees": counts_agree},
                "fieldwork": {"ratio": c["ratio"], "lower": c["lower"], "upper": c["upper"]},
                "statsmodels": {"ratio": ratio, "lower": lo, "upper": hi},
                "scoreMethod": {"lower": score_lo, "upper": score_hi},
                # What choosing wald-log costs against a score interval, per bound.
                "methodDifference": {
                    "lower": abs(lo - score_lo) / score_lo,
                    "upper": abs(hi - score_hi) / score_hi,
                },
                "agrees": agrees,
            }
        )

    for c in fixture["output"]["comparisons"]:
        z = float(norm.ppf(1 - (1 - c["level"] / 100) / 2))
        used = z_used(c)
        ok = all(abs(u - z) <= Z_TOL * z for u in used)
        z_rows.append({"note": c["note"], "fieldwork": used, "scipy": z, "agrees": ok})
        if not ok:
            divergences.append({"note": c["note"], "what": "z", "fieldwork": used, "scipy": z})
    z_agrees = all(r["agrees"] for r in z_rows)

    result = {
        "check": "27-rate-ratio",
        "ranAt": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "runtime": f"CPython {platform.python_version()} on {platform.system()} {platform.machine()}",
            "isPyodide": sys.platform == "emscripten",
            "statsmodels": statsmodels.__version__,
            "scipy": scipy.__version__,
        },
        "fixture": {"id": fixture.get("id") or fixture.get("fixtureId"), "sha256": digest,
                    "application": fixture["application"], "operation": fixture["operation"]},
        "criterion": {
            "ratio": f"within {RATIO_TOL} of statsmodels",
            "bounds": f"within {BOUND_TOL} of confint_poisson_2indep(method='wald-log')",
            "z": f"the z each of Fieldwork's bounds implies, over its own counts, within {Z_TOL} relative of "
                 "scipy.stats.norm.ppf at the declared level",
            "counts": "where the fixture holds input tables: summed here from the rows for each request, equal "
                      "exactly, and the same groups left out",
        },
        "countsFrom": "summed here from the fixture's input" if has_input
                      else "Fieldwork's output: this fixture holds no input tables, so a wrong sum cannot be seen",
        "zQuantile": {"perComparison": z_rows, "agrees": z_agrees},
        "comparisons": comparisons,
        "divergences": divergences,
        "notEstablished": [
            "That the comparison is fair: no interval speaks to confounding, and these customers "
            "were not randomised.",
            "That the log-normal interval is adequate at small counts. The Lambeth-only group has "
            "18 events; a score interval is reported beside it rather than asserted equal. An "
            "exact conditional interval would be the better comparison and statsmodels documents "
            "that method as not yet implemented.",
            *([] if has_input else ["That Fieldwork summed the counts right: this fixture holds no input tables, so "
                                    "the counts are Fieldwork's own. The two-by-two's fixture holds them."]),
            "What the right denominator is. Houses and people give different ratios over the same "
            "outbreak, and choosing between them is the practitioner's.",
        ],
        "agrees": bool(not divergences),
    }
    return result


def main() -> int:
    """Both fixtures by default; `--two-by-two` for the current widget's alone."""
    pairs = [(TWO_BY_TWO_FIXTURE, TWO_BY_TWO_RESULT)] if "--two-by-two" in sys.argv[1:] \
        else [(FIXTURE, RESULT), (TWO_BY_TWO_FIXTURE, TWO_BY_TWO_RESULT)]
    status = 0
    for fixture_path, result_path in pairs:
        print(f"-- {fixture_path.name}")
        status |= report(fixture_path, result_path)
    return status


def report(fixture_path: pathlib.Path, result_path: pathlib.Path) -> int:
    result = run(fixture_path)
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    comparisons = result["comparisons"]
    for c in comparisons:
        print(f"{'OK ' if c['agrees'] else 'DIFF'} {c['fieldwork']['ratio']:.4f} "
              f"[{c['fieldwork']['lower']:.4f}, {c['fieldwork']['upper']:.4f}]  "
              f"score [{c['scoreMethod']['lower']:.4f}, {c['scoreMethod']['upper']:.4f}]  "
              f"{c['note']}")
    for z in result["zQuantile"]["perComparison"]:
        print(f"z: fieldwork {z['fieldwork'][0]!r} and {z['fieldwork'][1]!r}, scipy {z['scipy']!r}, agrees {z['agrees']}")
    print("counts:", result["countsFrom"], [c["counts"]["agrees"] for c in comparisons])
    for d in result["divergences"]:
        print("  DIVERGES", d)
    print("AGREES" if result["agrees"] else "DIVERGES")
    return 0 if result["agrees"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
