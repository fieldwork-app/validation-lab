"""Check 83: Rate with a denominator, the proportion among the outcomes known, against pandas and statsmodels.

Mid-outbreak, deaths over every notified case count the still-ill as survivors, so a case fatality ratio falls while a
wave grows. Rate 0.10.0 takes a count of the cases whose outcome is not yet known and gives, beside the proportion over
every case, the proportion among the outcomes known: the numerator over the denominator less the unresolved. Fieldwork's
fepi-3 finding.

The rules Fieldwork states, read here as the specification (the fixture's `declaredParameters.semantics`):

- Within each group the unresolved are summed; one blank record makes the group's count blank, never zero.
- The known count is the denominator less the unresolved. No figure where the count is blank or negative, where the
  numerator exceeds the known count, or where the known count is 0. Each such group still has its rate.
- With the interval, 95%: exact (Clopper-Pearson) where the known count is below 300, Wilson score from 300.
- Over every group, the same from the sums, and none where any group's count is blank.
- A group below the minimum denominator has no rate and no such figure.

The counts are SYNTHETIC: none of Fieldwork's worked examples carries resolved outcomes. They are made so that every rule
above is reached.

Criteria, fixed before running:

1. **Each group's unresolved and known counts** equal pandas' sums exactly, blank where pandas' is.
2. **Each figure among the outcomes known**, and the overall, within 1e-12 relative; none exactly where the rules give none.
3. **Each interval** within 1e-9 of statsmodels' `proportion_confint`, on the proportion's scale: `beta` at 95% below
   300, `wilson` from 300 at the alpha whose quantile is z = 1.96, the z Fieldwork's kernel computes Wilson's interval at.

   **Changed after the first run, and why.** As first written, this criterion compared Wilson's interval at the exact
   quantile within 1e-6 on the rate's scale (per 100). Five intervals differed by about 7e-5 there, which is 7e-7 on
   the proportion's scale: the gap between z = 1.96 and z = 1.959964 that check 70 measured, multiplied by 100. The
   tolerance had been taken from check 70 on the wrong scale. Rather than widen it, the reference now uses the same z,
   so the comparison is tighter than before, not looser.
4. **The method named** is the one the known count calls for.

What this cannot establish: that the unresolved column counts what it says, which the practitioner declares; and which of
the two figures is nearer the final one, which no count can say while outcomes are pending.
"""
import json
import math
import pathlib
import platform
import sys
from datetime import datetime, timezone

import pandas as pd
import scipy
from scipy.stats import norm
import statsmodels
from statsmodels.stats.proportion import proportion_confint

from .fixtures import load_fixture

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "rate-unresolved-001.json"
RESULT = HERE.parent / "results" / "check-83-rate-unresolved.json"
REL, ABS_INTERVAL = 1e-12, 1e-9
# The alpha whose two-sided quantile is 1.96, the z Fieldwork's kernel computes Wilson's interval at.
ALPHA_196 = 2 * (1 - norm.cdf(1.96))


def close(a, b):
    return a is not None and b is not None and abs(a - b) <= REL * max(abs(b), 1e-300)


def expected(n, d, u, m, minimum, interval):
    """The figure among the outcomes known, from the stated rules; None where they give none."""
    if d == 0 or d < minimum:
        return "no rate"
    if u is None or u < 0:
        return {"unresolved": u, "known": None, "rate": None}
    known = d - u
    if n > known or known == 0:
        return {"unresolved": u, "known": None if n > known else known, "rate": None}
    figure = {"unresolved": u, "known": known, "rate": n / known * m}
    if interval:
        method = "beta" if known < 300 else "wilson"
        lower, upper = proportion_confint(n, known, alpha=0.05 if method == "beta" else ALPHA_196, method=method)
        figure.update(lower=lower * m, upper=upper * m,
                      method="exact (Clopper-Pearson)" if method == "beta" else "Wilson score")
    return figure


def compare(where, got, want, interval, divergences, counted):
    if want == "no rate":
        if got is not None:
            divergences.append({"where": where, "fieldwork": got, "reference": "no figure: below the minimum"})
        return
    counted["figures"] += 1
    same = got is not None and got["unresolved"] == want["unresolved"] and got["known"] == want["known"] and (
        (got["rate"] is None and want["rate"] is None) or close(got["rate"], want["rate"]))
    if same and interval and want["rate"] is not None:
        counted["intervals"] += 1
        m = counted["multiplier"]
        same = (abs(got["lower"] - want["lower"]) / m <= ABS_INTERVAL and abs(got["upper"] - want["upper"]) / m <= ABS_INTERVAL
                and got["intervalMethod"] == want["method"])
    if not same:
        divergences.append({"where": where, "fieldwork": got, "reference": want})


def scenario(name, records, out, declared, interval, divergences, counted):
    frame = pd.DataFrame(records)
    num, den, held, group = (declared["numeratorField"], declared["denominatorField"], declared["unresolvedField"],
                             declared["groupBy"])
    frame[held] = pd.to_numeric(frame[held].replace("", None))
    # min_count = the group's length: one blank makes the sum blank, as the rule says.
    sums = frame.groupby(group).agg(n=(num, "sum"), d=(den, "sum"), size=(held, "size"),
                                    u=(held, lambda s: s.sum() if s.notna().all() else None))
    m, minimum = declared["multiplier"], declared["minimumDenominator"]
    for row in out["rows"]:
        s = sums.loc[row["group"]]
        u = None if s["u"] is None or (isinstance(s["u"], float) and math.isnan(s["u"])) else float(s["u"])
        compare(f"{name} · {row['group']}", row["resolved"], expected(float(s["n"]), float(s["d"]), u, m, minimum, interval),
                interval, divergences, counted)
    total_u = None if sums["u"].isna().any() else float(sums["u"].sum())
    compare(f"{name} · every group", out["resolvedOverall"],
            expected(float(sums["n"].sum()), float(sums["d"].sum()), total_u, m, -1, interval), interval, divergences, counted)


def run(fixture_path: pathlib.Path = FIXTURE) -> dict:
    fixture, digest = load_fixture(fixture_path)
    declared, out, records = fixture["declaredParameters"], fixture["output"], fixture["input"]["records"]
    divergences, counted = [], {"figures": 0, "intervals": 0, "multiplier": declared["multiplier"]}
    scenario("without the interval", records, out["withoutInterval"], declared, False, divergences, counted)
    scenario("with the interval", records, out["withInterval"], declared, True, divergences, counted)
    left = out["withoutBlank"]["districtLeftOut"]
    scenario(f"without {left}", [r for r in records if r[declared["groupBy"]] != left], out["withoutBlank"], declared, True,
             divergences, counted)
    return {
        "check": "83-rate-unresolved",
        "ranAt": datetime.now(timezone.utc).isoformat(),
        "environment": {"runtime": f"{platform.python_implementation()} {platform.python_version()} on {platform.system()} {platform.machine()}",
                        "isPyodide": sys.platform == "emscripten", "pandas": pd.__version__, "scipy": scipy.__version__, "statsmodels": statsmodels.__version__},
        "fixture": {"id": fixture["fixtureId"], "sha256": digest, "application": fixture["application"], "operation": fixture["operation"]},
        "criterion": {"counts": "each group's unresolved and known counts equal pandas' sums, blank where pandas' is",
                      "figures": f"within {REL} relative; none exactly where the rules give none",
                      "intervals": f"within {ABS_INTERVAL} on the proportion's scale of statsmodels' proportion_confint (beta at 95% below 300, wilson at z = 1.96 from 300)",
                      "changedAfterFirstRun": "The first criterion compared Wilson at the exact quantile within 1e-6 on the per-100 scale; five intervals differed by about 7e-7 on the proportion's scale, the z gap check 70 measured. The reference now uses z = 1.96 and the tolerance is 1e-9 on the proportion's scale."},
        "figuresCompared": counted["figures"], "intervalsCompared": counted["intervals"],
        "divergences": divergences,
        "notEstablished": ["That the unresolved column counts what it says: the practitioner declares it.",
                           "Which of the two figures is nearer the final one: no count can say while outcomes are pending.",
                           "Anything on real outbreak data: the counts are synthetic."],
        "agrees": not divergences,
    }


if __name__ == "__main__":
    result = run()
    RESULT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("check", "figuresCompared", "intervalsCompared", "agrees")}))
    for d in result["divergences"]:
        print(d)
    sys.exit(0 if result["agrees"] else 1)
