"""Check 85: Two-by-two table, the population fraction's interval and the screening method, against statsmodels.

A population attributable fraction says how much of an outbreak an exposure accounts for; without an interval a reader
cannot tell 77% from noise. And where only cases are at hand, with the population's vaccine coverage from elsewhere,
Farrington's screening method gives vaccine effectiveness. Two-by-two 0.11.0 adds both (Fieldwork's fepi-3 finding).
Check 82 was exported before either was built and does not cover them.

The rules Fieldwork states, read here as the specification (the fixture's `declaredParameters.semantics`):

- The population attributable fraction, a/(a+c) * (R-1)/R where R > 1 (Miettinen 1974), R the risk ratio a cohort
  reports or the odds ratio a case-control study reports. Its interval by the delta method on ln(1 - PAF):
  case-control, 1 - PAF = (c/m1)/(d/m0), the unexposed shares of cases and non-cases, each binomial; cohort,
  1 - PAF = (c/m1)(N/n0), the exposed and unexposed groups binomial, their sizes fixed.
- The screening method (Farrington 1993), where a coverage is typed and the design is not diagnostic accuracy:
  VE = 1 - [PCV/(1 - PCV)][(1 - PPV)/PPV], PCV = a/(a+c), with Wald's interval on logit PCV, PPV taken as known.
  100% with no interval where no case is vaccinated; none, with the reason, where no case is unvaccinated, there are no
  cases, or the coverage is not above 0 and below 100.

NOT FROM FIELDWORK'S FORMULAS. No Python library gives the PAF's interval, so the reference fits each sampling model in
statsmodels and carries its own covariance through:

- **Case-control:** a binomial GLM with a log link on the unexposed among cases and among non-cases, with a case
  indicator. Its coefficient *is* ln(1 - PAF), and statsmodels gives the standard error.
- **Cohort:** a binomial GLM with a log link on the cases among the exposed and the unexposed. ln(1 - PAF) is a function
  of its two coefficients, ln N - ln(n1 e^b1 + n0); its gradient is taken by complex-step differentiation, which is exact
  to rounding, and the variance is the gradient through statsmodels' covariance.
- **Screening:** a binomial GLM with a logit link on the vaccinated among the cases, intercept only, with logit(PPV) as
  an offset: Farrington's model with one stratum. VE = 1 - exp(b), its interval from statsmodels' `conf_int`.

Criteria, fixed before running:

1. **The cells** of each table equal those counted here from the fixture's rows (line lists) or written (tables).
2. **The fraction** within 1e-12 relative (absolute where below 1) of Miettinen's formula with statsmodels' `Table2x2` ratio; present exactly
   where the design is declared and the ratio is above 1.
3. **Its bounds** within 1e-9 relative (absolute where below 1) of the GLM reference above, with no statement that
   none is available. Each measure given once.
4. **The screening method** within 1e-12 relative, its bounds within 1e-9 of the offset GLM; present exactly where the
   rules give one, with no statement that none is available; 100% with no bounds and a reason where no case is vaccinated; otherwise none, with a reason.
"""

import contextlib
import json
import warnings
import math
import pathlib
import platform
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import scipy
import statsmodels
import statsmodels.api as sm
from scipy.stats import norm
from statsmodels.stats.contingency_tables import Table2x2

from .fixtures import load_fixture

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "two-by-two-paf-screening-001.json"
RESULT = HERE.parent / "results" / "check-85-two-by-two-paf-screening.json"
REL, REL_INTERVAL = 1e-12, 1e-9
# THE FITS CONVERGED TO ROUNDING. At statsmodels' default (1e-8) the screening fit's standard error was 0.24999976 for
# 0.25, which moved bounds by about 1e-7: the reference's fault, found on the first run.
TOL = 1e-14
PAF = "population attributable fraction"
SCREENING = "vaccine effectiveness, screening method"


def close(a, b, rel=REL):
    if a is None or b is None:
        return False
    return abs(a - b) <= rel * max(abs(b), 1.0) if abs(b) < 1 else abs(a - b) <= rel * abs(b)


def cells_of(case, inputs):
    if case["input"] is None or isinstance(case["input"], list):
        return case["input"]
    d = case["declared"]
    frame = pd.DataFrame([r["key"] for r in inputs[case["input"]]])
    e, o = frame[d["exposureColumn"]], frame[d["outcomeColumn"]]
    count = lambda ev, ov: int(((e == ev) & (o == ov)).sum())
    return [count(d["exposed"], d["caseValue"]), count(d["exposed"], d["nonCaseValue"]),
            count(d["unexposed"], d["caseValue"]), count(d["unexposed"], d["nonCaseValue"])]


def ratio_of(cells, design):
    """statsmodels' ratio, or None where it is not finite and positive."""
    a, b, c, d = cells
    if design == "cohort":
        if a + b == 0 or c + d == 0 or c == 0:
            return None
        value = Table2x2(np.array([[a, b], [c, d]]), shift_zeros=False).riskratio
    else:
        if b == 0 or c == 0:
            return None
        value = Table2x2(np.array([[a, b], [c, d]]), shift_zeros=False).oddsratio
    return value if math.isfinite(value) and value > 0 else None


@contextlib.contextmanager
def quiet_fits():
    """A saturated GLM has no residual degrees of freedom, and statsmodels warns as it estimates a scale the binomial
    fixes at 1; a log link at a share of 1 warns of its domain. Neither changes a coefficient or its covariance. Quieted
    around each fit only, so check 82, which borrows these fits, is quiet too, and a later cell or check in the same
    kernel still sees its warnings."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", module="statsmodels")
        warnings.filterwarnings("ignore", message="The Log link function")
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        yield


def fitted(endog, exog, family, **options):
    """The GLM built and fitted inside quiet_fits: statsmodels warns of the log link's domain as the model is built."""
    with quiet_fits():
        return sm.GLM(endog, exog, family=family, **options).fit(tol=TOL, maxiter=500)


def log_one_minus_paf(cells, design):
    """ln(1 - PAF) and its standard error, from statsmodels' fit of the design's sampling model."""
    a, b, c, d = cells
    if design == "case-control":
        # The unexposed among cases (c of m1) and among non-cases (d of m0); log p = b0 + b1 * case.
        endog = np.array([[c, a], [d, b]], dtype=float)
        exog = np.array([[1.0, 1.0], [1.0, 0.0]])
        fit = fitted(endog, exog, sm.families.Binomial(link=sm.families.links.Log()))
        return fit.params[1], math.sqrt(fit.cov_params()[1, 1])
    # Cohort: the cases among the exposed (a of n1) and the unexposed (c of n0); log p = b0 + b1 * exposed.
    n1, n0 = a + b, c + d
    endog = np.array([[a, b], [c, d]], dtype=float)
    exog = np.array([[1.0, 1.0], [1.0, 0.0]])
    fit = fitted(endog, exog, sm.families.Binomial(link=sm.families.links.Log()))
    g = lambda beta: np.log(n1 + n0) + beta[0] - np.log(n1 * np.exp(beta[0] + beta[1]) + n0 * np.exp(beta[0]))
    h = 1e-30
    grad = np.array([(g(fit.params + 1j * h * np.eye(2)[k])).imag / h for k in range(2)])
    return float(g(fit.params)), math.sqrt(float(grad @ fit.cov_params() @ grad))


def screening(cells, coverage, level):
    a, _, c, _ = cells
    if not (0 < coverage < 100) or a + c == 0 or c == 0:
        return {"none": True}
    if a == 0:
        return {"value": 1.0, "noBounds": True}
    ppv = coverage / 100
    offset = math.log(ppv / (1 - ppv))
    fit = fitted(np.array([[a, c]], dtype=float), np.ones((1, 1)), sm.families.Binomial(),
                 offset=np.array([offset]))
    lo, hi = fit.conf_int(alpha=1 - level / 100)[0]
    return {"value": 1 - math.exp(fit.params[0]), "lower": 1 - math.exp(hi), "upper": 1 - math.exp(lo)}


def check_case(case, inputs, divergences, counted):
    name, d, fw = case["name"], case["declared"], case["fieldwork"]
    cells = cells_of(case, inputs)
    if fw["cells"] != cells:
        divergences.append({"where": f"{name} · the cells", "fieldwork": fw["cells"], "reference": cells})
        return
    measures = {m["name"]: m for m in fw["measures"]}
    if len(measures) != len(fw["measures"]):
        divergences.append({"where": f"{name} · the measures", "fieldwork": [m["name"] for m in fw["measures"]], "reference": "each measure once"})
    level, design = d["level"], case["design"]
    z = norm.ppf(1 - (1 - level / 100) / 2)

    # THE POPULATION FRACTION.
    a, b, c, dd = cells
    R = ratio_of(cells, design) if design in ("cohort", "case-control") else None
    got = measures.get(PAF)
    if R is None or R <= 1:
        if got is not None:
            divergences.append({"where": f"{name} · {PAF}", "fieldwork": got, "reference": "none: no ratio above 1 under a declared design"})
    else:
        counted["fractions"] += 1
        want = a / (a + c) * (R - 1) / R
        centre, se = log_one_minus_paf(cells, design)
        lower, upper = 1 - math.exp(centre + z * se), 1 - math.exp(centre - z * se)
        if not close(1 - math.exp(centre), want, 1e-9):
            divergences.append({"where": f"{name} · the model's centre", "fieldwork": 1 - math.exp(centre), "reference": want})
        if got is None or not close(got["value"], want):
            divergences.append({"where": f"{name} · {PAF}", "fieldwork": got, "reference": want})
        else:
            counted["intervals"] += 1
            if got.get("intervalUnavailable") or not (close(got["lower"], lower, REL_INTERVAL) and close(got["upper"], upper, REL_INTERVAL)):
                divergences.append({"where": f"{name} · {PAF} · the bounds", "fieldwork": [got["lower"], got["upper"]], "reference": [lower, upper]})

    # THE SCREENING METHOD.
    coverage = d.get("populationCoverage")
    got = measures.get(SCREENING)
    if coverage is None or design == "diagnostic-accuracy":
        if got is not None or fw.get("screeningUnavailable"):
            divergences.append({"where": f"{name} · screening", "fieldwork": got, "reference": "not computed"})
        return
    counted["screenings"] += 1
    want = screening(cells, coverage, level)
    if want.get("none"):
        if got is not None or not fw.get("screeningUnavailable"):
            divergences.append({"where": f"{name} · screening", "fieldwork": got, "reference": "none, with a reason"})
    elif want.get("noBounds"):
        if got is None or got["value"] != 1 or got["lower"] is not None or got["upper"] is not None or not got.get("intervalUnavailable"):
            divergences.append({"where": f"{name} · screening", "fieldwork": got, "reference": "100%, no bounds, a reason"})
    else:
        counted["intervals"] += 1
        same = got is not None and close(got["value"], want["value"])
        same = same and close(got["lower"], want["lower"], REL_INTERVAL) and close(got["upper"], want["upper"], REL_INTERVAL)
        same = same and not got.get("intervalUnavailable") and not fw.get("screeningUnavailable")
        if not same:
            divergences.append({"where": f"{name} · screening", "fieldwork": got, "reference": want})


def run(fixture_path: pathlib.Path = FIXTURE) -> dict:
    fixture, digest = load_fixture(fixture_path)
    divergences, counted = [], {"fractions": 0, "screenings": 0, "intervals": 0}
    for case in fixture["output"]["cases"]:
        check_case(case, fixture["input"], divergences, counted)
    return {
        "check": "85-two-by-two-paf-screening",
        "ranAt": datetime.now(timezone.utc).isoformat(),
        "environment": {"runtime": f"{platform.python_implementation()} {platform.python_version()} on {platform.system()} {platform.machine()}",
                        "isPyodide": sys.platform == "emscripten", "pandas": pd.__version__, "scipy": scipy.__version__,
                        "statsmodels": statsmodels.__version__},
        "fixture": {"id": fixture["fixtureId"], "sha256": digest, "application": fixture["application"], "operation": fixture["operation"]},
        "criterion": {"cells": "equal to those counted here from the fixture's rows, or written",
                      "fraction": f"within {REL} relative (absolute below 1) of Miettinen's formula on statsmodels' Table2x2 ratio; present exactly where a declared design reports a ratio above 1",
                      "fractionInterval": f"within {REL_INTERVAL} relative (absolute below 1) of the bounds from statsmodels' binomial log-link GLM of the design's sampling model",
                      "screening": f"within {REL} relative, bounds within {REL_INTERVAL} (each absolute below 1) of statsmodels' logit GLM with logit(coverage) as offset; 100% with no bounds and a reason where no case is vaccinated; otherwise none, with a reason"},
        "cases": len(fixture["output"]["cases"]),
        "fractionsCompared": counted["fractions"], "screeningsCompared": counted["screenings"], "intervalsCompared": counted["intervals"],
        "divergences": divergences,
        "notEstablished": ["That the exposure caused the cases: the fraction reads the ratio as a cause, which the design licenses and the data do not prove.",
                           "The cohort interval's sampling: it holds the exposed and unexposed group sizes fixed, two independent binomials; a cross-sectional study, where the share exposed is itself sampled, has a different variance (Walter 1975; Greenland and Drescher 1993).",
                           "The interval's coverage: both the delta method and Wald's interval are approximate, and neither is checked here against simulation.",
                           "That the typed coverage is right: the screening interval takes it as known, so a coverage measured with error makes the true interval wider.",
                           "Fieldwork's branch for a cell divided by being 0: a finite ratio above 1 already needs every such cell to be non-zero, so no table reaches it.",
                           "Pyodide: this run is CPython unless the result says otherwise."],
        "agrees": not divergences,
    }


if __name__ == "__main__":
    result = run()
    RESULT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("check", "cases", "fractionsCompared", "screeningsCompared", "intervalsCompared", "agrees")}))
    for d in result["divergences"]:
        print(d)
    sys.exit(0 if result["agrees"] else 1)
