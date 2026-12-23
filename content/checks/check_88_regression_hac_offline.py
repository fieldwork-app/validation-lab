"""Check 88: Regression, Poisson with absorbed strata and HAC errors, against statsmodels, with no fetch.

Check 33 holds Fieldwork's New York model to statsmodels: Poisson regression of daily counts with 840 strata absorbed
and Newey-West (HAC) errors at 14 lags. Its counts are not redistributable, so it fetches them from Zenodo at run time.
That check therefore never runs in the browser kernel, and an outage at Zenodo fails it (Fieldwork's `lab-6` finding).
This check runs the same estimator on rows that travel in the fixture, so it runs offline, in CPython and in Pyodide.

The rows are synthetic, made by Fieldwork's exporter with a fixed seed:

- 2,000 days;
- an exposure and the log rate both autocorrelated (AR(1)), so the HAC errors differ from the model-based ones;
- a temperature-like spline term, and a holiday-like 0/1;
- 200 strata of 10 consecutive days, one with no events;
- three rows missing a value.

The rules Fieldwork states, read here as the specification (the fixture's `declaredParameters.semantics`):

- Poisson regression of count on exposure, adjusted for a cubic B-spline of temp with 4 degrees of freedom (knots from
  the used rows) and holiday.
- One stratum per value of `stratum`, absorbed by the conditional Poisson likelihood; a stratum with no events is
  dropped.
- Rows in date order; a row missing any model column is left out.
- Model-based errors from the inverse information. HAC errors are Newey-West with Bartlett weights and the stated lags,
  without small-sample correction.

**Independent of Fieldwork's code.** statsmodels fits by its own IRLS, patsy builds the spline, and statsmodels computes
the HAC covariance. The strata are fitted here as fixed effects, one indicator each. That gives the same slopes as the
conditional likelihood Fieldwork uses, by a different route.

Criteria, fixed before running (check 33's, for the same estimator):

1. **Rows**: the same number used and left out, and the same strata used and dropped.
2. **Coefficients** within 1e-6 relative, for every reported term.
3. **Standard errors** within 1e-6 relative: model-based against statsmodels' inverse information, and HAC against
   statsmodels' Newey-West at the case's lags, without correction.

**Amended after the first run, 2026-12-23, and recorded as such.** The first run disagreed on every HAC standard error,
by 5e-5 to 4e-4 relative, while the coefficients and the model-based errors agreed. Fieldwork keeps a dropped stratum's
rows in the date order with a score of 0, as in the fit with one indicator per stratum, where those rows stay and
their fitted values go to zero. statsmodels' HAC fit has the rows removed, so the days either side become neighbours.
Reproduced to 3e-10 by placing zeros. Fieldwork's declaration now states the rule. The reference now takes the
Newey-West sum with statsmodels' own `S_hac_simple`, over the scores so placed. A control holds that sum, with the gaps
closed, to statsmodels' own HAC fit within 1e-10. A first control, built on the IRLS covariance in place of
statsmodels' inverse Hessian, missed it by 1e-7; the reference now uses statsmodels' own pieces. The tolerance was not
changed.
4. **Each ratio and its bounds** within 1e-6 relative of exp(b) and exp(b -/+ z se) at the case's level, from
   statsmodels' estimate and standard error. Added after review: a criterion added, none changed.
5. **Every term reported and no other**: the exposure and holiday; the spline's columns and the strata are not reported.
"""
import json
import math
import pathlib
import platform
import sys
from datetime import datetime, timezone
from statistics import NormalDist

import numpy as np
import pandas as pd
import patsy
import statsmodels
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import S_hac_simple

from .fixtures import load_fixture

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "regression-hac-synthetic-001.json"
RESULT = HERE.parent / "results" / "check-88-regression-hac-offline.json"
REL = 1e-6
FIT = {"tol": 1e-12, "maxiter": 200}


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-300)


def frame_of(fixture):
    params = fixture["declaredParameters"]["params"]
    frame = pd.DataFrame(fixture["input"]["rows"]).replace("", np.nan)
    columns = [params["outcome"], params["exposure"]["column"], *[a["column"] for a in params["adjust"]]]
    for c in columns:
        frame[c] = pd.to_numeric(frame[c])
    return frame.sort_values(params["order"], kind="stable").reset_index(drop=True), columns


def reference(fixture):
    """statsmodels' fit, model-based and at each case's lags, with the rows and strata it used."""
    params = fixture["declaredParameters"]["params"]
    frame, columns = frame_of(fixture)
    used = frame.dropna(subset=[*columns, params["strata"]]).copy()
    totals = used.groupby(params["strata"])[params["outcome"]].transform("sum")
    dropped = int(used.loc[totals == 0, params["strata"]].nunique())
    fitted_rows = used[totals > 0].reset_index(drop=True)
    spline_term = next(a for a in params["adjust"] if a["as"] == "spline")
    # The degrees of freedom as declared, 4 where none is, as Fieldwork reads them (`term.df ?? 4`).
    spline, df = spline_term["column"], int(spline_term.get("df", 4))
    numeric = [params["exposure"]["column"], *[a["column"] for a in params["adjust"] if a["as"] == "numeric"]]
    # The spline's knots come from every used row, as Fieldwork's do, not only from the strata with events.
    basis = patsy.dmatrix(f"bs({spline}, df={df}) - 1", used, return_type="dataframe")
    knots_from = patsy.build_design_matrices([basis.design_info], fitted_rows, return_type="dataframe")[0]
    design = pd.concat([fitted_rows[numeric], knots_from,
                        pd.get_dummies(fitted_rows[params["strata"]], prefix="s", dtype=float)], axis=1)
    model = sm.GLM(fitted_rows[params["outcome"]], design, family=sm.families.Poisson())
    plain = model.fit(**FIT)
    # THE DROPPED STRATUM KEEPS ITS PLACE (the declaration): its rows stay in the date order with a score of 0, as in
    # the fit with indicators, where its fitted values go to zero. statsmodels' own HAC fit has those rows removed, so
    # the rows either side become neighbours; the sum is therefore statsmodels' S_hac_simple over the scores placed
    # among every used row, with the bread statsmodels' HAC uses: the inverse of its Hessian at the estimate.
    scores = model.score_obs(plain.params.to_numpy())
    placed = np.zeros((len(used), scores.shape[1]))
    placed[(totals > 0).to_numpy()] = scores
    bread = np.linalg.inv(model.hessian(plain.params.to_numpy()))
    names = list(plain.params.index)
    hac, control = {}, {}
    for case in fixture["output"]["cases"]:
        lag = case["hacLag"]
        if lag is None or lag in hac:
            continue
        V = bread @ S_hac_simple(placed, nlags=lag) @ bread
        hac[lag] = pd.Series(np.sqrt(np.diag(V)), index=names)
        # CONTROL: the same arithmetic with the gaps closed must be statsmodels' own HAC fit, or the arithmetic is wrong.
        own = model.fit(cov_type="HAC", cov_kwds={"maxlags": lag, "use_correction": False}, **FIT).bse
        closed = np.sqrt(np.diag(bread @ S_hac_simple(scores, nlags=lag) @ bread))
        control[lag] = float(np.max(np.abs(closed - own.to_numpy()) / own.to_numpy()))
    counts = {"used": int(len(used)), "leftOut": int(len(frame) - len(used)),
              "strataUsed": int(fitted_rows[params["strata"]].nunique()), "strataDropped": dropped}
    return plain, hac, control, counts, numeric


def run(fixture_path: pathlib.Path = FIXTURE) -> dict:
    fixture, digest = load_fixture(fixture_path)
    plain, hac_se, control, counts, numeric = reference(fixture)
    divergences, compared = [], {"coefficients": 0, "standardErrors": 0, "intervals": 0}
    for lag, worst in control.items():
        if worst >= 1e-10:
            divergences.append({"where": f"the reference's own control at {lag} lags", "fieldwork": None, "reference": worst})
    for case in fixture["output"]["cases"]:
        where = case["note"]
        # Fieldwork's `errors` is its own description ("HAC (Newey-West, 14 lags)"), so the kind is read from it as
        # check 33 reads it, and the lags from the case.
        hac = str(case["errors"]).startswith("HAC")
        if hac != (case["hacLag"] is not None) or (hac and f"{case['hacLag']} lag" not in case["errors"]):
            divergences.append({"where": f"{where} · the errors", "fieldwork": case["errors"], "reference": f"HAC at {case['hacLag']} lags" if case["hacLag"] else "model-based"})
            continue
        se_of = hac_se[case["hacLag"]] if hac else plain.bse
        for stat, got, want in (("rows used", case["rows"]["used"], counts["used"]),
                                ("rows left out", case["rows"]["leftOut"], counts["leftOut"]),
                                ("strata used", case["strata"]["used"], counts["strataUsed"]),
                                ("strata dropped", case["strata"]["dropped"], counts["strataDropped"])):
            if got != want:
                divergences.append({"where": f"{where} · {stat}", "fieldwork": got, "reference": want})
        reported = [e["column"] for e in case["estimates"]]
        if sorted(reported) != sorted(numeric) or len(set(reported)) != len(reported):
            divergences.append({"where": f"{where} · the terms reported", "fieldwork": reported, "reference": numeric})
        for e in case["estimates"]:
            if e["column"] not in plain.params:
                continue
            compared["coefficients"] += 1
            compared["standardErrors"] += 1
            b, se = float(plain.params[e["column"]]), float(se_of[e["column"]])
            if not (math.isfinite(e["coefficient"]) and rel(e["coefficient"], b) < REL):
                divergences.append({"where": f"{where} · {e['term']} · coefficient", "fieldwork": e["coefficient"], "reference": b})
            if not (math.isfinite(e["se"]) and rel(e["se"], se) < REL):
                divergences.append({"where": f"{where} · {e['term']} · standard error", "fieldwork": e["se"], "reference": se})
            # THE RATIO AND ITS INTERVAL, from statsmodels' estimate and standard error: exp(b), and exp(b -/+ z se) at the
            # case's level, Wald on the coefficient's scale.
            z = NormalDist().inv_cdf(1 - (1 - case["level"] / 100) / 2)
            compared["intervals"] += 1
            for stat, want in (("ratio", math.exp(b)), ("lower", math.exp(b - z * se)), ("upper", math.exp(b + z * se))):
                if not (e.get(stat) is not None and math.isfinite(e[stat]) and rel(e[stat], want) < REL):
                    divergences.append({"where": f"{where} · {e['term']} · {stat}", "fieldwork": e.get(stat), "reference": want})
    return {
        "check": "88-regression-hac-offline",
        "ranAt": datetime.now(timezone.utc).isoformat(),
        "environment": {"runtime": f"{platform.python_implementation()} {platform.python_version()} on {platform.system()} {platform.machine()}",
                        "isPyodide": sys.platform == "emscripten", "pandas": pd.__version__, "numpy": np.__version__,
                        "statsmodels": statsmodels.__version__, "patsy": patsy.__version__},
        "fixture": {"id": fixture["fixtureId"], "sha256": digest, "application": fixture["application"], "operation": fixture["operation"]},
        "criterion": {"rows": "the same rows used and left out, the same strata used and dropped",
                      "coefficients": f"within {REL} relative of statsmodels' Poisson GLM with one indicator per stratum",
                      "standardErrors": f"within {REL} relative: model-based against the inverse information, HAC against statsmodels' Newey-West sum at the case's lags without correction, the dropped stratum's rows in place at 0",
                      "intervals": f"the ratio exp(b) and its bounds exp(b -/+ z se) at the case's level within {REL} relative, from statsmodels' b and se",
                      "terms": "the exposure and holiday, each once; no spline column or stratum"},
        "cases": len(fixture["output"]["cases"]), "coefficientsCompared": compared["coefficients"],
        "standardErrorsCompared": compared["standardErrors"], "intervalsCompared": compared["intervals"],
        "referenceControl": {"maxRelativeDifference": control, "note": "the reference's Newey-West, with the gaps closed, against statsmodels' own HAC fit"},
        "divergences": divergences,
        "notEstablished": ["That HAC errors at any lag are right for these data: the lag is the analyst's choice, and 14 is New York's.",
                           "Check 33's figures on the New York data: this check holds the estimator, not that dataset.",
                           "The spline's own coefficients and the strata's: they are not reported, so not compared.",
                           "Which rule for a dropped stratum is right: both are defensible, and this check holds Fieldwork to the rule it states.",
                           "That synthetic rows reach every condition real counts would: they were made to reach the rules stated.",
                           "Pyodide: this run is CPython unless the result says otherwise."],
        "agrees": not divergences,
    }


if __name__ == "__main__":
    result = run()
    RESULT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("check", "cases", "coefficientsCompared", "standardErrorsCompared", "intervalsCompared", "agrees")}))
    for d in result["divergences"]:
        print(d)
    sys.exit(0 if result["agrees"] else 1)
