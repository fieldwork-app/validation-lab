"""Check 64: Regression's linear family against statsmodels OLS.

Regression 0.11.0 fits a measured outcome by linear regression: a Gaussian model with identity link, by the same IRLS
the logistic and Poisson models use, which converges at once to ordinary least squares. It reports each term's
difference with an interval and p on Student's t, and can give back each row with its fitted value and residual.

The rules Fieldwork states, read here as the specification:

- The residual variance is RSS / (n - p); each coefficient's interval is plus or minus t on n - p degrees of freedom
  times its standard error, and p is two-sided on the same t.
- The log-likelihood is -n/2 (log(2 pi RSS / n) + 1).
- A categorical term against its first value in sorted order; a spline as a cubic B-spline basis, bs(z, df = 4).
- A row missing any column the model reads is left out and has no fitted value.
- Every term is reported, the intercept and a spline's basis columns aside, and the model's columns are all counted.

How each figure is recomputed, by other authors: statsmodels `smf.ols`, with patsy building the columns (`C(g)`,
`bs(z, df=4)`), on the fixture's rows with the left-out rows dropped by pandas. Nothing is shared with Fieldwork but
the declared model.

Criteria, fixed before running: every coefficient, standard error, interval limit and p within 1e-9 relative
(1e-12 absolute near 0); the log-likelihood and each fitted value the same within 1e-9 relative; the same rows used,
the same left out, and no fitted value where a row was left out.

What this cannot establish: that a straight line, or any of these models, suits the data; that the residuals are
independent or of equal variance, which the t intervals assume; or anything about real data, since these rows are made up.

Design record: fieldwork/docs/experiments/167 (regression in the kernel) and 247 (residuals for clustering).
"""
import json
import math
import pathlib
import platform
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import patsy
import statsmodels
import statsmodels.formula.api as smf

from .fixtures import load_fixture

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "regression-linear-001.json"
RESULT = HERE.parent / "results" / "check-64-regression-linear.json"
REL, ABS = 1e-9, 1e-12


def close(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= max(ABS, REL * abs(b))


def term_formula(t):
    return {"numeric": t["column"], "categorical": f"C({t['column']})", "spline": f"bs({t['column']}, df=4)"}[t["as"]]


def patsy_name(term, column, kind):
    return f"C({column})[T.{term[len(column):]}]" if kind == "categorical" else column


def fieldwork_name(name, kinds):
    """statsmodels' name for a coefficient as Fieldwork names the term: `C(g)[T.north]` is `gnorth`."""
    if name.startswith("C("):
        column = name[2:name.index(")")]
        return column + name[name.index("[T.") + 3:-1]
    if name not in kinds:
        raise ValueError(f"a coefficient no term explains: {name}")
    return name


def number(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def run(fixture_path: pathlib.Path = FIXTURE) -> dict:
    fixture, digest = load_fixture(fixture_path)
    level = fixture["declaredParameters"]["level"]
    alpha = 1 - level / 100
    raw = fixture["input"]["rows"]
    cases = []
    if not fixture["output"]["cases"]:
        cases.append({"name": "the cases", "figures": [{"what": "cases in the fixture", "fieldwork": 0,
                      "reference": "at least 1", "agrees": False}], "agrees": False})
    for c in fixture["output"]["cases"]:
        params = c["params"]
        terms = [params["exposure"], *params["adjust"]]
        columns = [params["outcome"], *[t["column"] for t in terms]]
        kinds = {t["column"]: t["as"] for t in terms}
        frame = pd.DataFrame([{k: (r[k] if kinds.get(k) == "categorical" else number(r[k])) for k in columns} for r in raw])
        used = frame.replace("", np.nan).notna().all(axis=1).to_numpy()
        data = frame[used]
        formula = f"{params['outcome']} ~ " + " + ".join(term_formula(t) for t in terms)
        fit = smf.ols(formula, data=data).fit()
        ci = fit.conf_int(alpha=alpha)
        figures = []

        def add(what, a, b, agrees):
            figures.append({"what": what, "fieldwork": a, "reference": b, "agrees": bool(agrees)})

        add("rows used", c["rows"]["used"], int(used.sum()), c["rows"]["used"] == int(used.sum()))
        add("rows left out", c["rows"]["leftOut"], int((~used).sum()), c["rows"]["leftOut"] == int((~used).sum()))
        add("residual degrees of freedom", c["residualDf"], float(fit.df_resid), c["residualDf"] == fit.df_resid)
        add("log-likelihood", c["loglik"], float(fit.llf), close(c["loglik"], float(fit.llf)))
        # EVERY TERM REPORTED, NO MORE AND NO FEWER: each coefficient statsmodels fits but the intercept and a spline's
        # basis columns, which Fieldwork fits and does not report one by one. And the model's width, all of them counted.
        expected = sorted(fieldwork_name(name, kinds) for name in fit.params.index
                          if name != "Intercept" and not name.startswith("bs("))
        reported = sorted(e["term"] for e in c["estimates"])
        add("terms reported", reported, expected, reported == expected)
        add("columns in the model", len(c["columns"]), len(fit.params), len(c["columns"]) == len(fit.params))
        for e in c["estimates"]:
            name = patsy_name(e["term"], e["column"], kinds[e["column"]])
            if name not in fit.params.index:
                add(f"{e['term']}: present", e["term"], list(fit.params.index), False)
                continue
            for what, a, b in [("coefficient", e["coefficient"], fit.params[name]), ("se", e["se"], fit.bse[name]),
                               ("lower", e["lower"], ci.loc[name, 0]), ("upper", e["upper"], ci.loc[name, 1]),
                               ("p", e["p"], fit.pvalues[name])]:
                add(f"{e['term']}: {what}", a, float(b), close(a, float(b)))
        reference_fitted = [None] * len(raw)
        for at, v in zip(np.flatnonzero(used), fit.fittedvalues.to_numpy()):
            reference_fitted[at] = float(v)
        fitted = c["fitted"]
        add("fitted values: one per input row", len(fitted), len(raw), len(fitted) == len(raw))
        worst = 0.0
        same = len(fitted) == len(raw)
        for a, b in zip(fitted, reference_fitted):
            if (a is None) != (b is None):
                same = False
            elif a is not None:
                worst = max(worst, abs(a - b) / max(abs(b), 1e-300))
                same = same and close(a, b)
        add("fitted values, and none where a row was left out", f"worst relative difference {worst:.1e}", "statsmodels fittedvalues", same)
        cases.append({"name": c["note"], "formula": formula, "figures": figures, "agrees": all(f["agrees"] for f in figures)})
    return {
        "check": "64-regression-linear",
        "ranAt": datetime.now(timezone.utc).isoformat(),
        "environment": {"runtime": f"{platform.python_implementation()} {platform.python_version()} on {platform.system()} {platform.machine()}",
                        "isPyodide": sys.platform == "emscripten", "statsmodels": statsmodels.__version__,
                        "patsy": patsy.__version__, "pandas": pd.__version__, "numpy": np.__version__},
        "fixture": {"id": fixture["fixtureId"], "sha256": digest, "application": fixture["application"],
                    "operation": fixture["operation"]},
        "criterion": {"figures": f"within {REL} relative ({ABS} absolute near 0) of statsmodels OLS",
                      "rows": "the same rows used and left out; no fitted value where a row was left out"},
        "cases": cases,
        "notEstablished": [
            "That the method is right for any data. Agreement means Fieldwork and statsmodels give the same numbers on "
            "these made-up rows.",
            "That a straight line, or any of these models, suits the data, or that the residuals are independent and of "
            "equal variance, which the t intervals assume.",
            "Residuals with strata or an offset: Fieldwork refuses linear regression with either, so they are not here.",
            "Pyodide: this run is CPython unless the result says otherwise.",
        ],
        "agrees": all(c["agrees"] for c in cases),
    }


if __name__ == "__main__":
    report = run()
    RESULT.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("AGREES" if report["agrees"] else "DIVERGES")
    for c in report["cases"]:
        bad = [f for f in c["figures"] if not f["agrees"]]
        print(f"  {c['name']:55} {len(c['figures']) - len(bad)}/{len(c['figures'])}  {c['formula']}")
        for f in bad[:10]:
            print("    DIVERGES", f)
    print(f"Wrote {RESULT.relative_to(HERE.parent.parent)}")
