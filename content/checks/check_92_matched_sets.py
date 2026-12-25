"""Check 92: matched sets of one case and several controls, against statsmodels.

Fieldwork's item 28 (0.237). Two-by-two (0.12.0) reads a line list's matched sets of one case and one or more controls:
each set is a stratum of its own, and it reports the Mantel-Haenszel odds ratio over the sets, its
Robins-Breslow-Greenland interval and the Mantel-Haenszel chi-square. Regression (0.18.0) fits a logistic model with its
matched sets named as conditional logistic regression. Both leave out a set with more than one case, and say so.

Two pairs of fixtures. The 001s hold 240 sets made up in Fieldwork's builder, of 1:1 to 1:4, with an exposure, a
numeric age and a three-valued site, and one set of each kind the steps leave out. The 002s hold a published study: the
Los Angeles endometrial cancer study as the R package Epi carries it (`bdendo`, GPL-2; Breslow and Day 1980, Appendix
III), 63 sets of one case and four controls, read from Fieldwork's worked example at its pinned commit, with oestrogen
use as the exposure and gall bladder disease as the adjustment.

References:

- **statsmodels' `StratifiedTable`** over the sets, one 2x2 table each: `oddsratio_pooled`, `oddsratio_pooled_confint`
  and `test_null_odds` with and without the continuity correction.
- **statsmodels' `ConditionalLogit`**, fitted by Newton's method (its default optimiser stops short of convergence:
  4e-5 on a coefficient in Fieldwork's own test), on the sets the step keeps. Likelihood-ratio limits are where its
  profile log-likelihood -- the model refitted with the coefficient held, through an offset -- falls by chi-square(1,
  0.95)/2, found by scipy's `brentq`.
- **The sets themselves, grouped here** with pandas: which are kept, by how many controls, and which are left out, by
  reason.

Criteria, fixed before running:

1. **The sets kept and left out** are the ones this check finds from the rows: kept by how many controls each holds,
   left out by reason (a missing value, a value not named, no case, more than one case, no control).
2. **The Mantel-Haenszel odds ratio, its interval and both chi-squares** agree with StratifiedTable to a relative
   1e-9, and the p values to 1e-9 absolute or relative.
3. **Each coefficient, its standard error and its Wald p** agree with ConditionalLogit's to a relative 1e-6, the
   log-likelihood to 1e-8, and the sets used and dropped are those the reference keeps.
4. **Each likelihood-ratio limit** agrees with the profile found here to a relative 1e-6.
"""

import json
import pathlib
import platform
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import scipy
import statsmodels
from scipy.optimize import brentq
from scipy.stats import chi2, norm
from statsmodels.discrete.conditional_models import ConditionalLogit
from statsmodels.stats.contingency_tables import StratifiedTable

from .fixtures import load_fixture

HERE = pathlib.Path(__file__).resolve().parent
TABLES = [HERE.parent / "fixtures" / f"matched-sets-00{n}.json" for n in (1, 2)]
MODELS = [HERE.parent / "fixtures" / f"conditional-logistic-00{n}.json" for n in (1, 2)]
RESULT = HERE.parent / "results" / "check-92-matched-sets.json"


def close(a, b, rel, absolute=0.0):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= max(absolute, rel * max(1.0, abs(b)))


def sets_of(rows: pd.DataFrame, request: dict):
    """The sets kept, as (controls, exposed controls, case exposed), and those left out by reason, as Two-by-two reads them."""
    kept, out = [], {"a missing value": 0, "a value not named": 0, "no case": 0, "more than one case": 0, "no control": 0}
    for _, g in rows.groupby("set", sort=False):
        e, o = g[request["exposureColumn"]].str.strip(), g[request["outcomeColumn"]].str.strip()
        if (e == "").any() or (o == "").any():
            out["a missing value"] += 1; continue
        if (~e.isin([request["exposed"], request["unexposed"]])).any() or (~o.isin([request["caseValue"], request["nonCaseValue"]])).any():
            out["a value not named"] += 1; continue
        cases = int((o == request["caseValue"]).sum()); controls = len(o) - cases
        if cases == 0:
            out["no case"] += 1; continue
        if cases > 1:
            out["more than one case"] += 1; continue
        if controls == 0:
            out["no control"] += 1; continue
        case_exposed = int(e[o == request["caseValue"]].iloc[0] == request["exposed"])
        kept.append((controls, int((e[o == request["nonCaseValue"]] == request["exposed"]).sum()), case_exposed))
    return kept, out


def check_table(path: pathlib.Path, divergences: list) -> dict:
    fixture, digest = load_fixture(path)
    request = fixture["declaredParameters"]["request"]
    rows = pd.DataFrame(fixture["input"]["rows"]).fillna("").astype(str)
    kept, out = sets_of(rows, request)
    got = fixture["output"]
    by_controls = {}
    for m, _, _ in kept:
        by_controls[m] = by_controls.get(m, 0) + 1
    if {d["controls"]: d["sets"] for d in got["matched"]["setsByControls"]} != by_controls:
        divergences.append({"where": f"{fixture['fixtureId']} · sets by controls", "fieldwork": got["matched"]["setsByControls"], "reference": by_controls})
    if got["matched"]["excluded"] != out:
        divergences.append({"where": f"{fixture['fixtureId']} · sets left out", "fieldwork": got["matched"]["excluded"], "reference": out})
    tables = [np.array([[e, x], [1 - e, m - x]], float) for m, x, e in kept]
    st = StratifiedTable(tables)
    lo, hi = st.oddsratio_pooled_confint(0.05)
    est = got["estimates"][0]
    reference = {"value": float(st.oddsratio_pooled), "lower": float(lo), "upper": float(hi)}
    for k, v in reference.items():
        if not close(est[k], v, 1e-9):
            divergences.append({"where": f"{fixture['fixtureId']} · odds ratio · {k}", "fieldwork": est[k], "reference": v})
    tests = {t["name"]: t for t in got["tests"]}
    for name, correction in (("Mantel-Haenszel, matched sets", False), ("Mantel-Haenszel, matched sets, corrected", True)):
        r = st.test_null_odds(correction=correction)
        for k, v in (("statistic", float(r.statistic)), ("twoTailed", float(r.pvalue))):
            if not close(tests[name][k], v, 1e-9, 1e-9):
                divergences.append({"where": f"{fixture['fixtureId']} · {name} · {k}", "fieldwork": tests[name][k], "reference": v})
    return {"id": fixture["fixtureId"], "sha256": digest, "operation": fixture["operation"], "setsKept": len(kept),
            "setsByControls": by_controls, "setsLeftOut": out, "reference": reference}


def design(rows: pd.DataFrame, params: dict):
    """The model's rows and columns, as Regression builds them: rows missing a column left out; a categorical term
    against its reference or its first value in sorted order; then the sets with one case and a control kept."""
    used = [params["exposure"], *params.get("adjust", [])]
    rows = rows.copy()
    for t in used:
        rows = rows[rows[t["column"]].str.strip() != ""]
    rows = rows[rows[params["outcome"]].isin(params["cases"] + params["controls"])]
    y = rows[params["outcome"]].isin(params["cases"]).astype(float)
    cols, names = [], []
    for t in used:
        if t["as"] == "numeric":
            cols.append(rows[t["column"]].astype(float)); names.append(t["column"])
        else:
            levels = sorted(rows[t["column"]].unique())
            ref = t.get("reference") or levels[0]
            for v in [v for v in levels if v != ref]:
                cols.append((rows[t["column"]] == v).astype(float)); names.append(f"{t['column']}{v}")
    X = np.column_stack(cols)
    groups = rows[params["strata"]].to_numpy()
    cases_in = pd.Series(y.to_numpy()).groupby(groups).transform("sum").to_numpy()
    sizes = pd.Series(y.to_numpy()).groupby(groups).transform("size").to_numpy()
    keep = (cases_in == 1) & (sizes > 1)
    multi = len(set(groups[cases_in > 1]))
    dropped = len(set(groups[~keep])) - multi
    return y.to_numpy()[keep], X[keep], groups[keep], names, {"used": len(set(groups[keep])), "dropped": dropped, "multiCase": multi}


def check_model(path: pathlib.Path, divergences: list) -> dict:
    fixture, digest = load_fixture(path)
    rows = pd.DataFrame(fixture["input"]["rows"]).fillna("").astype(str)
    z = norm.ppf(0.975); target = chi2.ppf(0.95, 1) / 2
    cases = []
    for case in fixture["output"]["cases"]:
        params = case["params"]
        y, X, g, names, strata = design(rows, params)
        if case["strata"] != strata:
            divergences.append({"where": f"{fixture['fixtureId']} · {case['note']} · sets", "fieldwork": case["strata"], "reference": strata})
        model = ConditionalLogit(y, X, groups=g)
        fit = model.fit(method="newton", maxiter=200, tol=1e-14, disp=0)
        if not close(case["loglik"], float(fit.llf), 1e-8):
            divergences.append({"where": f"{fixture['fixtureId']} · {case['note']} · log-likelihood", "fieldwork": case["loglik"], "reference": float(fit.llf)})
        if [e["term"] for e in case["estimates"]] != names:
            divergences.append({"where": f"{fixture['fixtureId']} · {case['note']} · terms", "fieldwork": [e["term"] for e in case["estimates"]], "reference": names})
            continue
        profile = case["errors"].startswith("likelihood-ratio")
        for j, e in enumerate(case["estimates"]):
            b, se = float(fit.params[j]), float(fit.bse[j])
            # p is Wald's, two-sided on the normal, whichever interval is asked for.
            for k, v, tol in (("coefficient", b, 1e-6), ("se", se, 1e-6), ("p", float(2 * norm.sf(abs(b / se))), 1e-6)):
                if not close(e[k], v, tol):
                    divergences.append({"where": f"{fixture['fixtureId']} · {case['note']} · {e['term']} · {k}", "fieldwork": e[k], "reference": v})
            if profile:
                others = [i for i in range(X.shape[1]) if i != j]

                def held(v, j=j, others=others):
                    if not others:
                        return float(ConditionalLogit(y, np.zeros((len(y), 1)), groups=g, offset=v * X[:, j]).loglike(np.zeros(1)))
                    return float(ConditionalLogit(y, X[:, others], groups=g, offset=v * X[:, j]).fit(method="newton", maxiter=200, tol=1e-14, disp=0).llf)
                f = lambda v: float(fit.llf) - held(v) - target
                lo, hi = np.exp(brentq(f, b - 10 * se, b, xtol=1e-12)), np.exp(brentq(f, b, b + 10 * se, xtol=1e-12))
            else:
                lo, hi = np.exp(b - z * se), np.exp(b + z * se)
            for k, v in (("lower", float(lo)), ("upper", float(hi))):
                if not close(e[k], v, 1e-6):
                    divergences.append({"where": f"{fixture['fixtureId']} · {case['note']} · {e['term']} · {k}", "fieldwork": e[k], "reference": v})
        cases.append({"note": case["note"], "sets": strata, "terms": names, "loglik": float(fit.llf),
                      "coefficients": [float(v) for v in fit.params]})
    return {"id": fixture["fixtureId"], "sha256": digest, "operation": fixture["operation"], "cases": cases}


def run() -> dict:
    divergences = []
    tables = [check_table(path, divergences) for path in TABLES]
    models = [check_model(path, divergences) for path in MODELS]
    return {
        "check": "92-matched-sets",
        "ranAt": datetime.now(timezone.utc).isoformat(),
        "environment": {"runtime": f"{platform.python_implementation()} {platform.python_version()} on {platform.system()} {platform.machine()}",
                        "isPyodide": sys.platform == "emscripten", "pandas": pd.__version__, "numpy": np.__version__,
                        "scipy": scipy.__version__, "statsmodels": statsmodels.__version__},
        "fixtures": [*tables, *models],
        "criterion": {"sets": "kept by how many controls and left out by reason, as found here from the rows",
                      "twoByTwo": "Mantel-Haenszel odds ratio, its interval and both chi-squares against StratifiedTable to 1e-9",
                      "model": "coefficients, standard errors and Wald p against ConditionalLogit (Newton) to 1e-6, log-likelihood to 1e-8, sets used and dropped as the reference keeps them",
                      "profile": "likelihood-ratio limits against the profile found here to 1e-6"},
        "divergences": divergences,
        "notEstablished": ["Sets with more than one case: both steps leave them out, and ConditionalLogit, which computes their exact conditional likelihood, is given only the sets the steps keep.",
                           "That the endometrial data are the study as published: they are Epi's transcription, checked here only as Fieldwork's worked example holds them.",
                           "Pyodide: run on CPython only."],
        "agrees": not divergences,
    }


if __name__ == "__main__":
    result = run()
    RESULT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("check", "agrees")}), len(result["divergences"]))
    for d in result["divergences"][:20]:
        print(d)
    sys.exit(0 if result["agrees"] else 1)
