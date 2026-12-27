"""Check 79: Regression's interaction, negative binomial and adjusted p, against statsmodels.

Regression 0.14.0 to 0.17.1 added three things, each tested inside Fieldwork against figures taken from statsmodels,
and none yet checked here from the rows alone:

- **one declared interaction** (0.15.0): the exposure's effect allowed to differ by a variable the model is adjusted
  for, R's x:m columns after every main effect, and for a categorical modifier the exposure's estimate within each
  of its levels; also within strata absorbed, a Poisson model with an offset (added 2026-12-27);
- **negative binomial** (0.16.0, 0.17.0, 0.17.1): NB2, Var(y) = mu + alpha mu^2, with strata and an offset, or with no
  exposure at all, alpha and its interval reported;
- **adjusted p** (0.14.0): with one model per exposure column, each exposure's p adjusted over the models by Holm or
  by Benjamini-Hochberg, and given as q.

The rules Fieldwork states, read here as the specification (the fixture's declaredParameters):

- Within level l of a categorical modifier, the exposure's estimate is b_x + b_x:m[l], its variance
  v_xx + v_ll + 2 v_xl; at the reference level it is b_x.
- NB2 by maximum likelihood in the coefficients and alpha; standard errors from the observed information; strata
  absorbed by maximum likelihood, which is the same fit as one indicator per stratum.
- Holm's step-down and Benjamini-Hochberg's step-up over the exposure term of each model; the intervals unadjusted.
- A Poisson interaction within strata (added 2026-12-27) is fitted on the conditional likelihood of each stratum's
  events given its total, which has the coefficients of the model with one indicator per stratum; its log-likelihood
  is that conditional one, sum y log(mu / the stratum's total mu), recomputed from statsmodels' fitted means.

How each figure is recomputed, by other authors: statsmodels `smf.glm` (Poisson with an offset, Binomial), `smf.ols`,
`smf.negativebinomial` (NB2, Newton), with patsy building the columns from `x * m`, and
`statsmodels.stats.multitest.multipletests`. Nothing is taken from Fieldwork but the rows and each declared model;
for the adjusted p, Fieldwork's own p are also adjusted, to separate the adjustment from the fit.

Criteria, fixed before running: coefficients, interval limits, alpha and its limits within 1e-6 relative; standard
errors and p within 1e-5 relative (1e-12 absolute near 0); the log-likelihood within 1e-8 relative; the same rows used
and left out, the same strata used and dropped, every term reported and no other; q within 1e-12 of multipletests on
Fieldwork's p, and within 1e-5 of multipletests on statsmodels' p.

What this cannot establish: that any of these models suits its data; anything about separation, a boundary alpha of 0
or likelihood-ratio intervals, which are not in the fixture; and, for the adjusted p, whether the models form a family
it makes sense to adjust over, which is the analyst's judgement.

Design record: fieldwork/TODO.md item 5 (ds-7, stat-3) and the Regression release records 0.14.0 to 0.17.1.
"""
import math
import pathlib
import platform
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import patsy
import statsmodels
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

from .fixtures import load_fixture

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "regression-counts-001.json"
RESULT = HERE.parent / "results" / "check-79-regression-counts.json"
TIGHT, LOOSE, LIKELIHOOD, Q_OWN, ABS = 1e-6, 1e-5, 1e-8, 1e-12, 1e-12


def close(a, b, rel) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= max(ABS, rel * abs(b))


def number(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def frame(rows, params):
    """The model's columns as statsmodels reads them, and which rows have every one."""
    kinds = {t["column"]: t["as"] for t in [params["exposure"], *params["adjust"]] if t["column"]}
    columns = [params["outcome"], *kinds, *([params["offset"]] if params.get("offset") else []), *params.get("strata", [])]
    data = pd.DataFrame([{c: (r[c] if kinds.get(c) == "categorical" or c in params.get("strata", []) else number(r[c]))
                          for c in columns} for r in rows])
    if params["family"] == "logistic":
        cases, controls = set(params["cases"]), set(params["controls"])
        data[params["outcome"]] = [1.0 if v in cases else 0.0 if v in controls else None
                                   for v in (r[params["outcome"]] for r in rows)]
    used = data.replace("", np.nan).notna().all(axis=1).to_numpy()
    return data[used].reset_index(drop=True), used, kinds


def term(kinds, column):
    return f"C({column})" if kinds[column] == "categorical" else column


def coefficient_name(fieldwork_term, kinds):
    """statsmodels' name for one of Fieldwork's terms: `sexM:age60+` is `C(sex)[T.M]:C(age)[T.60+]`."""
    def one(part):
        # LONGEST COLUMN FIRST (Gemini's review of PR #21): `age` must not claim a term of `age_group`.
        for column, kind in sorted(kinds.items(), key=lambda kv: -len(kv[0])):
            if kind == "categorical" and part.startswith(column) and part != column:
                return f"C({column})[T.{part[len(column):]}]"
        if part in kinds:
            return part
        raise ValueError(f"a term no column explains: {part}")
    return ":".join(one(p) for p in fieldwork_term.split(":"))


def compare(add, e, b, se, p, ratio, z):
    lower, upper = b - z * se, b + z * se
    if ratio:
        lower, upper = math.exp(lower), math.exp(upper)
    add(f"{e['term']}: coefficient", e["coefficient"], b, close(e["coefficient"], b, TIGHT))
    add(f"{e['term']}: se", e["se"], se, close(e["se"], se, LOOSE))
    add(f"{e['term']}: lower", e["lower"], lower, close(e["lower"], lower, TIGHT))
    add(f"{e['term']}: upper", e["upper"], upper, close(e["upper"], upper, TIGHT))
    if p is not None:
        add(f"{e['term']}: p", e["p"], p, close(e["p"], p, LOOSE))


def counts(add, c, used, prefix=""):
    add(f"{prefix}rows used", c["rows"]["used"], int(used.sum()), c["rows"]["used"] == int(used.sum()))
    add(f"{prefix}rows left out", c["rows"]["leftOut"], int((~used).sum()), c["rows"]["leftOut"] == int((~used).sum()))


def interaction_case(c, rows, z):
    params = c["params"]
    data, used, kinds = frame(rows, params)
    x, m = params["exposure"]["column"], params["interaction"]["modifier"]
    others = [t["column"] for t in params["adjust"] if t["column"] != m]
    # STRATA ABSORBED (a Poisson interaction within strata, 2026-12-27): one indicator per stratum, the same fit, with a
    # stratum of no events dropped first, as the negative binomial cases read them.
    strata = params.get("strata", [])
    dropped = 0
    if strata:
        totals = data.groupby(strata)[params["outcome"]].transform("sum")
        dropped = int(data.groupby(strata)[params["outcome"]].sum().eq(0).sum())
        data = data[totals > 0].reset_index(drop=True)
    formula = f"{params['outcome']} ~ {' + '.join([term(kinds, x) + ' * ' + term(kinds, m), *[term(kinds, o) for o in others], *[f'C({s})' for s in strata]])}"
    if params["family"] == "linear":
        fit = smf.ols(formula, data).fit()
    else:
        family = sm.families.Poisson() if params["family"] == "poisson" else sm.families.Binomial()
        fit = smf.glm(formula, data, family=family, offset=data[params["offset"]] if params.get("offset") else None).fit()
    figures = []

    def add(what, a, b, agrees):
        figures.append({"what": what, "fieldwork": a, "reference": b, "agrees": bool(agrees)})

    counts(add, c, used)
    if strata:
        used_strata = int(data.groupby(strata).ngroups)
        add("strata used", c["strata"]["used"], used_strata, c["strata"]["used"] == used_strata)
        add("strata dropped", c["strata"]["dropped"], dropped, c["strata"]["dropped"] == dropped)
    # WITHIN STRATA, FIELDWORK'S LOG-LIKELIHOOD IS THE CONDITIONAL ONE (kernel/src/glm.rs, fit_stratified): the
    # multinomial likelihood of each stratum's events given its total, sum y log(mu / the stratum's total mu). It has
    # the coefficients of the model with one indicator per stratum, and differs from that model's log-likelihood by a
    # constant of the data; it is recomputed here from statsmodels' own fitted means.
    if strata:
        mu = np.asarray(fit.fittedvalues)
        total = pd.Series(mu).groupby([data[s] for s in strata]).transform("sum").to_numpy()
        y = data[params["outcome"]].to_numpy(dtype=float)
        likelihood, said = float(np.sum(y * np.log(mu / total))), "log-likelihood, conditional within strata"
    else:
        likelihood, said = float(fit.llf), "log-likelihood"
    add(said, c["loglik"], likelihood, close(c["loglik"], likelihood, LIKELIHOOD))
    # ABSORBED, a stratum is no column of Fieldwork's, and there is no intercept beside them.
    absorbed = [n for n in fit.params.index if any(n.startswith(f"C({s})[") for s in strata)]
    modelled = len(fit.params) - (len(absorbed) + 1 if strata else 0)
    add("columns in the model", len(c["columns"]), modelled, len(c["columns"]) == modelled)
    plain = [e for e in c["estimates"] if not e.get("within")]
    expected = sorted(n for n in fit.params.index if n != "Intercept" and n not in absorbed)
    reported = sorted(coefficient_name(e["term"], kinds) for e in plain)
    add("terms reported", reported, expected, reported == expected)
    ratio = params["family"] != "linear"
    cov = fit.cov_params()
    # A LINEAR MODEL'S p AND INTERVAL ARE ON STUDENT'S t, the others' on the normal, within a level as for any term
    # (Gemini's review of PR #21: src/regression.ts takes the residual degrees of freedom for both).
    linear = params["family"] == "linear"
    crit = stats.t.ppf(1 - (1 - c["level"] / 100) / 2, fit.df_resid) if linear else z
    tail = (lambda w: 2 * stats.t.sf(abs(w), fit.df_resid)) if linear else (lambda w: 2 * stats.norm.sf(abs(w)))
    for e in plain:
        name = coefficient_name(e["term"], kinds)
        compare(add, e, float(fit.params[name]), float(fit.bse[name]), float(fit.pvalues[name]), ratio, crit)
    # WITHIN EACH LEVEL: from statsmodels' own coefficients and covariance, by the rule stated.
    within = [e for e in c["estimates"] if e.get("within")]
    if kinds[m] == "categorical":
        levels = sorted(set(data[m]))
        # ONE ROW PER PAIR OF EXPOSURE TERM AND MODIFIER LEVEL (Gemini's second review of PR #21): an exposure of k
        # levels has k - 1 terms, so (k - 1) x levels rows; a numeric exposure or one of two levels, one per level.
        exposure_terms = [e["term"] for e in plain if e["column"] == x and not e.get("interaction")]
        pairs = sorted((e["term"].split(" | ")[0], e["within"]["modifierLevel"]) for e in within)
        expected_pairs = sorted((t, l) for t in exposure_terms for l in levels)
        add("a within estimate for each exposure term at each modifier level", pairs, expected_pairs, pairs == expected_pairs)
        for e in within:
            # THE EXPOSURE TERM EACH ROW IS FOR, from its own name (`sexM | age=60+`), so an exposure of three or more
            # levels, one row per pair of levels, is read as well as one of two.
            xname = coefficient_name(e["term"].split(" | ")[0], kinds)
            level = e["within"]["modifierLevel"]
            joint = f"{xname}:C({m})[T.{level}]"
            if joint in fit.params.index:
                b = float(fit.params[xname] + fit.params[joint])
                v = float(cov.loc[xname, xname] + cov.loc[joint, joint] + 2 * cov.loc[xname, joint])
            else:
                b, v = float(fit.params[xname]), float(cov.loc[xname, xname])
            compare(add, e, b, math.sqrt(v), float(tail(b / math.sqrt(v))), ratio, crit)
    else:
        add("no within estimates for a numeric modifier", len(within), 0, len(within) == 0)
    return {"name": c["note"], "formula": formula, "figures": figures, "agrees": all(f["agrees"] for f in figures)}


def negbin_fit(formula, data, offset):
    """statsmodels' NB2 by Newton, started from its own BFGS fit, as a dense design from a poor start can stall."""
    model = smf.negativebinomial(formula, data, offset=offset)
    start = model.fit(disp=0, maxiter=1000, method="bfgs")
    return model.fit(start_params=start.params, disp=0, maxiter=500, method="newton")


def negbin_case(c, tables, z):
    params = c["params"]
    rows = tables[c["data"]]["rows"]
    figures = []

    def add(what, a, b, agrees):
        figures.append({"what": what, "fieldwork": a, "reference": b, "agrees": bool(agrees)})

    if c["data"] == "hagelloch":
        # Each child's secondary cases, recounted from the infector column.
        counted = pd.Series([r["infector"] for r in rows if r["infector"] != ""]).value_counts()
        recount = [int(counted.get(r["case_ID"], 0)) for r in rows]
        add("secondary cases recounted from infector", "as given", "as recounted",
            recount == [int(r["secondary"]) for r in rows])
    if params.get("offset") == "lpop":
        worst = max(abs(float(r["lpop"]) - math.log(float(r["pop"]))) for r in rows if r["pop"] != "")
        add("the offset is the log of the population", f"worst {worst:.1e}", "ln(pop)", worst <= 1e-12)
    data, used, kinds = frame(rows, params)
    strata = params.get("strata", [])
    dropped = 0
    if strata:
        totals = data.groupby(strata)[params["outcome"]].transform("sum")
        dropped = int(data.groupby(strata)[params["outcome"]].sum().eq(0).sum())
        data = data[totals > 0].reset_index(drop=True)
    right = [*([term(kinds, params["exposure"]["column"])] if not params.get("noExposure") else []),
             *[term(kinds, t["column"]) for t in params["adjust"]], *[f"C({s})" for s in strata]]
    formula = f"{params['outcome']} ~ {' + '.join(right) if right else '1'}"
    fit = negbin_fit(formula, data, data[params["offset"]] if params.get("offset") else None)
    counts(add, c, used)
    add("statsmodels converged", True, bool(fit.mle_retvals["converged"]), bool(fit.mle_retvals["converged"]))
    if strata:
        used_strata = int(data.groupby(strata).ngroups)
        add("strata used", c["strata"]["used"], used_strata, c["strata"]["used"] == used_strata)
        add("strata dropped", c["strata"]["dropped"], dropped, c["strata"]["dropped"] == dropped)
    add("log-likelihood", c["loglik"], float(fit.llf), close(c["loglik"], float(fit.llf), LIKELIHOOD))
    for e in c["estimates"]:
        name = "Intercept" if e["term"] == "(Intercept)" else coefficient_name(e["term"], kinds)
        compare(add, e, float(fit.params[name]), float(fit.bse[name]), float(fit.pvalues[name]), True, z)
    alpha, se = float(fit.params["alpha"]), float(fit.bse["alpha"])
    a = c["alpha"]
    add("alpha", a["value"], alpha, close(a["value"], alpha, TIGHT))
    add("alpha: se", a["se"], se, close(a["se"], se, LOOSE))
    add("alpha: lower", a["lower"], alpha - z * se, close(a["lower"], alpha - z * se, TIGHT))
    add("alpha: upper", a["upper"], alpha + z * se, close(a["upper"], alpha + z * se, TIGHT))
    return {"name": c["note"], "formula": formula, "figures": figures, "agrees": all(f["agrees"] for f in figures)}


def multiplicity_case(c, rows, z):
    params = c["params"]
    method = {"holm": "holm", "fdr": "fdr_bh"}[params["multiplicity"]]
    figures = []

    def add(what, a, b, agrees):
        figures.append({"what": what, "fieldwork": a, "reference": b, "agrees": bool(agrees)})

    ours, theirs, q = [], [], []
    for mdl in c["models"]:
        one = {**params, "exposure": {"column": mdl["column"], "as": params["exposure"]["as"]}}
        data, used, kinds = frame(rows, one)
        formula = f"{params['outcome']} ~ {' + '.join([mdl['column'], *[term(kinds, t['column']) for t in params['adjust']]])}"
        fit = smf.glm(formula, data, family=sm.families.Poisson(), offset=data[params["offset"]]).fit()
        e = next(x for x in mdl["estimates"] if x["column"] == mdl["column"])
        # EACH MODEL AS FITTED, ITS INTERVAL NOT ADJUSTED (Gemini's review of PR #21): rows, coefficient, error, the
        # 95% Wald limits and p, as for a model fitted alone.
        counts(add, mdl, used, f"{mdl['column']}: ")
        compare(add, {**e, "term": mdl["column"]}, float(fit.params[mdl["column"]]), float(fit.bse[mdl["column"]]),
                float(fit.pvalues[mdl["column"]]), True, z)
        others = [x["term"] for x in mdl["estimates"] if x["column"] != mdl["column"] and "q" in x]
        add(f"{mdl['column']}: no q on a term adjusted for", others, [], others == [])
        ours.append(e["p"])
        theirs.append(float(fit.pvalues[mdl["column"]]))
        q.append(e["q"])
    on_ours = multipletests(ours, method=method)[1]
    on_theirs = multipletests(theirs, method=method)[1]
    for mdl, a, b, d in zip(c["models"], q, on_ours, on_theirs):
        add(f"{mdl['column']}: q, multipletests on Fieldwork's p", a, float(b), close(a, float(b), Q_OWN))
        add(f"{mdl['column']}: q, multipletests on statsmodels' p", a, float(d), close(a, float(d), LOOSE))
    return {"name": c["note"], "formula": f"multipletests(p, method='{method}')", "figures": figures,
            "agrees": all(f["agrees"] for f in figures)}


def run(fixture_path: pathlib.Path = FIXTURE) -> dict:
    fixture, digest = load_fixture(fixture_path)
    level = fixture["declaredParameters"]["level"]
    z = float(stats.norm.ppf(1 - (1 - level / 100) / 2))
    tables = fixture["input"]["tables"]
    out = fixture["output"]
    cases = []
    for kind in ("interaction", "negbin", "multiplicity"):
        if not out.get(kind):
            cases.append({"name": f"the {kind} cases", "formula": "", "figures": [{"what": f"{kind} cases in the fixture",
                          "fieldwork": 0, "reference": "at least 1", "agrees": False}], "agrees": False})
    cases += [interaction_case(c, tables["synthetic"]["rows"], z) for c in out.get("interaction", [])]
    cases += [negbin_case(c, tables, z) for c in out.get("negbin", [])]
    cases += [multiplicity_case(c, tables["synthetic"]["rows"], z) for c in out.get("multiplicity", [])]
    return {
        "check": "79-regression-counts",
        "ranAt": datetime.now(timezone.utc).isoformat(),
        "environment": {"runtime": f"{platform.python_implementation()} {platform.python_version()} on {platform.system()} {platform.machine()}",
                        "isPyodide": sys.platform == "emscripten", "statsmodels": statsmodels.__version__,
                        "patsy": patsy.__version__, "pandas": pd.__version__, "numpy": np.__version__},
        "fixture": {"id": fixture["fixtureId"], "sha256": digest, "application": fixture["application"],
                    "operation": fixture["operation"]},
        "criterion": {"coefficients": f"coefficients, interval limits, alpha and its limits within {TIGHT} relative",
                      "errors": f"standard errors and p within {LOOSE} relative ({ABS} absolute near 0)",
                      "likelihood": f"the log-likelihood within {LIKELIHOOD} relative",
                      "q": f"within {Q_OWN} of multipletests on Fieldwork's p, {LOOSE} on statsmodels' p",
                      "rows": "the same rows used and left out, the same strata, every term reported and no other"},
        "cases": cases,
        "agrees": bool(cases) and all(c["agrees"] for c in cases),
        "notEstablished": [
            "That the method is right for any data. Agreement means Fieldwork and statsmodels give the same numbers on "
            "these rows.",
            "That any of these models suits its data: that one interaction is the right one, that negative binomial's "
            "variance describes the counts, or that the weeks of one municipality are independent.",
            "A boundary alpha of 0, where Fieldwork gives the Poisson fit; separation; likelihood-ratio intervals; an "
            "interaction within matched sets, where a logistic model is conditional. None is in the fixture.",
            "Whether the models adjusted over are a family it makes sense to adjust over, which is the analyst's to judge.",
            "Pyodide: this run is CPython unless the result says otherwise.",
        ],
    }


if __name__ == "__main__":
    import json
    report = run()
    RESULT.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("AGREES" if report["agrees"] else "DIVERGES")
    for c in report["cases"]:
        bad = [f for f in c["figures"] if not f["agrees"]]
        print(f"  {c['name']:55} {len(c['figures']) - len(bad)}/{len(c['figures'])}  {c['formula']}")
        for f in bad[:10]:
            print("    DIVERGES", f)
    print(f"Wrote {RESULT.relative_to(HERE.parent.parent)}")
