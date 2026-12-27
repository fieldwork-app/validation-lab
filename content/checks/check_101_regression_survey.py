"""Check 101: Regression under a survey's design, against svy and against the formulas.

Fieldwork's data-2: where Describe columns... names a column the sampling weight, the stratum or the cluster, Regression
0.19.0 fits logistic, Poisson and linear models under that design, from Fieldwork's kernel (kernel/src/glm_survey.rs).
The survey is Epicentre's oral cholera vaccine coverage survey, Goma, August 2022 (doi:10.5281/zenodo.12651252, CC BY
4.0), as checks 89, 99 and 100 read it: each person weighted by their stratum's population over the people kept in it.
Only the design and the three columns modelled are in the fixture.

The rules Fieldwork states, read here as the specification (the fixture's `declaredParameters.semantics`):

- A record with no usable weight, stratum or cluster, or with no value in a column modelled, is in neither the fit nor
  the design.
- The coefficients maximise the weighted pseudo-likelihood: IRLS with the sampling weights as prior weights, on the
  logit, log and identity links.
- Their covariance is the sandwich A^-1 M A^-1: A = sum w v(mu) x x' (sum w x x' for a linear model, with no scale);
  M per stratum n_h/(n_h - 1) times the sum of (t_hc - tbar_h)(t_hc - tbar_h)' over its clusters, t_hc the cluster's
  total of the scores w (y - mu) x; clusters with replacement, no finite population correction; a stratum of one
  cluster centred on the grand mean of every cluster's total, with no n/(n - 1).
- Intervals and p on t with df = (clusters - strata) - (k - 1), k the coefficients with the intercept, R svyglm's
  convention. A ratio's interval is exp(b +- t se).
- A categorical column is one 0/1 column per level beside its reference.

Three cases, one per family: logistic, vaccinated on sex and age group, the whole survey; Poisson, vaccinated on sex, and
linear, vaccinated on age group, each with stratum S1 cut to one cluster and every 97th weight blanked.

Two references:

- **svy** (Samplics, MIT), `Design(stratum, psu, wgt, singleton="center")`, `sample.glm.binary`, `.count` and
  `.continuous` on the same 0/1 columns, built here from the records. svy runs on CPython only; where it is not
  installed, as in Pyodide, only the formulas are compared, and the result says so.
- **The formulas**, written here from the rules above with numpy and scipy: IRLS, the bread and the meat.

Criteria, fixed before running:

1. **Each coefficient beside the intercept** (estimate, standard error, the interval's limits as reported) within 1e-8
   relative (absolute below 1) of both references; its p within 1e-6 relative.
2. **The degrees of freedom** said in the method equal both references'.
3. **The design said**: the records used and left out, the clusters, the strata and the stratum of one cluster, as the
   references count them.
4. **Every planted fault diverges.**
"""

import copy
import json
import math
import pathlib
import platform
import re
import sys
from datetime import datetime, timezone

import numpy as np
from scipy import stats

from .fixtures import load_fixture

try:
    import polars as pl
    import svy
except ImportError:  # Pyodide: svy is CPython only.
    svy = None

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "regression-survey-goma-001.json"
RESULT = HERE.parent / "results" / "check-101-regression-survey.json"
REL, P_REL = 1e-8, 1e-6
ALPHA = 0.05
STATS = ["coefficient", "se", "lower", "upper"]


def number(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def prepare(case):
    """The records in the fit, their design, the outcome, and the 0/1 columns with their Fieldwork names."""
    spec = case["spec"]
    terms = [spec["exposure"], *spec.get("adjust", [])]
    kept, left = [], 0
    for r in case["records"]:
        w = number(r["weight"])
        if w is None or w < 0 or not r["strate"] or not r["grappe"] or any(not r[t["column"]] for t in terms):
            left += 1
            continue
        o = r[spec["outcome"]]
        if spec["family"] == "logistic":
            if o in spec["cases"]:
                y = 1.0
            elif o in spec["controls"]:
                y = 0.0
            else:
                left += 1
                continue
        else:
            y = number(o)
            if y is None:
                left += 1
                continue
        kept.append((w, r["strate"], r["grappe"], y, r))
    columns, names = [np.ones(len(kept))], ["_intercept_"]
    for t in terms:
        for level in sorted({k[4][t["column"]] for k in kept} - {t["reference"]}):
            columns.append(np.array([1.0 if k[4][t["column"]] == level else 0.0 for k in kept]))
            names.append(f"{t['column']}{level}")
    X = np.column_stack(columns)
    w = np.array([k[0] for k in kept])
    h = np.array([k[1] for k in kept])
    c = np.array([k[2] for k in kept])
    y = np.array([k[3] for k in kept])
    return X, names, w, h, c, y, len(kept), left


def by_formula(family, X, w, h, c, y):
    """IRLS with prior weights w, then the sandwich and t on the design's degrees of freedom less k - 1."""
    beta = np.zeros(X.shape[1])
    if family == "poisson":
        beta[0] = math.log(np.average(y, weights=w))
    for _ in range(100):
        eta = X @ beta
        if family == "logistic":
            mu = 1 / (1 + np.exp(-eta))
            v, dmu = mu * (1 - mu), mu * (1 - mu)
        elif family == "poisson":
            mu = np.exp(eta)
            v, dmu = mu, mu
        else:
            mu, v, dmu = eta, np.ones_like(eta), np.ones_like(eta)
        z = eta + (y - mu) / dmu
        W = w * dmu ** 2 / v
        new = np.linalg.solve(X.T @ (W[:, None] * X), X.T @ (W * z))
        done = np.max(np.abs(new - beta)) < 1e-12 * max(1.0, np.max(np.abs(new)))
        beta = new
        if done:
            break
    eta = X @ beta
    mu = 1 / (1 + np.exp(-eta)) if family == "logistic" else np.exp(eta) if family == "poisson" else eta
    v = mu * (1 - mu) if family == "logistic" else mu if family == "poisson" else np.ones_like(mu)
    A = X.T @ ((w * v)[:, None] * X)
    scores = (w * (y - mu))[:, None] * X
    totals = {}
    for s, hi, ci in zip(scores, h, c):
        key = (hi, ci)
        totals[key] = totals.get(key, 0) + s
    grand = sum(totals.values()) / len(totals)
    M = np.zeros((X.shape[1], X.shape[1]))
    for stratum in {k[0] for k in totals}:
        t = [v_ for k, v_ in totals.items() if k[0] == stratum]
        if len(t) == 1:
            d = t[0] - grand
            M += np.outer(d, d)
        else:
            m = sum(t) / len(t)
            M += len(t) / (len(t) - 1) * sum(np.outer(x - m, x - m) for x in t)
    Ainv = np.linalg.inv(A)
    V = Ainv @ M @ Ainv
    clusters, strata = len(totals), len({k[0] for k in totals})
    df = clusters - strata - (X.shape[1] - 1)
    q = stats.t.ppf(1 - ALPHA / 2, df)
    se = np.sqrt(np.diag(V))
    out = {}
    scale = (lambda x: x) if family == "linear" else math.exp
    for i in range(1, X.shape[1]):
        out[i] = {"coefficient": beta[i], "se": se[i], "lower": scale(beta[i] - q * se[i]), "upper": scale(beta[i] + q * se[i]),
                  "p": 2 * stats.t.sf(abs(beta[i] / se[i]), df)}
    lonely = sorted(s for s in {k[0] for k in totals} if sum(1 for k in totals if k[0] == s) == 1)
    return out, df, {"clusters": clusters, "strata": strata, "lonely": lonely}


def by_svy(family, X, names, w, h, c, y):
    frame = pl.DataFrame({"y": y, "w": w, "h": h, "c": c, **{f"x{i}": X[:, i] for i in range(1, X.shape[1])}})
    sample = svy.Sample(frame, svy.Design(stratum="h", psu="c", wgt="w", singleton="center"))
    xs = [f"x{i}" for i in range(1, X.shape[1])]
    fit = {"logistic": sample.glm.binary, "poisson": sample.glm.count, "linear": sample.glm.continuous}[family]("y", x=xs)
    rows = {r["term"]: r for r in fit.to_polars().to_dicts()}
    scale = (lambda x: x) if family == "linear" else math.exp
    out, dfs = {}, set()
    for i in range(1, X.shape[1]):
        r = rows[f"x{i}"]
        out[i] = {"coefficient": r["est"], "se": r["se"], "lower": scale(r["lci"]), "upper": scale(r["uci"]), "p": r["p_value"]}
        dfs.add(int(r["df"]))
    (df,) = dfs
    return out, df


def close(a, b, rel):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= rel * max(abs(b), 1.0)


def reference_case(case):
    X, names, w, h, c, y, used, left = prepare(case)
    family = case["spec"]["family"]
    formulas, df, design = by_formula(family, X, w, h, c, y)
    refs = {"the formulas": (formulas, df)}
    if svy is not None:
        refs["svy"] = by_svy(family, X, names, w, h, c, y)
    return {"names": names, "refs": refs, "used": used, "leftOut": left, **design}


def compare(case, ref, counted=None):
    divergences, name = [], case["name"]
    f = case["fieldwork"]
    said = {"used": f["rows"]["used"], "leftOut": f["rows"]["leftOut"], "clusters": f["survey"]["clusters"],
            "strata": f["survey"]["strata"], "lonely": sorted(f["survey"]["lonely"])}
    for key, got in said.items():
        if got != ref[key]:
            divergences.append({"where": f"{name} · {key}", "fieldwork": got, "reference": ref[key]})
    stated = re.search(r"t on (\d+) degree", f["errors"])
    ours = {e["term"]: e for e in f["estimates"]}
    for ref_name, (estimates, df) in ref["refs"].items():
        if counted is not None:
            counted[ref_name] += 1
        if not stated or int(stated.group(1)) != df:
            divergences.append({"where": f"{name} · degrees of freedom", "fieldwork": f["errors"], "reference": df, "against": ref_name})
        for i, want in estimates.items():
            term = ref["names"][i]
            got = ours.get(term)
            if got is None:
                divergences.append({"where": f"{name} · {term}", "fieldwork": None, "reference": want["coefficient"], "against": ref_name})
                continue
            for stat in STATS + ["p"]:
                if counted is not None:
                    counted[ref_name] += 1
                a, b = number(got[stat]), number(want[stat])
                ok = (a is not None and b is not None and abs(a - b) <= P_REL * abs(b)) if stat == "p" else close(a, b, REL)
                if not ok:
                    divergences.append({"where": f"{name} · {term} · {stat}", "fieldwork": got[stat], "reference": want[stat], "against": ref_name})
        missing = set(ours) - {ref["names"][i] for i in estimates}
        for term in sorted(missing):
            divergences.append({"where": f"{name} · {term}", "fieldwork": ours[term]["coefficient"], "reference": None, "against": ref_name})
    return divergences


def probes(cases, refs):
    """Faults planted in Fieldwork's figures, each of which the check must report."""
    def model_based(cs):
        cs[0]["fieldwork"]["estimates"][0]["se"] *= 0.9

    def df_without_k(cs):
        f = cs[1]["fieldwork"]
        f["errors"] = re.sub(r"t on \d+", f"t on {f['survey']['degreesOfFreedom']}", f["errors"])

    def normal_interval(cs):
        e = cs[0]["fieldwork"]["estimates"][2]
        e["lower"] = math.exp(e["coefficient"] - 1.959963984540054 * e["se"])

    def lonely_dropped(cs):
        cs[2]["fieldwork"]["survey"]["lonely"] = []

    def left_out_ignored(cs):
        cs[1]["fieldwork"]["rows"]["leftOut"] = 0

    def coefficient_nudged(cs):
        cs[2]["fieldwork"]["estimates"][1]["coefficient"] *= 1 + 1e-6

    out = {}
    for name, plant in [("a model-based standard error", model_based), ("t on the design's degrees of freedom, k - 1 not taken", df_without_k),
                        ("a normal interval for a ratio", normal_interval), ("the stratum of one cluster not said", lonely_dropped),
                        ("records left out not counted", left_out_ignored), ("a coefficient off by one part in a million", coefficient_nudged)]:
        planted = copy.deepcopy(cases)
        plant(planted)
        out[name] = any(compare(c, r) for c, r in zip(planted, refs))
    return out


def run(fixture_path: pathlib.Path = FIXTURE) -> dict:
    fixture, digest = load_fixture(fixture_path)
    cases = fixture["output"]["cases"]
    refs = [reference_case(c) for c in cases]
    counted = {"the formulas": 0, "svy": 0}
    divergences = [d for c, r in zip(cases, refs) for d in compare(c, r, counted)]
    planted = probes(cases, refs)
    return {
        "check": "101-regression-survey",
        "ranAt": datetime.now(timezone.utc).isoformat(),
        "environment": {"runtime": f"{platform.python_implementation()} {platform.python_version()} on {platform.system()} {platform.machine()}",
                        "isPyodide": sys.platform == "emscripten", "numpy": np.__version__, "scipy": __import__("scipy").__version__,
                        "svy": getattr(svy, "__version__", None) if svy else None},
        "fixture": {"id": fixture["fixtureId"], "sha256": digest, "application": fixture["application"], "operation": fixture["operation"]},
        "criterion": {"coefficients": f"each coefficient beside the intercept, its standard error and its limits within {REL} relative (absolute below 1) of svy and of the formulas; its p within {P_REL} relative",
                      "degreesOfFreedom": "the degrees of freedom said in the method equal the references'",
                      "design": "the records used and left out, the clusters, the strata and the stratum of one cluster",
                      "probes": "every planted fault diverges"},
        "cases": [{"name": c["name"], "family": c["spec"]["family"], "records": len(c["records"]), "used": r["used"],
                   "terms": r["names"][1:]} for c, r in zip(cases, refs)],
        "figuresComparedWithTheFormulas": counted["the formulas"],
        "figuresComparedWithSvy": counted["svy"],
        "svyRan": svy is not None,
        "divergences": divergences,
        "probes": planted,
        "notEstablished": ["That the Goma survey's weights are its own: the file holds each stratum's population and no weight, so each person here weighs their stratum's population over the people kept in it.",
                           "The intercept: Fieldwork reports the coefficients beside it, and only those are compared.",
                           "A numeric, spline or quantile term, an offset or an interaction under a design: the cases hold categorical terms only; the kernel's Rust tests fit a numeric one.",
                           "A model that does not converge, or a level with no cases, under a design: neither case has one.",
                           "That svy and the formulas are independent of each other in their choices: both follow the rules as Fieldwork states them, so a rule both share and both get wrong is not caught.",
                           "Pyodide against svy: svy is CPython only, so a Pyodide run compares the formulas alone."],
        "agrees": not divergences and all(planted.values()),
    }


if __name__ == "__main__":
    result = run()
    RESULT.write_text(json.dumps(result, indent=2, default=float) + "\n")
    print(json.dumps({k: result[k] for k in ("check", "figuresComparedWithTheFormulas", "figuresComparedWithSvy", "svyRan", "probes", "agrees")}))
    for d in result["divergences"][:20]:
        print(d)
    sys.exit(0 if result["agrees"] else 1)
