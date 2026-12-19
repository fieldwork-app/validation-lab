"""Check 65: Pool estimates across studies, the binomial-normal model, against scipy.

Fieldwork's second pooling model: each study's events binomial on its own logit, the logits normal about the pooled
one, fitted by maximum likelihood with no correction at zero (Lin and Chu, Epidemiology 2020;31:713-717). Its rules,
read here as the specification, are the fixture's `declaredParameters.semantics`.

The reference, by other authors:

- **scipy**. Each study's integral over its random effect by `scipy.integrate.quad` at 1e-13 relative, which
  needs no choice of quadrature nodes; the maximum over the pooled logit and tau >= 0 by `scipy.optimize` (L-BFGS-B
  then Nelder-Mead); the standard error from the observed information in (mu, tau²) by central differences. I², the
  likelihood ratio test and the intervals written from the formulas in the semantics, with scipy's quantiles.

Criteria, fixed before running:

- Against scipy: the pooled logit, its standard error, tau², the intervals, I² and the test within 1e-4 relative
  (1e-6 absolute near 0). scipy's optimiser, and the differences that give its standard error, are not finer than that.
- The pooled proportion is the pooled logit's inverse, and the degrees of freedom are the studies less one, exactly.
- The same studies left out, the same groups pooled, and the same groups said to be too small to pool.

**metafor, until 2026-12-19.** `rma.glmm(measure = "PLO", method = "ML")` through lme4 was a second reference, its
figures recorded by a helper into a JSON beside this file and compared within 1e-4 relative. It agreed on every case
it could fit, at metafor 4.8.0 and lme4 2.0.1 under R 4.4.1, with one standing allowance: where a figure resting on
the fit differed by more while Fieldwork agreed with scipy and Fieldwork's log likelihood by quad was above metafor's,
the difference was metafor stopping short of the maximum rather than Fieldwork missing it -- so on this model scipy
was already the better of the two references, and the likelihood ratio test, which rests on the counts alone, was
never excused. The held figures were taken out when the lab settled that it validates in Python. They cost nothing at
run time, which made this the closest call of the nine; what decided it is that scipy computes the whole fit
independently -- the integral by quad, the maximum by optimize, the standard error from the observed information --
so metafor was corroborating a reference that was already stronger on the same cases. The agreement stands as a dated
record here.

What this cannot establish: that the binomial-normal model is the right one for a review, which is the reviewer's
judgement; the coverage of its interval, a property measured by simulation, which this does not run.

Design record: fieldwork/docs/experiments/245 (a review that pools HIV drug resistance).
"""
import json
import math
import pathlib
import platform
import sys
from datetime import datetime, timezone

import numpy as np
import scipy
from scipy import integrate, optimize, stats

from .fixtures import load_fixture

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "pool-binomial-normal-001.json"
RESULT = HERE.parent / "results" / "check-65-pool-binomial-normal.json"
REL, ABS = 1e-4, 1e-6
FIGURES = ["logit", "proportion", "se", "lower", "upper", "predictionLower", "predictionUpper", "tau2", "i2", "lrt", "lrtP"]


def expit(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def logit(p: float) -> float:
    return math.log(p / (1 - p))


def close(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return bool(abs(a - b) <= max(ABS, REL * abs(b)))


def log_likelihood(e, n, mu, tau):
    """The binomial-normal log likelihood, the binomial coefficients left out, each study's integral by quad."""
    total = 0.0
    for x, m in zip(e, n, strict=True):
        log_f = lambda u: x * (mu + tau * u) - m * np.logaddexp(0.0, mu + tau * u) - 0.5 * u * u
        if tau == 0:
            total += float(log_f(0.0))
            continue
        # The integrand's mode, so quad is told where the mass is; and its value there taken out before integrating,
        # so a study with a large total does not underflow to 0 and then to log(0).
        mode = optimize.minimize_scalar(lambda u: -log_f(u), bounds=(-50, 50), method="bounded", options={"xatol": 1e-10}).x
        top = float(log_f(mode))
        value, _ = integrate.quad(lambda u: math.exp(log_f(u) - top) / math.sqrt(2 * math.pi), -60, 60, points=[mode],
                                  epsabs=0, epsrel=1e-13, limit=500)
        total += math.log(value) + top
    return float(total)


def fit(e, n):
    """Maximum likelihood over mu and tau >= 0, and the standard error from the observed information in (mu, tau²)."""
    common = logit(sum(e) / sum(n))
    negative = lambda p: -log_likelihood(e, n, p[0], abs(p[1]))
    first = optimize.minimize(negative, [common, 0.5], method="L-BFGS-B", bounds=[(None, None), (0, None)])
    best = optimize.minimize(negative, first.x, method="Nelder-Mead",
                             options={"xatol": 1e-10, "fatol": 1e-13, "maxiter": 20000})
    mu, tau = float(best.x[0]), abs(float(best.x[1]))
    at_zero = optimize.minimize_scalar(lambda m: -log_likelihood(e, n, m, 0.0), bracket=(common - 1, common + 1))
    if -at_zero.fun >= -best.fun:
        mu, tau = float(at_zero.x), 0.0
    tau2 = tau * tau
    ll = lambda m, t2: log_likelihood(e, n, m, math.sqrt(max(t2, 0.0)))
    # STEPS OF 1e-3: quad's error, about 1e-11 on a log likelihood near 100, over h² of 1e-8 would be 1e-3 of the
    # curvature; over 1e-6 it is 1e-5, and the differences' own error, of order h², is smaller still.
    h = 1e-3
    hmm = (ll(mu + h, tau2) - 2 * ll(mu, tau2) + ll(mu - h, tau2)) / h ** 2
    if tau2 > 1e-8:
        f = min(1e-3, tau2 / 2)
        htt = (ll(mu, tau2 + f) - 2 * ll(mu, tau2) + ll(mu, tau2 - f)) / f ** 2
        hmt = (ll(mu + h, tau2 + f) - ll(mu + h, tau2 - f) - ll(mu - h, tau2 + f) + ll(mu - h, tau2 - f)) / (4 * h * f)
        se = math.sqrt(np.linalg.inv(-np.array([[hmm, hmt], [hmt, htt]]))[0, 0])
    else:
        se = math.sqrt(-1 / hmm)
    return mu, tau2, se, ll(mu, tau2)


def reference_group(studies, on_t, level):
    e = [s["events"] for s in studies]
    n = [s["total"] for s in studies]
    k = len(e)
    mu, tau2, se, ll = fit(e, n)
    alpha = 1 - level / 100
    c = stats.t.ppf(1 - alpha / 2, k - 1) if on_t else stats.norm.ppf(1 - alpha / 2)
    w = []
    for x, m in zip(e, n, strict=True):
        a = 0.5 if x == 0 or x == m else 0.0
        w.append(1 / (1 / (x + a) + 1 / (m - x + a)))
    w = np.array(w)
    typical = (k - 1) * w.sum() / (w.sum() ** 2 - (w ** 2).sum())
    pooled = sum(e) / sum(n)
    binomial = lambda x, m, p: (x * math.log(p) if x > 0 else 0.0) + ((m - x) * math.log(1 - p) if x < m else 0.0)
    lrt = max(0.0, 2 * sum(binomial(x, m, x / m) - binomial(x, m, pooled) for x, m in zip(e, n)))
    half = c * math.sqrt(tau2 + se * se)
    return {"logit": mu, "proportion": expit(mu), "df": k - 1, "se": se, "lower": mu - c * se, "upper": mu + c * se,
            "predictionLower": mu - half, "predictionUpper": mu + half, "tau2": tau2,
            "i2": tau2 / (tau2 + typical), "lrt": lrt, "lrtP": float(stats.chi2.sf(lrt, k - 1)), "logLikelihood": ll,
            "e": e, "n": n}


def groups_of(case):
    o = case["options"]
    groups, excluded = {}, []
    whole = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and float(x).is_integer() and x >= 0
    for i, r in enumerate(case["records"]):
        study = str(r.get(o["studyField"]) or "").strip() or f"row {i + 1}"
        e, n = r.get(o["eventsField"]), r.get(o["totalField"])
        if not whole(e) or not whole(n) or n == 0 or e > n:
            excluded.append(study)
            continue
        g = (str(r.get(o["groupBy"]) or "").strip() or "(none)") if o.get("groupBy") else "all"
        groups.setdefault(g, []).append({"study": study, "events": int(e), "total": int(n)})
    return groups, sorted(excluded)


def run(fixture_path: pathlib.Path = FIXTURE) -> dict:
    fixture, digest = load_fixture(fixture_path)
    level = fixture["declaredParameters"]["level"]
    inputs, outputs = fixture["input"]["cases"], fixture["output"]["cases"]
    cases = []
    same_cases = [c["name"] for c in inputs] == [c["name"] for c in outputs]
    if not same_cases:
        cases.append({"name": "the cases", "figures": [{"what": "case names", "fieldwork": [c["name"] for c in outputs],
                      "reference": [c["name"] for c in inputs], "agrees": False}], "agrees": False})
    if not inputs:
        cases.append({"name": "the cases", "figures": [{"what": "cases in the fixture", "fieldwork": 0, "reference": "at least 1",
                      "agrees": False}], "agrees": False})
    for case, out in zip(inputs, outputs, strict=True) if same_cases else []:
        groups, excluded = groups_of(case)
        figures = []
        left = sorted(e["study"] for e in out["excluded"])
        figures.append({"what": "studies left out", "fieldwork": left, "reference": excluded, "agrees": left == excluded})
        pooled = sorted(g for g, s in groups.items() if len(s) >= 2)
        labels = sorted(g["label"] for g in out["groups"])
        figures.append({"what": "groups pooled", "fieldwork": labels, "reference": pooled, "agrees": labels == pooled})
        alone = sorted((g, len(s)) for g, s in groups.items() if len(s) < 2)
        said = sorted((u["group"], u["studies"]) for u in out.get("unpooled", []))
        figures.append({"what": "groups too small to pool", "fieldwork": said, "reference": alone, "agrees": said == alone})
        for g in out["groups"]:
            if g["label"] not in pooled:
                continue
            ref = reference_group(groups[g["label"]], case["options"]["hartungKnapp"], level)
            fw = {**g, "lrt": g["lrt"], "lrtP": g["lrtP"]}
            # Fieldwork reports the intervals as proportions; the logit scale is compared.
            for name in ["lower", "upper", "predictionLower", "predictionUpper"]:
                fw[name] = None if g[name] is None else logit(g[name])
            figures.append({"what": f"{g['label']}: degrees of freedom", "fieldwork": g.get("df"), "reference": ref["df"],
                            "agrees": g.get("df") == ref["df"]})
            for name in FIGURES:
                figures.append({"what": f"{g['label']}: {name}, against scipy", "fieldwork": fw[name], "reference": ref[name],
                                "agrees": close(fw[name], ref[name])})
        cases.append({"name": case["name"], "figures": figures, "agrees": all(f["agrees"] for f in figures)})
    return {
        "check": "65-pool-binomial-normal",
        "ranAt": datetime.now(timezone.utc).isoformat(),
        "environment": {"runtime": f"{platform.python_implementation()} {platform.python_version()} on {platform.system()} {platform.machine()}",
                        "isPyodide": sys.platform == "emscripten", "scipy": scipy.__version__, "numpy": np.__version__},
        "fixture": {"id": fixture["fixtureId"], "sha256": digest, "application": fixture["application"], "operation": fixture["operation"]},
        "criterion": {"scipy": f"within {REL} relative ({ABS} absolute near 0)",
                      "studies": "the same studies left out, the same groups pooled, the same groups too small to pool",
                      "exact": "the degrees of freedom, studies less one"},
        "cases": cases,
        "notEstablished": ["That the method is right. Agreement means Fieldwork and scipy give the same numbers on these "
                           "cases; the semantics they share are not tested by their agreeing.",
                           "That the interval covers the true proportion at its stated rate, which is measured by simulation, "
                           "not run here.",
                           "That the binomial-normal model suits a review: the reviewer's judgement.",
                           "A reading by metafor. Its rma.glmm figures were compared here until 2026-12-19 and agreed on "
                           "every case it could fit; the lab now validates in Python alone, and that agreement stands as a "
                           "dated record in this notebook rather than as a figure recomputed each run."],
        "agrees": all(c["agrees"] for c in cases),
    }


if __name__ == "__main__":
    report = run()
    RESULT.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("AGREES" if report["agrees"] else "DIVERGES")
    for c in report["cases"]:
        bad = [f for f in c["figures"] if not f["agrees"]]
        print(f"  {c['name']:70} {len(c['figures']) - len(bad)}/{len(c['figures'])}")
        for f in c["figures"]:
            if f.get("note"):
                print("      note:", f["what"], "-", f["note"])
        for f in bad[:10]:
            print("    DIVERGES", f)
    print(f"Wrote {RESULT.relative_to(HERE.parent.parent)}")
