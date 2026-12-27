"""Check 100: Two-by-two under a survey's design, against svy and against the formulas.

Fieldwork's data-2: where Describe columns... names a column the sampling weight, the stratum or the cluster, Two-by-two
0.13.0 adds the risk difference, the risk ratio and the odds ratio under that design, each after its unweighted one,
from Fieldwork's kernel (kernel/src/survey.rs, its contrast). The survey is Epicentre's oral cholera vaccine coverage
survey, Goma, August 2022 (doi:10.5281/zenodo.12651252, CC BY 4.0), as checks 89 and 99 read it: each person weighted by
their stratum's population over the people kept in it. Only the design and the two columns compared are in the fixture.

The rules Fieldwork states, read here as the specification (the fixture's `declaredParameters.semantics`):

- Each group's risk p_g = sum w y / W_g over the group. A record with another value in either column is in neither
  group, and keeps its place in the design.
- The scores s_g = w (y - p_g) / W_g on the group's records. The risk difference takes s1 - s0; the log risk ratio
  s1/p1 - s0/p0; the log odds ratio s1/(p1(1-p1)) - s0/(p0(1-p0)).
- Each variance by Taylor linearization, clusters with replacement, no finite population correction; a stratum of one
  cluster centred on the grand mean of every cluster's score total.
- Degrees of freedom: the clusters less the strata holding a record of either group. Intervals t(df); the ratios'
  exp(log +- t se).
- Each group's risk alone has Korn and Graubard's interval.
- A record with no usable weight, stratum or cluster is in no survey figure.

Two cases: vaccinated by sex, the whole survey; and stratum S1 cut to one cluster, the two commonest age groups compared,
every 97th weight blanked.

Two references:

- **svy** (Samplics, MIT), `Design(stratum, psu, wgt, singleton="center")`: `estimation.mean(y, by=group)` and its
  `contrast` of the difference, the log ratio and the log odds ratio; and `estimation.prop(..., ci_method="korn-graubard")`
  for each group's risk. svy runs on CPython only; where it is not installed, as in Pyodide, only the formulas are
  compared, and the result says so.
- **The formulas**, written here from the rules above with numpy and scipy.

Criteria, fixed before running:

1. **Each measure** (value, lower and upper limits) within 1e-10 relative (absolute below 1) of both references, and the
   degrees of freedom equal.
2. **Each group's risk** (risk, standard error, degrees of freedom, design effect, records) within 1e-10 of both, its
   Korn and Graubard limits within 1e-8.
3. **The design said**: the stratum of one cluster named, the records left out counted as the references count them.
4. **Every planted fault diverges.**
"""

import copy
import json
import math
import pathlib
import platform
import sys
from datetime import datetime, timezone

import numpy as np
from scipy import stats

from .fixtures import load_fixture

try:
    import polars as pl
    import svy
    from svy.estimation.contrast import estd
except ImportError:  # Pyodide: svy is CPython only.
    svy = None

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "two-by-two-survey-goma-001.json"
RESULT = HERE.parent / "results" / "check-100-two-by-two-survey.json"
REL, KG_REL = 1e-10, 1e-8
ALPHA = 0.05
SUFFIX = ", under the survey’s design"
MEASURES = ["risk difference", "risk ratio", "odds ratio"]
RISK = ["risk", "se", "lower", "upper", "degreesOfFreedom", "designEffect", "records"]


def number(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def prepare(case):
    """The records with a place in the design: weight, stratum, cluster, outcome (0 where neither) and group."""
    q = case["request"]
    kept, left = [], 0
    for r in case["records"]:
        w = number(r["weight"])
        if w is None or w < 0 or not r["strate"] or not r["grappe"]:
            left += 1
            continue
        o = r[q["outcomeColumn"]]
        y = 1.0 if o == q["caseValue"] else 0.0 if o == q["nonCaseValue"] else None
        e = r[q["exposureColumn"]]
        g = None if y is None else 1 if e == q["exposed"] else 0 if e == q["unexposed"] else None
        kept.append((w, r["strate"], r["grappe"], 0.0 if y is None else y, g))
    w = np.array([k[0] for k in kept])
    h = np.array([k[1] for k in kept])
    c = np.array([k[2] for k in kept])
    y = np.array([k[3] for k in kept])
    g = np.array([-1 if k[4] is None else k[4] for k in kept])
    return w, h, c, y, g, left


def linearized(score, h, c, held):
    """The variance of a total of scores, and the degrees of freedom of the clusters and strata `held` touches."""
    clusters = {}
    for zi, hi, ci, k in zip(score, h, c, held):
        t = clusters.setdefault((hi, ci), [hi, 0.0, False])
        t[1] += zi
        t[2] = t[2] or bool(k)
    totals = list(clusters.values())
    grand = sum(t[1] for t in totals) / len(totals)
    variance = 0.0
    for stratum in {t[0] for t in totals}:
        v = [t[1] for t in totals if t[0] == stratum]
        if len(v) == 1:
            variance += (v[0] - grand) ** 2
        else:
            m = sum(v) / len(v)
            variance += len(v) / (len(v) - 1) * sum((x - m) ** 2 for x in v)
    holding = [t for t in totals if t[2]]
    return variance, len(holding) - len({t[0] for t in holding})


def risk_by_formula(w, h, c, y, g, group):
    inside = g == group
    held = inside & (w > 0)
    W = w[inside].sum()
    p = (w * y)[inside].sum() / W
    score = np.where(inside, w * (y - p) / W, 0.0)
    variance, df = linearized(score, h, c, held)
    se = math.sqrt(variance)
    n = int(held.sum())
    srs = (w[inside] * (y[inside] - p) ** 2).sum() / W / (n - 1)
    t = stats.t.ppf(1 - ALPHA / 2, df)
    n_e = n if p in (0.0, 1.0) else p * (1 - p) / se ** 2
    n_star = min(n, n_e * (stats.t.ppf(1 - ALPHA / 2, n - 1) / t) ** 2)
    k = p * n_star
    lower = 0.0 if k <= 0 else stats.beta.ppf(ALPHA / 2, k, n_star - k + 1)
    upper = 1.0 if k >= n_star else stats.beta.ppf(1 - ALPHA / 2, k + 1, n_star - k)
    return {"risk": p, "se": se, "lower": lower, "upper": upper, "degreesOfFreedom": df,
            "designEffect": variance / srs if srs > 0 else None, "records": n}


def measures_by_formula(w, h, c, y, g):
    one, zero = g == 1, g == 0
    W1, W0 = w[one].sum(), w[zero].sum()
    p1, p0 = (w * y)[one].sum() / W1, (w * y)[zero].sum() / W0
    s1 = np.where(one, w * (y - p1) / W1, 0.0)
    s0 = np.where(zero, w * (y - p0) / W0, 0.0)
    held = (one | zero) & (w > 0)
    out = {}
    for name, value, score, log in [
            ("risk difference", p1 - p0, s1 - s0, False),
            ("risk ratio", p1 / p0, s1 / p1 - s0 / p0, True),
            ("odds ratio", (p1 / (1 - p1)) / (p0 / (1 - p0)), s1 / (p1 * (1 - p1)) - s0 / (p0 * (1 - p0)), True)]:
        variance, df = linearized(score, h, c, held)
        t = stats.t.ppf(1 - ALPHA / 2, df)
        se = math.sqrt(variance)
        centre = math.log(value) if log else value
        lo, hi = centre - t * se, centre + t * se
        out[name] = {"value": value, "lower": math.exp(lo) if log else lo, "upper": math.exp(hi) if log else hi, "degreesOfFreedom": df}
    return out


def by_svy(w, h, c, y, g):
    label = np.where(g == 1, "exposed", np.where(g == 0, "unexposed", "neither"))
    frame = pl.DataFrame({"y": y, "w": w, "h": h, "c": c, "g": label})
    sample = svy.Sample(frame, svy.Design(stratum="h", psu="c", wgt="w", singleton="center"))
    mean = sample.estimation.mean("y", by="g", deff="wr")
    rows = {r["g"]: r for r in mean.to_polars().to_dicts()}
    x, u = estd("exposed"), estd("unexposed")
    k = {r["contrast"]: r for r in mean.contrast({
        "risk difference": x - u, "risk ratio": x.log() - u.log(),
        "odds ratio": (x / (1 - x)).log() - (u / (1 - u)).log()}).to_polars().to_dicts()}
    measures = {}
    for name in MEASURES:
        r = k[name]
        log = name != "risk difference"
        f = math.exp if log else (lambda v: v)
        measures[name] = {"value": f(r["est"]), "lower": f(r["lci"]), "upper": f(r["uci"]), "degreesOfFreedom": int(r["df"])}
    props = {(p["g"], float(p["y"])): p for p in sample.estimation.prop("y", by="g", ci_method="korn-graubard").to_polars().to_dicts()}
    risks = {}
    for group, key in [(1, "exposed"), (0, "unexposed")]:
        m = rows[key]
        p = props.get((key, 1.0))
        lo, hi = (p["lci"], p["uci"]) if p else (1 - props[(key, 0.0)]["uci"], 1 - props[(key, 0.0)]["lci"])
        risks[group] = {"risk": m["est"], "se": m["se"], "lower": lo, "upper": hi, "degreesOfFreedom": m["df"],
                        "designEffect": number(m.get("deff")), "records": m["n"]}
    return measures, risks


def close(a, b, rel):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= rel * max(abs(b), 1.0)


def reference_case(case):
    w, h, c, y, g, left = prepare(case)
    refs = {"the formulas": (measures_by_formula(w, h, c, y, g), {k: risk_by_formula(w, h, c, y, g, k) for k in (1, 0)})}
    if svy is not None:
        refs["svy"] = by_svy(w, h, c, y, g)
    lonely = sorted(s for s in set(h) if len({cc for hh, cc in zip(h, c) if hh == s}) == 1)
    return {"refs": refs, "leftOut": left, "lonely": lonely}


def compare(case, ref, counted=None):
    divergences, name = [], case["name"]
    s = case["survey"]
    if s["leftOut"] != ref["leftOut"]:
        divergences.append({"where": f"{name} · records left out", "fieldwork": s["leftOut"], "reference": ref["leftOut"]})
    if sorted(s["lonely"]) != ref["lonely"]:
        divergences.append({"where": f"{name} · strata of one cluster", "fieldwork": s["lonely"], "reference": ref["lonely"]})
    ours = {e["name"].removesuffix(SUFFIX): e for e in s["estimates"]}
    for ref_name, (measures, risks) in ref["refs"].items():
        for m in MEASURES:
            got, want = ours.get(m), measures[m]
            if got is None:
                divergences.append({"where": f"{name} · {m}", "fieldwork": None, "reference": want["value"], "against": ref_name})
                continue
            for stat in ("value", "lower", "upper"):
                if counted is not None:
                    counted[ref_name] += 1
                if not close(number(got[stat]), number(want[stat]), REL):
                    divergences.append({"where": f"{name} · {m} · {stat}", "fieldwork": got[stat], "reference": want[stat], "against": ref_name})
            if counted is not None:
                counted[ref_name] += 1
            if s["degreesOfFreedom"] != want["degreesOfFreedom"] or f"t on {want['degreesOfFreedom']} degree" not in got["method"]:
                divergences.append({"where": f"{name} · {m} · degrees of freedom", "fieldwork": [s["degreesOfFreedom"], got["method"]], "reference": want["degreesOfFreedom"], "against": ref_name})
        for group, key in [(1, "exposed"), (0, "unexposed")]:
            got, want = s[key], risks[group]
            for stat in RISK:
                if counted is not None:
                    counted[ref_name] += 1
                rel = KG_REL if stat in ("lower", "upper") else REL
                if not close(number(got[stat]), number(want[stat]), rel):
                    divergences.append({"where": f"{name} · risk among {key} · {stat}", "fieldwork": got[stat], "reference": want[stat], "against": ref_name})
    return divergences


def probes(cases, refs):
    """Faults planted in Fieldwork's figures, each of which the check must report."""
    def unweighted(cs):
        est = next(e for e in cs[0]["survey"]["estimates"] if e["name"].startswith("risk ratio"))
        u = next(e for e in cs[0]["unweighted"] if e["name"] == "risk ratio")
        est["value"] = u["value"]

    def unpooled_interval(cs):
        est = next(e for e in cs[1]["survey"]["estimates"] if e["name"].startswith("risk difference"))
        est["lower"] -= 0.001

    def ratio_not_log(cs):
        est = next(e for e in cs[0]["survey"]["estimates"] if e["name"].startswith("odds ratio"))
        half = (est["upper"] - est["lower"]) / 2
        est["lower"], est["upper"] = est["value"] - half, est["value"] + half

    def design_df(cs):
        cs[1]["survey"]["degreesOfFreedom"] += 1

    def t_for_kg(cs):
        r = cs[0]["survey"]["exposed"]
        r["lower"] = r["risk"] - 1.96 * r["se"]

    def left_out_ignored(cs):
        cs[1]["survey"]["leftOut"] = 0

    out = {}
    for name, plant in [("the unweighted ratio as the design's", unweighted), ("a difference's limit moved by 0.001", unpooled_interval),
                        ("a ratio's interval not on the log scale", ratio_not_log), ("the degrees of freedom off by one", design_df),
                        ("a normal interval for a group's risk", t_for_kg), ("records left out not counted", left_out_ignored)]:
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
        "check": "100-two-by-two-survey",
        "ranAt": datetime.now(timezone.utc).isoformat(),
        "environment": {"runtime": f"{platform.python_implementation()} {platform.python_version()} on {platform.system()} {platform.machine()}",
                        "isPyodide": sys.platform == "emscripten", "numpy": np.__version__, "scipy": __import__("scipy").__version__,
                        "svy": getattr(svy, "__version__", None) if svy else None},
        "fixture": {"id": fixture["fixtureId"], "sha256": digest, "application": fixture["application"], "operation": fixture["operation"]},
        "criterion": {"measures": f"each measure's value and limits within {REL} relative (absolute below 1) of svy and of the formulas, the degrees of freedom equal",
                      "risks": f"each group's risk, standard error, degrees of freedom, design effect and records within {REL}; Korn and Graubard limits within {KG_REL}",
                      "design": "the stratum of one cluster named, the records left out counted",
                      "probes": "every planted fault diverges"},
        "cases": [{"name": c["name"], "records": len(c["records"]), "exposed": c["request"]["exposed"], "unexposed": c["request"]["unexposed"]} for c in cases],
        "figuresComparedWithTheFormulas": counted["the formulas"],
        "figuresComparedWithSvy": counted["svy"],
        "svyRan": svy is not None,
        "divergences": divergences,
        "probes": planted,
        "notEstablished": ["That the Goma survey's weights are its own: the file holds each stratum's population and no weight, so each person here weighs their stratum's population over the people kept in it.",
                           "A group with no weighted case, where a ratio has no log interval: neither case has one; the kernel's Rust tests cover it.",
                           "The Mantel-Haenszel figures, matched sets and counts under a design: Fieldwork does not estimate them.",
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
