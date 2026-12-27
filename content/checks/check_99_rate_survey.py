"""Check 99: Rate under a survey's design, against svy and against the formulas.

Fieldwork's data-2: where Describe columns... names a column the sampling weight, the stratum or the cluster, Rate 0.13.0
estimates each group's rate under that design, in Fieldwork's kernel (kernel/src/survey.rs, its ratio). The survey is
Epicentre's oral cholera vaccine coverage survey, Goma, August 2022 (doi:10.5281/zenodo.12651252, CC BY 4.0), as check 89
reads it: each person weighted by their stratum's population over the people kept in it. Only the design and the counts
are in the fixture.

The rules Fieldwork states, read here as the specification (the fixture's `declaredParameters.semantics`):

- Each group's rate is R = sum w y / sum w x, its weighted numerator over its weighted denominator, times the multiplier.
- Its standard error by Taylor linearization of z = w (y - R x) / sum w x, clusters drawn with replacement, no finite
  population correction; a stratum of one cluster centred on the grand mean of every cluster's score total.
- A group estimated within the whole design; degrees of freedom the clusters less the strata holding the group.
- The 95% interval R +- t(df) se; where every record of the group counts 0 or 1 out of 1, Korn and Graubard's.
- The design effect: the variance over sum w (y - R x)^2 / sum w / (n - 1) / xbar^2, xbar = sum w x / sum w.
- A record with no usable weight, stratum or cluster is in no survey figure.

Three cases: one row per person, vaccinated out of 1, by sex (Korn and Graubard); one row per cluster and sex, the
vaccinated over the people (a ratio of counts, t); and stratum S1 cut to one cluster, by age group, with every 97th weight
blanked.

Two references:

- **svy** (Samplics, MIT), `Design(stratum, psu, wgt, singleton="center")`: `estimation.ratio(y, x, by=..., deff="wr")`,
  and for a group of 0-or-1 records out of 1, `estimation.prop(..., ci_method="korn-graubard")`. svy runs on CPython only;
  where it is not installed, as in Pyodide, only the formulas are compared, and the result says so.
- **The formulas**, written here from the rules above with numpy and scipy.

Criteria, fixed before running:

1. **Each survey figure** (rate, standard error, 95% limits, degrees of freedom, design effect, records) for each group
   and over every record, within 1e-10 relative (absolute below 1) of both references; a Korn and Graubard limit within
   1e-8.
2. **The same groups** as the references, none left out or added.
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
except ImportError:  # Pyodide: svy is CPython only.
    svy = None

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "rate-survey-goma-001.json"
RESULT = HERE.parent / "results" / "check-99-rate-survey.json"
REL, KG_REL = 1e-10, 1e-8
ALPHA = 0.05
FIGURES = ["rate", "se", "lower", "upper", "degreesOfFreedom", "designEffect", "records"]


def number(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def usable(records):
    """Each record's weight, stratum and cluster, or None where it has none to use."""
    out = []
    for r in records:
        w = number(r["weight"])
        out.append(None if w is None or w < 0 or not r["strate"] or not r["grappe"] else (w, r["strate"], r["grappe"]))
    return out


def by_formula(y, x, w, h, c, domain, multiplier):
    wd, yd, xd = np.where(domain, w, 0.0), np.where(domain, y, 0.0), np.where(domain, x, 0.0)
    held = domain & (w > 0)
    if not held.any():
        return None
    X = (wd * xd).sum()
    R = (wd * yd).sum() / X
    z = wd * (yd - R * xd) / X
    clusters = {}
    for zi, hi, ci, k in zip(z, h, c, held):
        t = clusters.setdefault((hi, ci), [hi, 0.0, False])
        t[1] += zi
        t[2] = t[2] or bool(k)
    totals = list(clusters.values())
    grand = sum(t[1] for t in totals) / len(totals)
    variance = 0.0
    for stratum in {t[0] for t in totals}:
        g = [t[1] for t in totals if t[0] == stratum]
        if len(g) == 1:
            variance += (g[0] - grand) ** 2
        else:
            m = sum(g) / len(g)
            variance += len(g) / (len(g) - 1) * sum((v - m) ** 2 for v in g)
    se = math.sqrt(variance)
    holding = [t for t in totals if t[2]]
    df = len(holding) - len({t[0] for t in holding})
    n = int(held.sum())
    W = wd.sum()
    srs = (wd * (yd - R * xd) ** 2).sum() / W / (n - 1) / (X / W) ** 2 if n > 1 else float("nan")
    deff = variance / srs if srs > 0 else None
    ones = bool(np.all(xd[held] == 1) and np.all(np.isin(yd[held], [0.0, 1.0])))
    t = stats.t.ppf(1 - ALPHA / 2, df) if df > 0 else float("nan")
    if ones and df > 0:
        if 0 < R < 1 and not se > 0:
            lower = upper = R
        else:
            n_e = n if R in (0.0, 1.0) else R * (1 - R) / se ** 2
            n_star = min(n, n_e * (stats.t.ppf(1 - ALPHA / 2, n - 1) / t) ** 2) if n > 1 else min(n, n_e)
            k = R * n_star
            lower = 0.0 if k <= 0 else stats.beta.ppf(ALPHA / 2, k, n_star - k + 1)
            upper = 1.0 if k >= n_star else stats.beta.ppf(1 - ALPHA / 2, k + 1, n_star - k)
    else:
        lower, upper = number(R - t * se), number(R + t * se)
    m = multiplier
    return {"rate": R * m, "se": se * m, "lower": None if lower is None else lower * m, "upper": None if upper is None else upper * m,
            "degreesOfFreedom": df, "designEffect": deff, "records": n, "kg": ones}


def by_svy(y, x, w, h, c, domain, multiplier, ones):
    frame = pl.DataFrame({"y": np.where(domain, y, 0.0), "x": np.where(domain, x, 0.0), "w": w, "h": h, "c": c,
                          "dom": np.where(domain, "in", "out")})
    sample = svy.Sample(frame, svy.Design(stratum="h", psu="c", wgt="w", singleton="center"))
    try:
        rows = {r["dom"]: r for r in sample.estimation.ratio("y", "x", by="dom", deff="wr").to_polars().to_dicts()}
    except svy.errors.EstimationError.ValueError:
        rows = {r["dom"]: {**r, "deff": None} for r in sample.estimation.ratio("y", "x", by="dom").to_polars().to_dicts()}
    if "in" not in rows:
        return None
    r, m = rows["in"], multiplier
    out = {"rate": r["est"] * m, "se": r["se"] * m, "lower": None if number(r["lci"]) is None else r["lci"] * m,
           "upper": None if number(r["uci"]) is None else r["uci"] * m, "degreesOfFreedom": r["df"],
           "designEffect": number(r.get("deff")), "records": r["n"]}
    if ones:
        props = sample.estimation.prop("y", by="dom", ci_method="korn-graubard").to_polars().to_dicts()
        one = [p for p in props if p["dom"] == "in" and float(p["y"]) == 1.0]
        zero = [p for p in props if p["dom"] == "in" and float(p["y"]) == 0.0]
        lo, hi = (one[0]["lci"], one[0]["uci"]) if one else (1 - zero[0]["uci"], 1 - zero[0]["lci"])
        out["lower"], out["upper"] = lo * m, hi * m
    return out


def close(a, b, rel):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= rel * max(abs(b), 1.0)


def reference_case(case):
    """Each group's figures and every record's, from both references."""
    records, o = case["records"], case["options"]
    places = usable(records)
    kept = [i for i, p in enumerate(places) if p]
    w = np.array([places[i][0] for i in kept])
    h = np.array([places[i][1] for i in kept])
    c = np.array([places[i][2] for i in kept])
    sub = [records[i] for i in kept]
    y = np.array([float(r[o["numeratorField"]]) for r in sub])
    x = np.array([float(r[o["denominatorField"]]) for r in sub])
    by = o["groupBy"]
    labels = sorted({str(r[by]) for r in records})
    groups = {}
    for g in labels + [None]:
        domain = np.ones(len(sub), bool) if g is None else np.array([str(r[by]) == g for r in sub])
        f = by_formula(y, x, w, h, c, domain, o["multiplier"])
        refs = {"the formulas": f}
        if svy is not None and f is not None:
            refs["svy"] = by_svy(y, x, w, h, c, domain, o["multiplier"], f["kg"])
        groups[g] = refs
    lonely = sorted(s for s in set(h) if len({cc for hh, cc in zip(h, c) if hh == s}) == 1)
    return {"groups": groups, "labels": labels, "leftOut": len(records) - len(kept), "lonely": lonely}


def compare(case, ref, counted=None):
    divergences, name = [], case["name"]
    ours = {("" if g["group"] == "(blank)" else g["group"]): g["survey"] for g in case["groups"]}
    if sorted(ours) != ref["labels"]:
        divergences.append({"where": f"{name} · groups", "fieldwork": sorted(ours), "reference": ref["labels"]})
    if case["leftOut"] != ref["leftOut"]:
        divergences.append({"where": f"{name} · records left out", "fieldwork": case["leftOut"], "reference": ref["leftOut"]})
    if sorted(case["lonely"]) != ref["lonely"]:
        divergences.append({"where": f"{name} · strata of one cluster", "fieldwork": case["lonely"], "reference": ref["lonely"]})
    for g, refs in ref["groups"].items():
        got = case["overall"] if g is None else ours.get(g)
        label = "every record" if g is None else g or "(blank)"
        for ref_name, want in refs.items():
            if want is None:
                continue
            if got is None or got.get("rate") is None:
                divergences.append({"where": f"{name} · {label}", "fieldwork": got, "reference": want["rate"], "against": ref_name})
                continue
            for stat in FIGURES:
                if counted is not None:
                    counted[ref_name] += 1
                rel = KG_REL if stat in ("lower", "upper") and refs["the formulas"]["kg"] else REL
                if not close(number(got.get(stat)), number(want[stat]), rel):
                    divergences.append({"where": f"{name} · {label} · {stat}", "fieldwork": got.get(stat), "reference": want[stat], "against": ref_name})
            method = got.get("intervalMethod", "")
            if refs["the formulas"]["kg"] != (method == "Korn and Graubard"):
                divergences.append({"where": f"{name} · {label} · interval method", "fieldwork": method, "reference": "Korn and Graubard" if refs["the formulas"]["kg"] else "t"})
    return divergences


def probes(cases, refs):
    """Faults planted in Fieldwork's figures, each of which the check must report."""
    def unweighted(cs):
        g = cs[1]["groups"][0]
        g["survey"]["rate"] = g["rate"]

    def wider_overall(cs):
        cs[2]["overall"]["se"] *= 1.01

    def design_df(cs):
        g = next(g for g in cs[2]["groups"] if g["survey"].get("rate") is not None)
        g["survey"]["degreesOfFreedom"] += 1

    def t_for_kg(cs):
        g = cs[0]["groups"][0]["survey"]
        g["lower"] = g["rate"] - 1.96 * g["se"]

    def deff_mean_reference(cs):
        cs[1]["groups"][0]["survey"]["designEffect"] *= 1.1

    def left_out_ignored(cs):
        cs[2]["leftOut"] = 0

    out = {}
    for name, plant in [("the unweighted rate as the survey's", unweighted), ("the overall standard error 1% wider", wider_overall),
                        ("the design's degrees of freedom for a group's", design_df),
                        ("a normal interval for a 0-or-1 proportion", t_for_kg),
                        ("the design effect against another reference", deff_mean_reference),
                        ("records left out not counted", left_out_ignored)]:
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
        "check": "99-rate-survey",
        "ranAt": datetime.now(timezone.utc).isoformat(),
        "environment": {"runtime": f"{platform.python_implementation()} {platform.python_version()} on {platform.system()} {platform.machine()}",
                        "isPyodide": sys.platform == "emscripten", "numpy": np.__version__, "scipy": __import__("scipy").__version__,
                        "svy": getattr(svy, "__version__", None) if svy else None},
        "fixture": {"id": fixture["fixtureId"], "sha256": digest, "application": fixture["application"], "operation": fixture["operation"]},
        "criterion": {"figures": f"each group's survey rate, standard error, limits, degrees of freedom, design effect and records within {REL} relative (absolute below 1) of svy and of the formulas; Korn and Graubard limits within {KG_REL}",
                      "coverage": "the same groups as the references",
                      "design": "the stratum of one cluster named, the records left out counted",
                      "probes": "every planted fault diverges"},
        "cases": [{"name": c["name"], "groups": len(c["groups"]), "records": len(c["records"])} for c in cases],
        "figuresComparedWithTheFormulas": counted["the formulas"],
        "figuresComparedWithSvy": counted["svy"],
        "svyRan": svy is not None,
        "divergences": divergences,
        "probes": planted,
        "notEstablished": ["That the Goma survey's weights are its own: the file holds each stratum's population and no weight, so each person here weighs their stratum's population over the people kept in it.",
                           "A rate per area or per person-time under a design: the cases are proportions of people.",
                           "Standardized rates under a design: Fieldwork does not estimate them.",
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
