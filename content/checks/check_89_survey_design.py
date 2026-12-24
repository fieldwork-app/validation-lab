"""Check 89: Descriptive statistics under a survey's design, against svy and against the formulas.

Fieldwork's stat-1: where Describe columns... names a column the sampling weight, the stratum or the cluster, Descriptive
statistics 0.4.0 estimates each column under that design. The figures come from Fieldwork's kernel
(kernel/src/survey.rs). The survey is Epicentre's oral cholera vaccine coverage survey, Goma, August 2022
(doi:10.5281/zenodo.12651252, CC BY 4.0): 3,258 people, 189 clusters, 8 strata, each person weighted by their
stratum's population over the people kept in it. Only the design and the five described columns are in the fixture.

The rules Fieldwork states, read here as the specification (the fixture's `declaredParameters.semantics`):

- A number's weighted mean, and a category value's weighted percent of the group's recorded values.
- The standard error by Taylor linearization, clusters drawn with replacement, no finite population correction.
- A stratum of one cluster centred on the grand mean of every cluster's score total, with no n/(n - 1).
- A group estimated within the whole design: its records keep their weights, every other usable record weighs 0.
- Degrees of freedom: the clusters less the strata that hold a record of the group with weight above 0.
- A mean's 95% interval: estimate +- t(df) se. A percent's: Korn and Graubard's, with n the group's records; where the
  percent is 0 or 100 the effective size is n before the degrees-of-freedom adjustment, and where the standard error is
  0 and the percent between, the interval is the percent itself.
- The design effect: the variance over sum w (y - ybar)^2 / sum w / (n - 1).
- A record with no usable weight, stratum or cluster is in no survey figure.

Three cases: the whole survey by sex; stratum S1 cut to one cluster, by age group, so a stratum has one cluster; and
that cut with weights and ages blanked on a few records.

Two references:

- **svy** (Samplics, MIT), `Design(stratum, psu, wgt, singleton="center")`: `estimation.mean(by=...)` with `deff="wr"`,
  and `estimation.prop(..., ci_method="korn-graubard")`. A group is an indicator column with every record kept. svy runs
  on CPython only; where it is not installed, as in Pyodide, only the formulas are compared, and the result says so.
- **The formulas**, written here from the rules above with numpy and scipy (t and beta quantiles), which also run in
  Pyodide.

Criteria, fixed before running:

1. **Each survey figure** Fieldwork gives (mean or percent, standard error, 95% limits, degrees of freedom, design effect)
   for each column, value and group, within 1e-10 relative (absolute below 1) of both references; a Korn and Graubard
   limit within 1e-8. None where a reference has none.
2. **Every figure the references give** is one Fieldwork gives: no column, value or group left out.
3. **The design said**: the stratum of one cluster named in the cut and only there, the records left out counted as the
   references count them, and Fieldwork's sentence naming both.
"""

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
FIXTURE = HERE.parent / "fixtures" / "survey-design-goma-001.json"
RESULT = HERE.parent / "results" / "check-89-survey-design.json"
REL, KG_REL = 1e-10, 1e-8
ALPHA = 0.05
FIGURES = ["estimate", "survey standard error", "survey lower 95% limit", "survey upper 95% limit",
           "survey degrees of freedom", "design effect"]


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


def by_formula(y, w, h, c, domain):
    """The estimate, its se, t limits, df, design effect and Korn and Graubard limits, from the rules as written."""
    wd = np.where(domain, w, 0.0)
    yd = np.where(domain, y, 0.0)
    total = wd.sum()
    if not total > 0:
        return None
    mean = (wd * yd).sum() / total
    z = wd * (yd - mean) / total
    clusters = {}
    for zi, hi, ci, wi in zip(z, h, c, wd):
        t = clusters.setdefault((hi, ci), [hi, 0.0, False])
        t[1] += zi
        t[2] = t[2] or wi > 0
    totals = list(clusters.values())
    grand = sum(t[1] for t in totals) / len(totals)
    variance = 0.0
    for stratum in {t[0] for t in totals}:
        held = [t[1] for t in totals if t[0] == stratum]
        if len(held) == 1:
            variance += (held[0] - grand) ** 2
        else:
            m = sum(held) / len(held)
            variance += len(held) / (len(held) - 1) * sum((x - m) ** 2 for x in held)
    se = math.sqrt(variance)
    holding = [t for t in totals if t[2]]
    df = len(holding) - len({t[0] for t in holding})
    n = int((wd > 0).sum())
    srs = (wd * (yd - mean) ** 2).sum() / total / (n - 1) if n > 1 else float("nan")
    deff = variance / srs if srs > 0 else None
    t = stats.t.ppf(1 - ALPHA / 2, df) if df > 0 else float("nan")
    lower, upper = mean - t * se, mean + t * se
    # Korn and Graubard, as NCHS applies it.
    if df > 0 and 0 <= mean <= 1 and 0 < mean < 1 and not se > 0:
        kg_lower = kg_upper = mean
    elif df > 0 and 0 <= mean <= 1:
        n_e = n if mean in (0.0, 1.0) else mean * (1 - mean) / se ** 2
        n_star = min(n, n_e * (stats.t.ppf(1 - ALPHA / 2, n - 1) / t) ** 2) if n > 1 else min(n, n_e)
        x = mean * n_star
        kg_lower = 0.0 if x <= 0 else stats.beta.ppf(ALPHA / 2, x, n_star - x + 1)
        kg_upper = 1.0 if x >= n_star else stats.beta.ppf(1 - ALPHA / 2, x + 1, n_star - x)
    else:
        kg_lower = kg_upper = None
    return {"estimate": mean, "survey standard error": se, "t": (number(lower), number(upper)),
            "kg": (kg_lower, kg_upper), "survey degrees of freedom": df, "design effect": deff}


def by_svy(y, w, h, c, domain):
    """svy's figures for the domain, every record kept and the domain an indicator."""
    frame = pl.DataFrame({"y": np.where(domain, y, 0.0), "w": w, "h": h, "c": c,
                          "dom": np.where(domain, "in", "out")})
    sample = svy.Sample(frame, svy.Design(stratum="h", psu="c", wgt="w", singleton="center"))
    # svy raises where every design effect in the call is missing, as where the group's values are all one value and
    # simple random sampling has no variance to compare with; Fieldwork gives none there, and none is taken here.
    try:
        means = {r["dom"]: r for r in sample.estimation.mean("y", by="dom", deff="wr").to_polars().to_dicts()}
    except svy.errors.EstimationError.ValueError:
        means = {r["dom"]: {**r, "deff": None} for r in sample.estimation.mean("y", by="dom").to_polars().to_dicts()}
    if "in" not in means:
        return None
    m = means["in"]
    out = {"estimate": m["est"], "survey standard error": m["se"], "t": (number(m["lci"]), number(m["uci"])),
           "survey degrees of freedom": m["df"], "design effect": number(m.get("deff")), "kg": (None, None)}
    values = set(np.unique(np.where(domain, y, 0.0)[domain]).tolist())
    if values <= {0.0, 1.0}:
        props = sample.estimation.prop("y", by="dom", ci_method="korn-graubard").to_polars().to_dicts()
        one = [r for r in props if r["dom"] == "in" and float(r["y"]) == 1.0]
        zero = [r for r in props if r["dom"] == "in" and float(r["y"]) == 0.0]
        # NONE IN THE GROUP HAS THE VALUE: svy gives the row for 0 alone, and the interval for 1 is its mirror.
        out["kg"] = (one[0]["lci"], one[0]["uci"]) if one else (1 - zero[0]["uci"], 1 - zero[0]["lci"]) if zero else ("no row", "no row")
    return out


def close(a, b, rel):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= rel * max(abs(b), 1.0)


def check_case(case, divergences, counted):
    name, records, settings = case["name"], case["records"], case["settings"]
    by = settings.get("by")
    places = usable(records)
    kept = [i for i, p in enumerate(places) if p]
    w = np.array([places[i][0] for i in kept])
    h = np.array([places[i][1] for i in kept])
    c = np.array([places[i][2] for i in kept])
    sub = [records[i] for i in kept]
    left_out = len(records) - len(kept)
    if case["design"]["leftOut"] != left_out:
        divergences.append({"where": f"{name} · records left out", "fieldwork": case["design"]["leftOut"], "reference": left_out})
    lonely = sorted(s for s in set(h) if len({cc for hh, cc in zip(h, c) if hh == s}) == 1)
    if sorted(case["design"]["lonely"]) != lonely:
        divergences.append({"where": f"{name} · strata of one cluster", "fieldwork": case["design"]["lonely"], "reference": lonely})
    # NAMED, AND SAID TO HAVE ONE CLUSTER (PR #34's review): the stratum's name alone could be any mention of it. Several
    # are listed before one "have one cluster", so the name and the words are looked for apart.
    for s in lonely:
        if f"strate {s}" not in case["sentence"] or "one cluster, centred on the overall mean" not in case["sentence"]:
            divergences.append({"where": f"{name} · the sentence", "fieldwork": case["sentence"], "reference": f"strate {s} named as having one cluster"})
    if left_out and f"{left_out} record" not in case["sentence"]:
        divergences.append({"where": f"{name} · the sentence", "fieldwork": case["sentence"], "reference": f"{left_out} records left out, said"})
    got = {}
    for r in case["fieldwork"]:
        stat = "estimate" if r["statistic"] in ("survey mean", "survey percent") else r["statistic"]
        key = (r["column"], r["value"], r["group"], stat)
        # A FIGURE GIVEN TWICE is reported, not overwritten (PR #34's review): the second would hide the first.
        if key in got:
            divergences.append({"where": f"{name} · {r['column']} {r['value']} · {r['group']} · {stat}", "fieldwork": "given twice", "reference": "once"})
        got[key] = r["number"]
    # A RECORD WITH NO VALUE IN THE BY COLUMN is a group of its own, "not recorded", as Fieldwork names it.
    groups = ["All"] + (sorted({r[by] for r in sub if r[by]}) + (["not recorded"] if any(not r[by] for r in sub) else []) if by else [])
    in_by = lambda r, group: group == "All" or (r[by] == group if group != "not recorded" else not r[by])
    expected = set()
    for column in settings["columns"]:
        numeric = column == "age"
        levels = [""] if numeric else sorted({r[column] for r in records if r[column]})
        for level in levels:
            for group in groups:
                in_group = np.array([in_by(r, group) for r in sub])
                recorded = np.array([r[column] != "" for r in sub])
                domain = in_group & recorded
                if numeric:
                    y = np.array([number(r[column]) if r[column] != "" else 0.0 for r in sub])
                else:
                    y = np.array([1.0 if r[column] == level else 0.0 for r in sub])
                refs = {"the formulas": by_formula(y, w, h, c, domain)}
                if svy is not None:
                    refs["svy"] = by_svy(y, w, h, c, domain)
                scale = 1.0 if numeric else 100.0
                for ref_name, ref in refs.items():
                    if ref is None:
                        continue
                    want = {"estimate": ref["estimate"] * scale, "survey standard error": ref["survey standard error"] * scale,
                            "survey degrees of freedom": ref["survey degrees of freedom"], "design effect": ref["design effect"]}
                    lo, hi = ref["t"] if numeric else ref["kg"]
                    if lo == "no row":
                        divergences.append({"where": f"{name} · {column} {level} · {group} · {ref_name}", "fieldwork": None, "reference": "svy gives no row for 1"})
                        continue
                    want["survey lower 95% limit"] = None if lo is None else lo * scale
                    want["survey upper 95% limit"] = None if hi is None else hi * scale
                    for stat in FIGURES:
                        key = (column, level, group, stat)
                        expected.add(key)
                        counted[ref_name] += 1
                        rel = KG_REL if (not numeric and "limit" in stat) else REL
                        if key not in got:
                            divergences.append({"where": f"{name} · {column} {level} · {group} · {stat}", "fieldwork": "not given", "reference": want[stat], "against": ref_name})
                        elif not close(number(got[key]), want[stat], rel):
                            divergences.append({"where": f"{name} · {column} {level} · {group} · {stat}", "fieldwork": got[key], "reference": want[stat], "against": ref_name})
    extra = {k for k in got if k[3] in FIGURES and got[k] is not None} - expected
    if extra:
        divergences.append({"where": f"{name} · figures no reference gives", "fieldwork": sorted(map(str, extra))[:5], "reference": []})


def run(fixture_path: pathlib.Path = FIXTURE) -> dict:
    fixture, digest = load_fixture(fixture_path)
    divergences, counted = [], {"the formulas": 0, "svy": 0}
    for case in fixture["output"]["cases"]:
        check_case(case, divergences, counted)
    return {
        "check": "89-survey-design",
        "ranAt": datetime.now(timezone.utc).isoformat(),
        "environment": {"runtime": f"{platform.python_implementation()} {platform.python_version()} on {platform.system()} {platform.machine()}",
                        "isPyodide": sys.platform == "emscripten", "numpy": np.__version__, "scipy": __import__("scipy").__version__,
                        "svy": getattr(svy, "__version__", None) if svy else None},
        "fixture": {"id": fixture["fixtureId"], "sha256": digest, "application": fixture["application"], "operation": fixture["operation"]},
        "criterion": {"figures": f"each survey figure within {REL} relative (absolute below 1) of svy and of the formulas; Korn and Graubard limits within {KG_REL}",
                      "coverage": "every column, value and group a reference gives is one Fieldwork gives",
                      "design": "the stratum of one cluster named, the records left out counted and said"},
        "cases": len(fixture["output"]["cases"]),
        "figuresComparedWithTheFormulas": counted["the formulas"],
        "figuresComparedWithSvy": counted["svy"],
        "svyRan": svy is not None,
        "divergences": divergences,
        "notEstablished": ["That the Goma survey's weights are its own: the file holds each stratum's population and no weight, so each person here weighs their stratum's population over the people kept in it.",
                           "Totals under the design, a finite population correction and levels other than 95%: Fieldwork gives none of them.",
                           "That svy and the formulas are independent of each other in their choices: both follow the rules as Fieldwork states them, so a rule both share and both get wrong is not caught.",
                           "Pyodide against svy: svy is CPython only, so a Pyodide run compares the formulas alone."],
        "agrees": not divergences,
    }


if __name__ == "__main__":
    result = run()
    RESULT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("check", "cases", "figuresComparedWithTheFormulas", "figuresComparedWithSvy", "svyRan", "agrees")}))
    for d in result["divergences"][:20]:
        print(d)
    sys.exit(0 if result["agrees"] else 1)
