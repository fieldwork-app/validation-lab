"""Check 71: Study design's sample sizes against formulas written here, statsmodels and epiR.

Study design 0.9.0 (Fieldwork, 2026-12-15) works out how many to study: a survey's proportion, two groups compared,
and cases and controls. The formulas are those the fixture declares; here each is written again from its source with
scipy's normal quantile, which R's qnorm matches:

- a survey's proportion (Kish): n0 = z^2 p(100-p)/e^2, n = n0/(1+n0/N), then ceil(deff n / k) in each of k
  clusters;
- two proportions, p1 and p0, r of the second group for each of the first: Kelsey et al. (1996),
  n1 = (za+zb)^2 pbar qbar (r+1)/(r d^2); Fleiss (1981), n1 = [za sqrt((r+1) pbar qbar) + zb sqrt(r p1 q1 + p0 q0)]^2
  / (r d^2); and Fleiss with continuity correction, n1/4 (1 + sqrt(1 + 2(r+1)/(n1 r |d|)))^2; the first group
  ceil(n1), the second ceil(r n1).

Criteria, fixed before running:

1. Every group size, total and per cluster equal exactly to the formulas here.
2. **Other opinions:** statsmodels' `samplesize_proportions_2indep_onetail` for Fleiss without correction (its ratio
   is the second group over the first), equal after rounding up. Where R is installed, epiR (Stevenson and others),
   asked for its unrounded sizes, which must agree within 1e-9 relative: `epi.sscohortc` for two groups (its r is the
   exposed over the unexposed, so it is given 1/r), Fleiss without correction; and `epi.sscc` for cases and controls,
   with one control a case only. At r != 1, epiR 2.0.91's `epi.sscc` inverts r in both its pooled proportion
   `Pc = (r p1 + p0)/(r + 1)` and its alternative-hypothesis variance `p1 q1 + r p0 q0` (the formula for r = cases per
   control, as in `epi.sscohortc`) while splitting `n.case = n/(1 + r)` and `n.control = r n.case` (and its own OR
   solver uses `(p1 + r p0)/(r + 1)`). That internal inversion underpowers the 4:1 case (176 cases / 704 controls gives
   71.1% power against the 80% target, vs 80.0% for Fleiss/Fieldwork/statsmodels' 211 / 844); recorded at r != 1, not a
   divergence of Fieldwork. Rounded, `epi.sscohortc` rounds the unexposed group up and multiplies by r, keeping the
   ratio exact, while unmatched `epi.sscc` and Fieldwork round each group up independently. For a survey with no
   clusters and a design effect of 1, `epi.sssimpleestb` with an absolute error uses Cochran's N - 1 correction where
   Kish's form has N: epiR's unrounded size must agree within 1e-9 relative of Cochran's formula, and the unrounded gap
   against Kish and rounded agreement are recorded.

History: the first run, 2026-12-15, found Fieldwork rounding a survey's corrected size to the nearest whole number,
as the program its formulas came from does: 1,511.38 at 99.99% became 1,511, one fewer than the margin needs, where
epiR gives 1,512. Fieldwork now rounds up, once, at the end.

What this cannot establish: that the inputs are right for the study, which are the practitioner's assumptions, every
one carried into the receipt; a matched design, a cluster-randomised one, or a test's sensitivity, none of which is
offered.

Design record: fieldwork TODO, 0.232 item 8.
"""
import json
import math
import os
import pathlib
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone

import scipy
import statsmodels
from scipy.stats import norm
from statsmodels.stats.proportion import samplesize_proportions_2indep_onetail

from .fixtures import load_fixture

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "sample-size-001.json"
RESULT = HERE.parent / "results" / "check-71-sample-size.json"


def survey(i):
    z = norm.ppf(1 - (1 - i["confidencePercent"] / 100) / 2)
    n0 = z * z * i["expectedPercent"] * (100 - i["expectedPercent"]) / i["marginPercent"] ** 2
    n = n0 / (1 + n0 / i["population"])
    cochran = n0 / (1 + (n0 - 1) / i["population"])
    per = math.ceil(i["designEffect"] * n / i["clusters"])
    return {"perCluster": per, "total": per * i["clusters"], "unrounded": n, "cochranUnrounded": cochran}


def proportions(i):
    p0, e = i["baselinePercent"] / 100, i["effect"]
    p1 = p0 * e["value"] / (1 + p0 * (e["value"] - 1)) if e["kind"] == "odds ratio" else p0 * e["value"] if e["kind"] == "risk ratio" else e["value"] / 100
    return p1, p0


def two_groups(i):
    p1, p0 = proportions(i)
    za, zb, r = norm.ppf(1 - (1 - i["confidencePercent"] / 100) / 2), norm.ppf(i["powerPercent"] / 100), i["ratio"]
    pbar = (p1 + r * p0) / (1 + r)
    d = p1 - p0
    kelsey = (za + zb) ** 2 * pbar * (1 - pbar) * (r + 1) / (r * d * d)
    fleiss = (za * math.sqrt((r + 1) * pbar * (1 - pbar)) + zb * math.sqrt(r * p1 * (1 - p1) + p0 * (1 - p0))) ** 2 / (r * d * d)
    cc = fleiss / 4 * (1 + math.sqrt(1 + 2 * (r + 1) / (fleiss * r * abs(d)))) ** 2
    return [{"method": m, "first": math.ceil(raw), "second": math.ceil(raw * r), "total": math.ceil(raw) + math.ceil(raw * r),
             "unrounded": [raw, raw * r]}
            for m, raw in (("Kelsey", kelsey), ("Fleiss", fleiss), ("Fleiss with continuity correction", cc))]


def rounded(rows):
    return [{k: v for k, v in m.items() if k != "unrounded"} for m in rows]


def close(a, b):
    return all(abs(x - y) <= 1e-9 * max(1.0, abs(y)) for x, y in zip(a, b))


def epir(args):
    if sys.platform == "emscripten":
        return {"status": "not available", "reason": "the browser kernel has no R"}
    if not shutil.which("Rscript"):
        return {"status": "not available", "reason": "Rscript is not installed"}
    try:
        out = subprocess.run(["Rscript", str(HERE / "epir_sample_size.R"), *[str(a) for a in args]], capture_output=True,
                             text=True, timeout=120, env={**os.environ, "LANGUAGE": "en"})
    except subprocess.TimeoutExpired:
        return {"status": "failed", "reason": "epir_sample_size.R took longer than 120 s"}
    if out.returncode == 3:
        return {"status": "not available", "reason": out.stdout.strip()}
    if out.returncode != 0:
        err = [line.strip() for line in out.stderr.splitlines() if line.strip()]
        return {"status": "failed", "reason": " ".join(err[-3:]) or f"exit {out.returncode}"}
    words = out.stdout.split()
    return {"status": "answered", "values": [float(w) for w in words[:-1]], "epiR": words[-1]}


def run(fixture_path=FIXTURE):
    fixture, digest = load_fixture(fixture_path)
    divergences, surveys, groups = [], [], []
    for i, got in zip(fixture["input"]["surveys"], fixture["output"]["surveys"], strict=True):
        want = survey(i)
        ok = got["total"] == want["total"] and got["perCluster"] == want["perCluster"]
        entry = {"inputs": i, "fieldwork": {"total": got["total"], "perCluster": got["perCluster"]},
                 "here": {k: v for k, v in want.items() if k != "cochranUnrounded"}, "agrees": ok}
        if i["clusters"] == 1 and i["designEffect"] == 1:
            op = epir(["survey", i["population"], i["expectedPercent"] / 100, i["marginPercent"] / 100, i["confidencePercent"] / 100])
            entry["epiR"] = op
            if op["status"] == "answered":
                entry["agreesWithEpiR"] = close(op["values"][:1], [want["cochranUnrounded"]])
                entry["roundedMatchesEpiR"] = math.ceil(op["values"][0]) == got["total"]
                entry["unroundedGap"] = op["values"][0] - want["unrounded"]
                ok = ok and entry["agreesWithEpiR"]
            elif op["status"] == "failed":
                ok = False
        entry["agrees"] = ok
        surveys.append(entry)
        if not ok:
            divergences.append({"what": "survey", **entry})
    for case, got in zip(fixture["input"]["groups"], fixture["output"]["groups"], strict=True):
        i, kind = case["inputs"], case["kind"]
        want = two_groups(i)
        ok = got["methods"] == rounded(want)
        p1, p0 = proportions(i)
        conf, power, r = i["confidencePercent"] / 100, i["powerPercent"] / 100, i["ratio"]
        sm = math.ceil(samplesize_proportions_2indep_onetail(p1 - p0, p0, power, ratio=r, alpha=1 - conf, alternative="two-sided"))
        fleiss = next(m for m in want if m["method"] == "Fleiss")
        entry = {"kind": kind, "inputs": i, "fieldwork": got["methods"], "here": want, "statsmodelsFleissFirst": sm,
                 "agreesWithStatsmodels": sm == fleiss["first"]}
        ok = ok and entry["agreesWithStatsmodels"]
        if kind == "two-groups":
            op = epir(["cohort", p1, p0, power, 1 / r, conf])
            entry["epiR"] = op
            if op["status"] == "answered":
                entry["agreesWithEpiR"] = close(op["values"][:2], fleiss["unrounded"])
                ok = ok and entry["agreesWithEpiR"]
            elif op["status"] == "failed":
                ok = False
        else:
            op = epir(["casecontrol", i["effect"]["value"] if i["effect"]["kind"] == "odds ratio" else p1 * (1 - p0) / (p0 * (1 - p1)), p0, power, r, conf])
            entry["epiR"] = op
            if op["status"] == "answered":
                same = close(op["values"][:2], fleiss["unrounded"])
                if r == 1:
                    entry["agreesWithEpiR"] = same
                    ok = ok and same
                else:
                    entry["epiRInvertedRatio"] = {"epiR": op["values"][:2], "fleiss": fleiss["unrounded"], "same": same}
            elif op["status"] == "failed":
                ok = False
        entry["agrees"] = ok
        groups.append(entry)
        if not ok:
            divergences.append({"what": kind, **entry})
    report = {"check": "71-sample-size", "fixture": fixture["fixtureId"], "fixtureDigest": digest,
              "release": fixture["operation"]["release"], "agrees": not divergences, "surveys": surveys, "groups": groups,
              "divergences": divergences,
              "environment": {"python": platform.python_version(), "scipy": scipy.__version__, "statsmodels": statsmodels.__version__},
              "ranAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "notEstablished": ["That the inputs are right for the study: they are the practitioner's assumptions, each carried into the receipt.",
                                 "A matched design, a cluster-randomised one, or a test's sensitivity: none is offered."]}
    if sys.platform != "emscripten":
        RESULT.parent.mkdir(parents=True, exist_ok=True)
        RESULT.write_text(json.dumps(report, indent=1) + "\n")
    return report


if __name__ == "__main__":
    rep = run()
    print("agrees:", rep["agrees"])
    for d in rep["divergences"]:
        print(" ", d)
