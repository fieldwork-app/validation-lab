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
   with one control a case only. At more than one, epi.sscc weights the controls' variance by r where Fleiss weights
   the cases' (read in epiR 2.0.91's code), so the two differ by design: recorded, not a divergence. Rounded, epiR
   rounds the second group up and multiplies it by r, keeping the ratio exact; Fieldwork rounds each group up. For a
   survey with no clusters and a design effect of 1, `epi.sssimpleestb` with an absolute error, equal after rounding
   up: it corrects with N - 1 (Cochran) where Kish's form has N, and the unrounded gap is recorded.

History: the first run, 2026-12-15, found Fieldwork rounding a survey's corrected size to the nearest whole number,
as the program its formulas came from does: 1,511.38 at 99.99% became 1,511, one fewer than the margin needs, where
epiR gives 1,512. Fieldwork now rounds up, once, at the end.

**Asks that have no answer.** Since 2026-12-16 Study design refuses three asks it used to answer with a number, and the
fixture records the refusal for each (PR #60 review). Three are arithmetic and are checked as such: a power at or below
(100 - c)/2, where za + zb is not positive and Kelsey asked for no one at all; and a risk ratio whose p1 = p0 RR is
above 1. The fourth, a case-control study asked for a risk ratio, is a property of the design — cases and controls are
sampled by outcome, so the exposure odds are estimable and the risks are not — and what is checked there is that the
ask is refused and the message says what to state instead.

A survey whose total exceeds its population is reported with a flag rather than refused: the finite correction holds n
under N, but a design effect and rounding each cluster up can still ask for more people than there are. The last survey
case is one, and the flag is recomputed here.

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
    per = math.ceil(i["designEffect"] * n / i["clusters"])
    total = per * i["clusters"]
    # BEYOND THE POPULATION: the correction holds n under N, but a design effect and rounding each cluster up need not.
    return {"perCluster": per, "total": total, "unrounded": n,
            **({"beyondPopulation": True} if total > i["population"] else {})}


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


def why_refused(kind, i):
    """What an independent reading finds wrong with an ask, from the declared formulas alone.

    Three of the four are arithmetic and are checked as such. The fourth, a case-control study asked for a risk ratio,
    is a matter of what the design can estimate: cases and controls are sampled by their outcome, so the exposure odds
    are estimable and the risks are not. Nothing is recomputed for it; what is checked is that Fieldwork refuses, and
    that the message says what to state instead.
    """
    if kind == "case-control" and i["effect"]["kind"] == "risk ratio":
        return {"finding": "a design that cannot estimate a risk ratio",
                "arithmetic": False,
                "detail": "cases and controls are sampled by outcome, so the exposure odds are estimable, not the risks"}
    za = norm.ppf(1 - (1 - i["confidencePercent"] / 100) / 2)
    zb = norm.ppf(i["powerPercent"] / 100)
    if za + zb <= 0:
        return {"finding": "za + zb is not positive, so the formulas ask for no one at all",
                "arithmetic": True, "za": za, "zb": zb, "sum": za + zb}
    p1, p0 = proportions(i)
    if not 0 < p1 < 1:
        return {"finding": "p1 is not a proportion", "arithmetic": True, "p1": p1, "p0": p0}
    return {"finding": "nothing: this ask has an answer here", "arithmetic": True}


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
    for i, got in zip(fixture["input"]["surveys"], fixture["output"]["surveys"]):
        want = survey(i)
        ok = got["total"] == want["total"] and got["perCluster"] == want["perCluster"] \
            and bool(got.get("beyondPopulation")) == bool(want.get("beyondPopulation"))
        entry = {"inputs": i, "fieldwork": {"total": got["total"], "perCluster": got["perCluster"],
                                            "beyondPopulation": bool(got.get("beyondPopulation"))},
                 "here": want, "agrees": ok}
        if i["clusters"] == 1 and i["designEffect"] == 1:
            op = epir(["survey", i["population"], i["expectedPercent"] / 100, i["marginPercent"] / 100, i["confidencePercent"] / 100])
            entry["epiR"] = op
            if op["status"] == "answered":
                entry["agreesWithEpiR"] = math.ceil(op["values"][0]) == got["total"]
                entry["unroundedGap"] = op["values"][0] - want["unrounded"]
                ok = ok and entry["agreesWithEpiR"]
            elif op["status"] == "failed":
                ok = False
        entry["agrees"] = ok
        surveys.append(entry)
        if not ok:
            divergences.append({"what": "survey", **entry})
    for case, got in zip(fixture["input"]["groups"], fixture["output"]["groups"]):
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
                    entry["epiRWeightsControls"] = {"epiR": op["values"][:2], "fleiss": fleiss["unrounded"], "same": same}
            elif op["status"] == "failed":
                ok = False
        entry["agrees"] = ok
        groups.append(entry)
        if not ok:
            divergences.append({"what": kind, **entry})
    refused = []
    for ask, answer in zip(fixture["input"].get("refusedAsks", []), fixture["output"].get("refusedAsks", []), strict=True):
        here = why_refused(ask["kind"], ask["inputs"])
        ok = bool(answer["refusal"]) and not here["finding"].startswith("nothing")
        entry = {"name": ask["name"], "kind": ask["kind"], "inputs": ask["inputs"], "refusal": answer["refusal"],
                 "here": here, "agrees": ok}
        if not here["arithmetic"]:
            # THE WORDING IS THE WHOLE CHECK where nothing is recomputed (PR #10 review, 2026-12-16): a refusal that
            # does not name what to state instead leaves the practitioner with no way forward, so it is read for that.
            said = (answer["refusal"] or "").lower()
            entry["saysWhatToState"] = {"oddsRatio": "odds ratio" in said, "percentExposed": "percent" in said}
            ok = ok and all(entry["saysWhatToState"].values())
            entry["agrees"] = ok
        refused.append(entry)
        if not ok:
            divergences.append({"what": "a refused ask", **entry})
    report = {"check": "71-sample-size", "fixture": {"id": fixture["fixtureId"], "sha256": digest, "application": fixture["application"],
                          "operation": fixture["operation"]},
              "release": fixture["operation"]["release"], "agrees": not divergences, "surveys": surveys, "groups": groups,
              "refusedAsks": refused,
              "divergences": divergences,
              "environment": {"python": platform.python_version(), "scipy": scipy.__version__, "statsmodels": statsmodels.__version__},
              "ranAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "notEstablished": ["That the inputs are right for the study: they are the practitioner's assumptions, each carried into the receipt.",
                                 "A matched design, a cluster-randomised one, or a test's sensitivity: none is offered.",
                                 "That a case-control study cannot detect a risk ratio: that is a property of the design, taken "
                                 "as read here, and what is checked is that Fieldwork refuses and says what to state instead.",
                                 "What a study should do when the total exceeds the population: Fieldwork reports it and says so; "
                                 "whether to census everyone instead is the practitioner's call."]}
    if sys.platform != "emscripten":
        RESULT.parent.mkdir(parents=True, exist_ok=True)
        RESULT.write_text(json.dumps(report, indent=1) + "\n")
    return report


if __name__ == "__main__":
    rep = run()
    print("agrees:", rep["agrees"])
    for d in rep["divergences"]:
        print(" ", d)
    for a in rep.get("refusedAsks", []):
        print(" ", a["name"], "->", a["here"]["finding"], "| refusal:", a["refusal"])
