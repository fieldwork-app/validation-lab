"""Check 58: Two-by-two's strata and matched pairs against statsmodels, scipy, and Greenland and Robins' formula.

Two-by-two 0.9.0 stratifies by a third column and reads matched pairs (Fieldwork experiment 237, steps 2 and 3). Here
each stratum's four cells are counted again from the fixture's rows, and the figures across them recomputed:

- The Mantel-Haenszel odds ratio and its interval (Robins, Breslow and Greenland), the Mantel-Haenszel risk ratio, the
  Mantel-Haenszel chi-square uncorrected and corrected, and Breslow-Day's test with and without Tarone's correction:
  statsmodels' `StratifiedTable`.
- **The Mantel-Haenszel risk ratio's interval**, which statsmodels does not compute: written here from Greenland and
  Robins (1985), the variance of the log ratio as

      sum_i (n1_i n0_i m1_i - a_i c_i N_i) / N_i^2
      ---------------------------------------------------
      (sum_i a_i n0_i / N_i) (sum_i c_i n1_i / N_i)

  with n1 = a + b, n0 = c + d, m1 = a + c and N the stratum's total. Written from the paper, not from Fieldwork's code,
  so it catches a slip in Fieldwork's arithmetic; a misreading of the paper both sides share it cannot catch.
- The matched odds ratio's exact interval: scipy's beta distribution on the case-only pairs among the discordant ones
  (Clopper and Pearson), turned into an odds; McNemar's tests and the exact p: statsmodels' `mcnemar`; the mid-P p:
  scipy's binomial distribution.

Criteria, fixed before running:

1. **The cells**: each stratum's, and the pairs', counted here equal Fieldwork's exactly.
2. **Each estimate, bound, statistic and p** within 1e-9 relative of statsmodels and scipy, over the strata the two
   stratum rules below keep.
3. **The risk ratio's interval** within 1e-9 relative of the formula written here.
4. **More opinions, where R is installed:** epiR's `epi.2by2` (Stevenson and others) and metafor's `rma.mh`
   (Viechtbauer), each given every stratum with no rule applied, for the Mantel-Haenszel risk ratio and its interval;
   metafor also for Breslow-Day, with and without Tarone's correction. Each that answers within 1e-6 relative of
   Fieldwork. One that fails is recorded with R's own error, never as "not available"; a case for which neither
   answers diverges. "Not available" means only that R, or the package, is not installed, as in the browser.

THE TWO STRATUM RULES, and where they come from (added 2026-12-13, audit lab-checks-hardening, hardening-2):

- **The Mantel-Haenszel figures read every stratum with someone in each group.** No reference was cited for it and
  none is needed: a stratum with an empty group adds 0 to every sum in the Mantel-Haenszel odds ratio, risk ratio,
  their variances and the chi-square, apart from the chi-square's variance term, where a stratum of one subject divides
  by N - 1 = 0. So the check also computes every figure over all the strata, with no rule, and records whether the rule
  changes it (`strataRules` in the result). epiR and metafor are given all the strata.
- **Breslow-Day reads only the strata that also hold a case and a non-case**, and needs two of them. The SAS/STAT
  User's Guide, PROC FREQ, Breslow-Day Test (open online), states the same: "The summation does not include any table
  with a zero row or column." It does not say whether a left-out table counts in the degrees of freedom. metafor's
  rma.mh, read in its code, sets aside the same strata and counts only those kept. No published paper stating the rule
  was found from an open source.
- **What agrees by construction.** The Breslow-Day rule was first written in this check (lab commit a42424f, its first
  run), and Fieldwork then adopted it. statsmodels is given only the strata the rule keeps. So Fieldwork's Breslow-Day
  figures agree with statsmodels' by construction: that agreement tests the arithmetic, not the rule. metafor, given
  every stratum, is the reading that is not by construction.

What this cannot establish: a misreading of Greenland and Robins shared by both sides, and by metafor, whose risk
ratio's variance is the same formula; that the strata named are the right ones to adjust for, which is the
practitioner's judgement; how either rule should treat a stratum the fixture does not hold.

Design record: fieldwork/docs/experiments/237-tests-inside-two-by-two.md
"""
import json
import math
import pathlib
import platform
import sys
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
import scipy
import statsmodels
from scipy.stats import beta, binom, norm
from statsmodels.stats.contingency_tables import StratifiedTable, mcnemar

from .fixtures import load_fixture

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "two-by-two-strata-001.json"
RESULT = HERE.parent / "results" / "check-58-two-by-two-strata.json"
REL = 1e-9


def near(a, b):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= REL * max(1.0, abs(b))


def greenland_robins(tables, level):
    """The Mantel-Haenszel risk ratio and its interval, from Greenland and Robins (1985)."""
    num = den = var_num = 0.0
    for a, b, c, d in tables:
        n1, n0, m1, n = a + b, c + d, a + c, a + b + c + d
        if n == 0:
            continue
        num += a * n0 / n
        den += c * n1 / n
        var_num += (n1 * n0 * m1 - a * c * n) / n ** 2
    rr = num / den
    se = math.sqrt(var_num / (num * den))
    z = norm.ppf(1 - (1 - level) / 2)
    return rr, rr * math.exp(-z * se), rr * math.exp(z * se)


def r_opinion(script, tables, level):
    """An R script's answer for these strata: {"status": "answered", "values": [...]}; "failed", with R's own error;
    or "not available", with the reason, where there is no R or the package is not installed. A failure is never
    reported as "not available" (audit lab-checks-hardening, hardening-1)."""
    import os
    import shutil
    import subprocess
    if sys.platform == "emscripten":
        return {"status": "not available", "reason": "the browser kernel has no R"}
    if not shutil.which("Rscript"):
        return {"status": "not available", "reason": "Rscript is not installed"}
    try:
        out = subprocess.run(["Rscript", str(HERE / script), f"{level * 100:.10g}"], input="\n".join(",".join(str(v) for v in t) for t in tables),
                             capture_output=True, text=True, timeout=120, env={**os.environ, "LANGUAGE": "en"})
    except subprocess.TimeoutExpired:
        return {"status": "failed", "reason": f"{script} took longer than 120 s"}
    if out.returncode == 3:
        return {"status": "not available", "reason": out.stdout.strip()}
    if out.returncode != 0:
        err = [line.strip() for line in out.stderr.splitlines()]
        start = next((i for i, line in enumerate(err) if line.startswith("Error")), 0)
        keep = [line for line in err[start:] if line and not line.startswith(("In addition", "Execution halted"))][:3]
        return {"status": "failed", "reason": " ".join(keep) or f"exit {out.returncode}"}
    return {"status": "answered", "values": out.stdout.split()}


def num(v):
    return None if v == "NA" else float(v)


def epir(tables, level):
    """epiR's Mantel-Haenszel risk ratio and interval for these strata, at the case's declared level."""
    r = r_opinion("epir_mh.R", tables, level)
    if r["status"] != "answered":
        return r
    est, lo, hi, version = r["values"][:4]
    return {"status": "answered", "value": float(est), "lower": float(lo), "upper": float(hi), "epiR": version}


def metafor(tables, level):
    """metafor's Mantel-Haenszel risk ratio and interval, and its Breslow-Day test, for these strata, at the case's
    declared level."""
    r = r_opinion("metafor_mh.R", tables, level)
    if r["status"] != "answered":
        return r
    v = r["values"]
    return {"status": "answered", "value": num(v[0]), "lower": num(v[1]), "upper": num(v[2]),
            "breslowDay": [num(v[3]), num(v[4])], "breslowDayTarone": [num(v[5]), num(v[6])],
            "strataInBreslowDay": int(v[7]), "metafor": v[8]}


def near6(a, b):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= 1e-6 * max(1.0, abs(b))


def stratum_cells(rows, case):
    """Each stratum's a, b, c, d, counted here from the rows: one per row in a line list, the row's value otherwise."""
    d = case["declared"]
    cells = defaultdict(lambda: [0, 0, 0, 0])
    for row in rows:
        k = row["key"]
        s = str(k.get(d["stratumColumn"], "")).strip()
        e, o = k.get(d["exposureColumn"]), k.get(d["outcomeColumn"])
        if not s or e not in (d["exposed"], d["unexposed"]) or o not in (d["caseValue"], d["nonCaseValue"]):
            continue
        i = (0 if e == d["exposed"] else 2) + (0 if o == d["caseValue"] else 1)
        cells[s][i] += 1 if d.get("rowsAreSubjects") else row["value"]
    return {s: tuple(v) for s, v in cells.items()}


def pairs_of(rows, d):
    sets = defaultdict(list)
    for row in rows:
        s = str(row["key"].get(d["matchColumn"], "")).strip()
        if s:
            sets[s].append(row["key"])
    both = case_only = control_only = neither = 0
    for members in sets.values():
        e = [str(m.get(d["exposureColumn"], "")).strip() for m in members]
        o = [str(m.get(d["outcomeColumn"], "")).strip() for m in members]
        if any(not v for v in e + o) or any(v not in (d["exposed"], d["unexposed"]) for v in e) \
                or any(v not in (d["caseValue"], d["nonCaseValue"]) for v in o):
            continue
        if o.count(d["caseValue"]) != 1 or len(o) != 2:
            continue
        ce = e[o.index(d["caseValue"])] == d["exposed"]
        ke = e[o.index(d["nonCaseValue"])] == d["exposed"]
        both += ce and ke
        case_only += ce and not ke
        control_only += ke and not ce
        neither += not ce and not ke
    return {"both": both, "caseOnly": case_only, "controlOnly": control_only, "neither": neither}


def run(fixture_path: pathlib.Path = FIXTURE) -> dict:
    fixture, digest = load_fixture(fixture_path)
    divergences, cases = [], []
    for case in fixture["output"]["cases"]:
        rows = fixture["input"][case["name"]]
        out, level = case["fieldwork"], case["declared"]["level"] / 100
        got, want = {}, {}
        if case["kind"] == "strata":
            cells = stratum_cells(rows, case)
            same_cells = {s["value"]: tuple(s["cells"]) for s in out["strata"]} == cells
            if not same_cells:
                divergences.append({"case": case["name"], "what": "strata cells", "fieldwork": out["strata"], "counted": cells})
            # WHICH STRATA EACH FIGURE READS. The Mantel-Haenszel figures, every stratum with someone in each group: one
            # where everyone is a case still counts in the risk ratio (Copilot's review of PR #16, which this check
            # first missed by setting such strata aside too). Breslow-Day, only those also holding a case and a
            # non-case. statsmodels sets neither aside and returns no number where a stratum has one subject.
            groups = [t for t in cells.values() if t[0] + t[1] and t[2] + t[3]]
            holding = [t for t in groups if t[0] + t[2] and t[1] + t[3]]
            t = StratifiedTable([np.array([[a, b], [c, d]], dtype=float) for a, b, c, d in groups])
            th = StratifiedTable([np.array([[a, b], [c, d]], dtype=float) for a, b, c, d in holding])
            lo, hi = t.oddsratio_pooled_confint(alpha=1 - level)
            rr, rr_lo, rr_hi = greenland_robins(groups, level)
            # MORE OPINIONS, GIVEN EVERY STRATUM: neither the check's rules nor Fieldwork's reach them.
            every = list(cells.values())
            fw_rr = next(e for e in out["estimates"] if e["name"] == "risk ratio, Mantel-Haenszel")
            fw_tests = {t_["name"]: [t_["statistic"], t_["twoTailed"]] for t_ in out["tests"]}
            opinions = {"epiR": epir(every, level), "metafor": metafor(every, level)}
            for who, op in opinions.items():
                if op["status"] != "answered":
                    continue
                pairs = [(fw_rr["value"], op["value"]), (fw_rr["lower"], op["lower"]), (fw_rr["upper"], op["upper"])]
                if who == "metafor":
                    # metafor gives a statistic and no p where it keeps fewer than two strata; Fieldwork gives neither.
                    few = op["strataInBreslowDay"] < 2
                    for name, key in [("Breslow-Day, odds ratios alike across strata", "breslowDay"),
                                      ("Breslow-Day-Tarone, odds ratios alike across strata", "breslowDayTarone")]:
                        pairs += list(zip(fw_tests.get(name, [None, None]), [None, None] if few else op[key]))
                op["agrees"] = all(near6(x, y) for x, y in pairs)
                if not op["agrees"]:
                    divergences.append({"case": case["name"], "what": f"against {who}", "fieldwork": [x for x, _ in pairs],
                                        who: [y for _, y in pairs]})
            r_installed = any(op["status"] != "not available" for op in opinions.values())
            if r_installed and not any(op["status"] == "answered" for op in opinions.values()):
                divergences.append({"case": case["name"], "what": "no opinion from R answered",
                                    "reasons": {w: op.get("reason") for w, op in opinions.items()}})
            case_third = opinions
            # WHAT EACH RULE CHANGES: the same figures over every stratum, no rule applied. Recorded, not a criterion.
            rules = {}
            try:
                ta = StratifiedTable([np.array([[a, b], [c, d]], dtype=float) for a, b, c, d in every])
                with np.errstate(all="ignore"):
                    alls = {"odds ratio, Mantel-Haenszel": [ta.oddsratio_pooled, *ta.oddsratio_pooled_confint(alpha=1 - level)],
                            "risk ratio, Mantel-Haenszel": list(greenland_robins(every, level)),
                            "chi-square, Mantel-Haenszel, across strata": [ta.test_null_odds(correction=False).statistic,
                                                                         ta.test_null_odds(correction=False).pvalue],
                            "Breslow-Day, odds ratios alike across strata": [ta.test_equal_odds(adjust=False).statistic,
                                                                            ta.test_equal_odds(adjust=False).pvalue]}
            except Exception as exc:  # recorded, never a verdict: the ruled figures are the ones compared
                alls = {"error": f"{type(exc).__name__}: {exc}"}
            for name, values in alls.items():
                if name == "error":
                    rules["error"] = values
                    continue
                values = [None if v is None or not math.isfinite(float(v)) else float(v) for v in values]
                rules[name] = {"everyStratum": values}
            rules["strata"] = {"all": len(every), "someoneInEachGroup": len(groups), "alsoACaseAndANonCase": len(holding)}
            case_rules = {"noRule": rules}
            u, k = t.test_null_odds(correction=False), t.test_null_odds(correction=True)
            bd, bdt = th.test_equal_odds(adjust=False), th.test_equal_odds(adjust=True)
            want = {"odds ratio, Mantel-Haenszel": [t.oddsratio_pooled, lo, hi],
                    "risk ratio, Mantel-Haenszel": [rr, rr_lo, rr_hi],
                    "statsmodels risk ratio": [t.riskratio_pooled],
                    "chi-square, Mantel-Haenszel, across strata": [u.statistic, u.pvalue],
                    "chi-square, Mantel-Haenszel, across strata, corrected": [k.statistic, k.pvalue],
                    # BRESLOW-DAY COMPARES STRATA: with fewer than two holding a comparison there is nothing to compare,
                    # and no value is expected (statsmodels returns 0 with no p value there).
                    "Breslow-Day, odds ratios alike across strata": [bd.statistic, bd.pvalue] if len(holding) > 1 else [None, None],
                    "Breslow-Day-Tarone, odds ratios alike across strata": [bdt.statistic, bdt.pvalue] if len(holding) > 1 else [None, None]}
            got = {**{e["name"]: [e["value"], e["lower"], e["upper"]] for e in out["estimates"]},
                   "statsmodels risk ratio": [next(e["value"] for e in out["estimates"] if e["name"] == "risk ratio, Mantel-Haenszel")],
                   **{t_["name"]: [t_["statistic"], t_["twoTailed"]] for t_ in out["tests"]}}
        else:
            case_third = None
            case_rules = None
            pairs = pairs_of(rows, case["declared"])
            if pairs != out["pairs"]:
                divergences.append({"case": case["name"], "what": "pairs", "fieldwork": out["pairs"], "counted": pairs})
            b, c = pairs["caseOnly"], pairs["controlOnly"]
            n = b + c
            table = [[pairs["both"], b], [c, pairs["neither"]]]
            u, k, e = mcnemar(table, exact=False, correction=False), mcnemar(table, exact=False, correction=True), mcnemar(table, exact=True)
            plo, phi = beta.ppf(0.025, b, n - b + 1), beta.ppf(0.975, b + 1, n - b)
            mid = 2 * min(binom.cdf(b - 1, n, 0.5) + 0.5 * binom.pmf(b, n, 0.5), binom.sf(b, n, 0.5) + 0.5 * binom.pmf(b, n, 0.5))
            want = {"odds ratio, matched pairs": [b / c, plo / (1 - plo), phi / (1 - phi)],
                    "McNemar, uncorrected": [u.statistic, u.pvalue], "McNemar, corrected": [k.statistic, k.pvalue],
                    "exact, matched pairs": [None, e.pvalue], "mid-P exact, matched pairs": [None, mid]}
            got = {**{x["name"]: [x["value"], x["lower"], x["upper"]] for x in out["estimates"]},
                   **{x["name"]: [x["statistic"], x["twoTailed"]] for x in out["tests"]}}
        figures = []
        for name, values in want.items():
            mine = got.get(name)
            ok = mine is not None and len(mine) == len(values) and all(near(m, float(v) if v is not None else None) for m, v in zip(mine, values))
            figures.append({"name": name, "fieldwork": mine, "independent": [None if v is None else float(v) for v in values], "agrees": ok})
            if not ok:
                divergences.append({"case": case["name"], "what": name, "fieldwork": mine, "independent": figures[-1]["independent"]})
        if case["kind"] == "strata":
            for name, values in want.items():
                if name in case_rules["noRule"]:
                    ruled_values = [None if v is None else float(v) for v in values]
                    every_values = case_rules["noRule"][name]["everyStratum"]
                    case_rules["noRule"][name]["ruleChangesIt"] = not (len(every_values) == len(ruled_values) and all(
                        near(e, r) for e, r in zip(every_values, ruled_values)))
        cases.append({"name": case["name"], "kind": case["kind"], "figures": figures,
                      **({"opinionsFromR": case_third, "strataRules": case_rules["noRule"]} if case["kind"] == "strata" else {})})
    return {
        "check": "58-two-by-two-strata",
        "ranAt": datetime.now(timezone.utc).isoformat(),
        "environment": {"runtime": f"{platform.python_implementation()} {platform.python_version()} on {platform.system()} {platform.machine()}",
                        "isPyodide": sys.platform == "emscripten", "scipy": scipy.__version__, "statsmodels": statsmodels.__version__},
        "fixture": {"id": fixture["fixtureId"], "sha256": digest, "application": fixture["application"], "operation": fixture["operation"]},
        "criterion": {"cells": "each stratum's cells and the pairs, counted here, equal exactly",
                      "figures": f"each estimate, bound, statistic and p within {REL} relative of statsmodels and scipy",
                      "riskRatioInterval": f"within {REL} relative of Greenland and Robins (1985), written here",
                      "opinionsFromR": "where R is installed, epiR and metafor given every stratum, each that answers within 1e-6 "
                                       "relative; a failure is recorded with R's error; a case neither answers diverges"},
        "strataRules": {
            "mantelHaenszel": "every stratum with someone in each group; a stratum with an empty group adds 0 to every sum, "
                              "so the rule changes nothing it can compute (see each case's strataRules)",
            "breslowDay": "only strata that also hold a case and a non-case, and at least two of them. Stated by the SAS/STAT "
                          "User's Guide, PROC FREQ, Breslow-Day Test: 'The summation does not include any table with a zero "
                          "row or column.' metafor's rma.mh sets aside the same strata in its own code. No published paper "
                          "stating it was found from an open source",
        },
        "byConstruction": [
            "Breslow-Day and Breslow-Day-Tarone against statsmodels: the rule choosing their strata was written in this check "
            "(lab commit a42424f) and Fieldwork adopted it, and statsmodels is given only the strata it keeps. metafor, given "
            "every stratum, is the comparison that is not by construction.",
        ],
        "cases": cases,
        "divergences": divergences,
        "notEstablished": [
            "A misreading of Greenland and Robins shared by Fieldwork, the formula written here, and metafor, which uses "
            "the same variance.",
            "That Breslow-Day's stratum rule is right for a stratum this fixture does not hold, such as one with cases and "
            "non-cases but nobody unexposed: metafor's rule and the check's could differ there.",
            "That the strata named are the right ones to adjust for: the practitioner's judgement.",
        ],
        "agrees": not divergences,
    }


if __name__ == "__main__":
    report = run()
    RESULT.write_text(json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print("AGREES" if report["agrees"] else "DIVERGES")
    for c in report["cases"]:
        print(f"  {c['name']:40} {sum(f['agrees'] for f in c['figures'])}/{len(c['figures'])}")
        for who, op in (c.get("opinionsFromR") or {}).items():
            print(f"      {who}: {op['status']}" + (f", agrees {op['agrees']}" if op["status"] == "answered" else f": {op['reason']}"))
        for name, r in (c.get("strataRules") or {}).items():
            if isinstance(r, dict) and "ruleChangesIt" in r:
                print(f"      no rule, {name}: {r['everyStratum']} changes it: {r['ruleChangesIt']}")
    for d in report["divergences"][:10]:
        print("  DIVERGES", d)
    print(f"Wrote {RESULT.relative_to(HERE.parent.parent)}")
