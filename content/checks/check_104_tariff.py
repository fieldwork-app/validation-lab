"""Check 104: Assign causes of death's Tariff method, against an implementation written here from its declaration.

Assign causes of death 0.1.0 learns from deaths whose causes are known which signs and symptoms mark each cause, by the
Tariff method (Serina et al., BMC Medicine 2015;13:291, which refines James et al., Population Health Metrics 2011;9:31),
and gives each death the cause it fits best, or Undetermined. Fieldwork computes it in its kernel
(kernel/src/tariff.rs). Written here, from the fixture's declared parameters alone and with NumPy:

- **Endorsement** of each answer, from the declared values and the rule for counts.
- **Tariffs**: the rate of endorsement per cause and item, less the median over the causes, over the interquartile
  range, by NumPy's linear quantiles.
- **The significance test**: the resamples drawn from the declared generator (SplitMix64, written here in Python's
  integers) in the declared order; a tariff whose 2.5% to 97.5% range over them includes 0 set to 0.
- **The strongest signs per cause**, rounded half to even by Python's `round`.
- **Scores, ranks, the cut-offs and the cause**, by loops over the known deaths, with no sorting trick shared with the
  kernel's.
- **Accuracy**: right, chance-corrected concordance per cause and its mean, and CSMF accuracy.

Criteria, fixed before running:

1. **What was learnt**: the causes, the deaths learnt from and the count per cause equal exactly.
2. **Every kept tariff** within ABS = 1e-9 of the one computed here.
3. **Every death**: the cause given equal; its score and rank within ABS; its three contributing signs, in order, with
   their tariffs within ABS.
4. **The accuracy figures**: right, deaths checked and deaths whose cause was not learnt equal; the mean concordance,
   CSMF accuracy and each cause's concordance within ABS.
5. **Nine wrong answers planted** in a copy of Fieldwork's are each caught: a tariff off by half, a tariff zeroed as the
   test would have left it, a death given another cause, an undetermined death given one, a rank off by 1e-6, two
   contributing signs swapped, the mean concordance off by 1e-6, CSMF accuracy with the undetermined deaths counted as
   assigned, and a cause's right answers miscounted.

What this cannot establish: that the causes it assigns are right, which only the known causes speak to; that Tariff
is the method to use; a misreading of Serina et al. both sides share, since both follow the same declaration; that the
significance test is sound beyond this generator, since both sides draw the same resamples from it by declaration,
and another valid draw would set different tariffs near the boundary to 0; and the PHMRC file itself, whose terms keep
it out of this lab, so the deaths here are written for the check.

Design record: fieldwork/docs/experiments/266-assign-causes-of-death.md.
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

from .fixtures import load_fixture

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "tariff-001.json"
RESULT = HERE.parent / "results" / "check-104-tariff.json"
ABS = 1e-9
MASK = (1 << 64) - 1
UNDETERMINED = "Undetermined"
NUMBER = re.compile(r"^[+]?\d+(\.\d+)?$")


class SplitMix64:
    """Vigna's SplitMix64, as the fixture declares it, in Python's integers."""

    def __init__(self, seed):
        self.state = seed & MASK

    def next(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        return z ^ (z >> 31)


def endorsed(value, o):
    v = (value or "").strip()
    if not v:
        return False
    if any(y.strip().lower() == v.lower() for y in o["yesValues"]):
        return True
    return bool(o.get("countsEndorse")) and bool(NUMBER.match(v)) and float(v) >= 1


def tariffs_of(counts, sizes):
    """(rate - median over causes) / IQR over causes, per item; 0 where the IQR is 0."""
    rates = counts / sizes[:, None]
    median = np.quantile(rates, 0.5, axis=0)
    iqr = np.quantile(rates, 0.75, axis=0) - np.quantile(rates, 0.25, axis=0)
    out = np.zeros_like(rates)
    varies = iqr != 0
    out[:, varies] = (rates[:, varies] - median[varies]) / iqr[varies]
    return out


def tariff(known, deaths, o):
    items = o["items"]
    kept_known = [r for r in known if (r.get(o["causeField"]) or "").strip()]
    causes = sorted({r[o["causeField"]].strip() for r in kept_known})
    index = {c: i for i, c in enumerate(causes)}
    C, J = len(causes), len(items)
    members = [[k for k, r in enumerate(kept_known) if r[o["causeField"]].strip() == c] for c in causes]
    sizes = np.array([len(m) for m in members], dtype=float)
    marks = [[j for j, item in enumerate(items) if endorsed(r.get(item), o)] for r in kept_known]
    counts = np.zeros((C, J))
    for k, r in enumerate(kept_known):
        for j in marks[k]:
            counts[index[r[o["causeField"]].strip()], j] += 1
    point = tariffs_of(counts, sizes)

    if o["resamples"] > 0:
        rng = SplitMix64(o["seed"])
        draws = np.zeros((o["resamples"], C, J))
        for b in range(o["resamples"]):
            sample = np.zeros((C, J))
            for c in range(C):
                m = members[c]
                for _ in range(len(m)):
                    k = m[rng.next() % len(m)]
                    for j in marks[k]:
                        sample[c, j] += 1
            draws[b] = tariffs_of(sample, sizes)
        lo = np.quantile(draws, 0.025, axis=0)
        hi = np.quantile(draws, 0.975, axis=0)
        point = np.where((lo <= 0) & (hi >= 0), 0.0, point)

    kept = np.zeros((C, J))
    for c in range(C):
        order = sorted(range(J), key=lambda j: (-abs(point[c, j]), j))[: o["top"]]
        for j in order:
            t = float(point[c, j])
            kept[c, j] = round(t / o["precision"]) * o["precision"] if o["precision"] > 0 else t

    def scores(mark):
        return [sum(float(kept[c, j]) for j in mark) for c in range(C)]

    weight = [1.0 / sizes[index[r[o["causeField"]].strip()]] for r in kept_known]
    total = float(sum(1 for n in sizes if n > 0))
    reference = [scores(m) for m in marks]

    def rank(c, score):
        above = sum(w for s, w in zip((ref[c] for ref in reference), weight) if s > score)
        same = sum(w for s, w in zip((ref[c] for ref in reference), weight) if s == score)
        return (above + same / 2) / total

    cause_cut = []
    for c in range(C):
        own = sorted(rank(c, reference[k][c]) for k in members[c])
        cause_cut.append(own[min(len(own) - 1, int(len(own) * o["causeCut"]))] if own else math.nan)

    out = []
    for i, r in enumerate(deaths):
        mark = [j for j, item in enumerate(items) if endorsed(r.get(item), o)]
        s = scores(mark)
        rk = [rank(c, s[c]) for c in range(C)]
        left = [c for c in range(C) if math.isfinite(cause_cut[c]) and rk[c] <= cause_cut[c]
                and rk[c] <= o["overallCut"] and s[c] > o["minScore"]]
        rid = (r.get(o["idField"]) or "").strip() if o.get("idField") else str(i + 1)
        if not left:
            out.append({"id": rid, "cause": UNDETERMINED, "score": None, "rank": None, "contributing": []})
            continue
        best = min(left, key=lambda c: (rk[c], -s[c], c))
        contributing = sorted(((items[j], float(kept[best, j])) for j in mark if kept[best, j] > 0),
                              key=lambda x: (-x[1], items.index(x[0])))[:3]
        out.append({"id": rid, "cause": causes[best], "score": s[best], "rank": rk[best],
                    "contributing": [{"item": a, "tariff": t} for a, t in contributing]})

    check = None
    known_of = {(r.get(o["idField"]) or "").strip() if o.get("idField") else str(i + 1): (r.get(o["causeField"]) or "").strip()
                for i, r in enumerate(deaths)}
    if any(known_of.values()):
        checked = [d for d in out if known_of[d["id"]]]
        N = C
        per = []
        for c in causes:
            own = [d for d in checked if known_of[d["id"]] == c]
            right = sum(1 for d in own if d["cause"] == c)
            per.append({"cause": c, "deaths": len(own), "right": right,
                        "ccc": (right / len(own) - 1 / N) / (1 - 1 / N) if own else None})
        with_deaths = [p for p in per if p["deaths"]]
        assigned = [d for d in checked if d["cause"] != UNDETERMINED]
        true_share = {c: sum(1 for d in checked if known_of[d["id"]] == c) / len(checked)
                      for c in set(causes) | {known_of[d["id"]] for d in checked}}
        min_true = min(true_share.get(c, 0.0) for c in causes)
        csmf = None
        if assigned and checked and min_true < 1:
            csmf = 1 - sum(abs(true_share[c] - sum(1 for d in assigned if d["cause"] == c) / len(assigned))
                           for c in true_share) / (2 * (1 - min_true))
        check = {"deaths": len(checked), "right": sum(1 for d in checked if d["cause"] == known_of[d["id"]]),
                 "notLearnt": sum(1 for d in checked if known_of[d["id"]] not in causes),
                 "meanCcc": sum(p["ccc"] for p in with_deaths) / (len(with_deaths) or 1), "csmfAccuracy": csmf,
                 "perCause": per}
    return {"causes": causes, "learntFrom": len(kept_known), "perCause": [int(n) for n in sizes],
            "tariffs": kept.tolist(), "deaths": out, "check": check}


def near(a, b):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= ABS


def compare(cases, independent):
    out, divergences = [], []
    for case in cases:
        fw, here, name = case["fieldwork"], independent[case["name"]], case["name"]
        wrong = []
        for field in ("causes", "learntFrom", "perCause"):
            if fw[field] != here[field]:
                wrong.append(f"{field}: {fw[field]} against {here[field]}")
        t_fw, t_here = np.array(fw["tariffs"]), np.array(here["tariffs"])
        if t_fw.shape != t_here.shape or np.max(np.abs(t_fw - t_here)) > ABS:
            wrong.append("a kept tariff differs")
        for a, b in zip(fw["deaths"], here["deaths"]):
            if a["id"] != b["id"] or a["cause"] != b["cause"] or not near(a["score"], b["score"]) or not near(a["rank"], b["rank"]):
                wrong.append(f"death {a['id']}: {a['cause']} {a['score']} {a['rank']} against {b['cause']} {b['score']} {b['rank']}")
            elif [x["item"] for x in a["contributing"]] != [x["item"] for x in b["contributing"]] or not all(
                    near(x["tariff"], y["tariff"]) for x, y in zip(a["contributing"], b["contributing"])):
                wrong.append(f"death {a['id']}: contributing signs differ")
        if len(fw["deaths"]) != len(here["deaths"]):
            wrong.append("a different number of deaths")
        cf, ch = fw["check"], here["check"]
        if (cf is None) != (ch is None):
            wrong.append("accuracy given on one side only")
        elif cf:
            for field in ("deaths", "right", "notLearnt"):
                if cf[field] != ch[field]:
                    wrong.append(f"{field}: {cf[field]} against {ch[field]}")
            for field in ("meanCcc", "csmfAccuracy"):
                if not near(cf[field], ch[field]):
                    wrong.append(f"{field}: {cf[field]} against {ch[field]}")
            for p, q in zip(cf["perCause"], ch["perCause"]):
                if p["cause"] != q["cause"] or p["deaths"] != q["deaths"] or p["right"] != q["right"] or not near(p["ccc"], q["ccc"]):
                    wrong.append(f"cause {p['cause']}: {p} against {q}")
        assigned = [d for d in fw["deaths"] if d["cause"] != UNDETERMINED]
        out.append({"name": name, "causes": len(fw["causes"]), "deaths": len(fw["deaths"]), "assigned": len(assigned),
                    "undetermined": len(fw["deaths"]) - len(assigned),
                    "zeroTariffs": int(np.sum(t_fw == 0)), "tariffs": int(t_fw.size),
                    "right": cf["right"] if cf else None, "meanCcc": cf["meanCcc"] if cf else None,
                    "csmfAccuracy": cf["csmfAccuracy"] if cf else None, "agrees": not wrong})
        divergences += [f"{name}: {w}" for w in wrong]
    return out, divergences


def probes(cases, independent):
    """Wrong answers planted in a copy of Fieldwork's, each of which the comparison must catch."""
    first = cases[0]["name"]

    def on(planted, name=first):
        return next(c for c in planted if c["name"] == name)["fieldwork"]

    def assigned(fw):
        return next(d for d in fw["deaths"] if d["cause"] != UNDETERMINED)

    def tariff_off_by_half(p):
        fw = on(p)
        c, j = next((c, j) for c, row in enumerate(fw["tariffs"]) for j, t in enumerate(row) if t != 0)
        fw["tariffs"][c][j] += 0.5

    def tariff_left_by_the_test(p):
        fw = on(p)
        c, j = next((c, j) for c, row in enumerate(fw["tariffs"]) for j, t in enumerate(row) if t != 0)
        fw["tariffs"][c][j] = 0.0

    def another_cause(p):
        fw = on(p)
        d = assigned(fw)
        d["cause"] = next(c for c in fw["causes"] if c != d["cause"])

    def undetermined_given_one(p):
        fw = on(p)
        d = next(d for d in fw["deaths"] if d["cause"] == UNDETERMINED)
        d["cause"], d["score"], d["rank"] = fw["causes"][0], 1.0, 0.1

    def rank_off(p):
        assigned(on(p))["rank"] += 1e-6

    def contributing_swapped(p):
        d = next(d for d in on(p)["deaths"] if len(d["contributing"]) >= 2 and d["contributing"][0]["item"] != d["contributing"][1]["item"])
        d["contributing"][0], d["contributing"][1] = d["contributing"][1], d["contributing"][0]

    def mean_ccc_off(p):
        on(p)["check"]["meanCcc"] += 1e-6

    def csmf_with_undetermined(p):
        fw = on(p)
        deaths = fw["deaths"]
        known_of = {r["id"]: r["cause"] for r in independent["__input__"][first]["deaths"]}
        shares = {c: sum(1 for d in deaths if known_of[d["id"]] == c) / len(deaths) for c in set(known_of.values()) | set(fw["causes"])}
        given = {c: sum(1 for d in deaths if d["cause"] == c) / len(deaths) for c in shares}
        low = min(shares.get(c, 0.0) for c in fw["causes"])
        fw["check"]["csmfAccuracy"] = 1 - sum(abs(shares[c] - given[c]) for c in shares) / (2 * (1 - low))

    def right_miscounted(p):
        on(p)["check"]["perCause"][0]["right"] += 1

    out = {}
    for plant in (tariff_off_by_half, tariff_left_by_the_test, another_cause, undetermined_given_one, rank_off,
                  contributing_swapped, mean_ccc_off, csmf_with_undetermined, right_miscounted):
        planted = copy.deepcopy(cases)
        plant(planted)
        out[plant.__name__.replace("_", " ")] = bool(compare(planted, independent)[1])
    return out


def run(fixture_path: pathlib.Path = FIXTURE) -> dict:
    fixture, digest = load_fixture(fixture_path)
    inputs = fixture["input"]
    independent = {c["name"]: tariff(inputs[c["name"]]["known"], inputs[c["name"]]["deaths"], c["declared"])
                   for c in fixture["output"]["cases"]}
    cases, divergences = compare(fixture["output"]["cases"], independent)
    planted = probes(fixture["output"]["cases"], {**independent, "__input__": inputs})
    return {
        "check": "104-tariff",
        "ranAt": datetime.now(timezone.utc).isoformat(),
        "environment": {"runtime": f"{platform.python_implementation()} {platform.python_version()} on {platform.system()} {platform.machine()}",
                        "isPyodide": sys.platform == "emscripten", "numpy": np.__version__},
        "fixture": {"id": fixture["fixtureId"], "sha256": digest, "application": fixture["application"], "operation": fixture["operation"]},
        "criterion": {"learnt": "the causes, the deaths learnt from and the count per cause equal exactly",
                      "figures": f"every kept tariff, each death's score and rank, each contributing sign's tariff and the "
                                 f"accuracy figures within {ABS}; each death's cause, its contributing signs in order, and "
                                 "the counts equal exactly"},
        "cases": cases,
        "divergences": divergences,
        "probes": planted,
        "notEstablished": [
            "That the causes assigned are right: only the known causes speak to that, and the figures here are on deaths "
            "written for the check.",
            "That the Tariff method is the one to use, or its cut-offs the ones to choose: the practitioner's judgement, "
            "with SmartVA-Analyze's defaults as the start.",
            "A misreading of Serina et al. (2015) that both sides share, since both follow the same declaration.",
            "The significance test beyond this generator: both sides draw the same resamples by declaration, and another "
            "valid draw would set different tariffs near the boundary to 0.",
            "The PHMRC adult file, whose non-commercial terms keep it out of this lab.",
        ],
        "agrees": not divergences and all(planted.values()),
    }


if __name__ == "__main__":
    report = run()
    RESULT.write_text(json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print("AGREES" if report["agrees"] else "DIVERGES")
    for c in report["cases"]:
        print(f"  {c['name'][:70]:70} {c['assigned']}/{c['deaths']} assigned, agrees {c['agrees']}")
    print("  probes caught", report["probes"])
    for d in report["divergences"][:10]:
        print("  DIVERGES", d)
    print(f"Wrote {RESULT.relative_to(HERE.parent.parent)}")
