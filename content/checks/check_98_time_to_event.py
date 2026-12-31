"""Check 98: time to event, against lifelines.

Fieldwork data-1 (2026-12-26): Time to event follows each subject from a start date to the event or the end of
follow-up and gives, for each group, the Kaplan–Meier curve with its 95% exponential Greenwood interval, the median,
the risk by chosen days and person-days, and the log-rank test between groups.

**Independent.** Nothing here imports Fieldwork code. The subjects are timed from the fixture's records by the rules it
declares, written again here; the curve, its interval, the median and the test are lifelines'.

- **Who is left out, and why**: the same counts by reason.
- **Days already counted** (Time to event 0.2.0, 2026-12-30): where a case gives daysField, each subject's time is that
  column, a whole number of 0 or more, and there is no start or end date.
- **The groups**: the same names in the same order, subjects, events and person-days exactly.
- **The curve**: the same days, number at risk, events and censorings exactly (lifelines' event table); survival within
  1e-12; each limit within 1e-9 of lifelines' exponential Greenwood interval, and empty where lifelines' is not finite
  or collapses onto the estimate.
- **The median**: the first day lifelines' survival is 0.5 or below, within 1e-12, or not reached. lifelines' own
  median_survival_time_ is recorded beside it and not compared: found 2026-12-26, a curve at exactly 0.5 (2/3 × 3/4)
  is 0.5000000000000001 in lifelines, whose median then moves to the next event day. Fieldwork holds 0.5.
- **The risk by a day**: one minus lifelines' survival at that day, within 1e-12; its limits from lifelines' interval.
- **The log-rank test**: lifelines' multivariate_logrank_test, its statistic within 1e-9 relative, its degrees of
  freedom exactly and its p within 1e-9.

Probes: censorings counted before events on a shared day, the plain Greenwood interval, the log-rank test on k degrees
of freedom, a left-out reason miscounted, a median moved one day and a fractional day timed must each diverge.
"""
import copy
import json
import math
import pathlib
import platform
import re
import sys
from datetime import date, datetime, timezone

import lifelines
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test

from .fixtures import load_fixture

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "time-to-event-001.json"
RESULT = HERE.parent / "results" / "check-98-time-to-event.json"
SURVIVAL_TOLERANCE = 1e-12
LIMIT_TOLERANCE = 1e-9
TEST_TOLERANCE = 1e-9
DATE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})(?:[T ].*)?$")


def day_of(text):
    m = DATE.match(text.strip())
    if not m:
        return None
    try:
        return date(int(m[1]), int(m[2]), int(m[3])).toordinal()
    except ValueError:
        return None


def natural(name):
    return [(0, int(t), "") if t.isdigit() else (1, 0, t.lower()) for t in re.findall(r"\d+|\D+", name)]


def timed(case):
    """Each subject's group, days and event, and who is left out, from the declared rules."""
    o, left, subjects = case["options"], {}, []
    events = {v.strip() for v in o["eventValues"]}
    ends = day_of(o["followUpEnds"]) if o.get("followUpEnds") else None
    days_field = (o.get("daysField") or "").strip()
    for r in case["records"]:
        def drop(why):
            left[why] = left.get(why, 0) + 1
        group = ((r.get(o["groupBy"]) or "").strip() or f"No {o['groupBy']}") if o.get("groupBy") else "all"
        if days_field:
            # Days already counted (Time to event 0.2.0): the column itself, a whole number of 0 or more.
            value = r.get(days_field)
            text = ("" if value is None else str(value)).strip()
            if not text:
                drop("no days followed"); continue
            if not re.fullmatch(r"[0-9]+", text):
                drop("days not a whole number of 0 or more"); continue
            subjects.append({"group": group, "days": int(text), "event": (r.get(o["eventField"]) or "").strip() in events})
            continue
        start_text = (r.get(o["startField"]) or "").strip()
        if not start_text:
            drop("no start"); continue
        start = day_of(start_text)
        if start is None:
            drop("start not a date"); continue
        event = (r.get(o["eventField"]) or "").strip() in events
        end_text = (r.get(o["endField"]) or "").strip() if o.get("endField") else ""
        if end_text:
            end = day_of(end_text)
            if end is None:
                drop("end not a date"); continue
        elif event:
            drop("event without an end date"); continue
        elif ends is None:
            drop("no end and no follow-up date"); continue
        else:
            end = ends
        if end < start:
            drop("ends before it starts"); continue
        subjects.append({"group": group, "days": end - start, "event": event})
    return subjects, left


def lifelines_case(case):
    subjects, left = timed(case)
    names = sorted({s["group"] for s in subjects}, key=natural)
    groups = []
    for name in names:
        own = [s for s in subjects if s["group"] == name]
        durations = np.array([s["days"] for s in own], dtype=float)
        observed = np.array([s["event"] for s in own], dtype=bool)
        kmf = KaplanMeierFitter(alpha=0.05).fit(durations, observed)
        table = kmf.event_table
        sf = kmf.survival_function_.iloc[:, 0]
        ci = kmf.confidence_interval_survival_function_
        rows = []
        for t, row in table.iterrows():
            if row["removed"] == 0:
                continue
            rows.append({"day": int(t), "atRisk": int(row["at_risk"]), "events": int(row["observed"]),
                         "censored": int(row["censored"]), "survival": float(sf.loc[t]),
                         "lower": float(ci.iloc[:, 0].loc[t]), "upper": float(ci.iloc[:, 1].loc[t])})
        median = kmf.median_survival_time_
        at_half = next((r["day"] for r in rows if r["survival"] <= 0.5 + 1e-12), None)
        last = int(durations.max())
        risks = []
        for d in case["options"].get("riskAtDays", []):
            if d > last:
                risks.append({"day": d, "risk": None})
                continue
            at = [r for r in rows if r["day"] <= d]
            s = float(kmf.survival_function_at_times(d).iloc[0])
            risks.append({"day": d, "risk": 1 - s, "lower": 1 - at[-1]["upper"] if at else None,
                          "upper": 1 - at[-1]["lower"] if at else None})
        groups.append({"name": name, "subjects": len(own), "events": int(observed.sum()),
                       "personDays": int(durations.sum()), "median": at_half,
                       "lifelinesMedian": None if math.isinf(median) else float(median),
                       "curve": rows, "risks": risks})
    test = None
    if len(names) > 1:
        r = multivariate_logrank_test([s["days"] for s in subjects], [s["group"] for s in subjects],
                                      [s["event"] for s in subjects])
        test = {"chiSquare": float(r.test_statistic), "degreesOfFreedom": int(r.degrees_of_freedom), "p": float(r.p_value)}
    return {"leftOut": left, "groups": groups, "logRank": test}


def empty_limit(theirs, survival):
    """lifelines' limit where Fieldwork's is empty: not finite, or collapsed onto the estimate (survival 0 or 1)."""
    return not math.isfinite(theirs) or abs(theirs - survival) < 1e-12


def limit_agrees(ours, theirs, survival):
    if ours is None:
        return empty_limit(theirs, survival)
    return math.isfinite(theirs) and abs(ours - theirs) <= LIMIT_TOLERANCE


def compare_case(ours, theirs):
    checks = {"leftOut": ours["leftOut"] == theirs["leftOut"],
              "groups": [g["name"] for g in ours["groups"]] == [g["name"] for g in theirs["groups"]]}
    worst = {"survival": 0.0, "limit": 0.0}
    if checks["groups"]:
        for a, b in zip(ours["groups"], theirs["groups"]):
            key = f"group {a['name']}"
            checks[f"{key}: counts"] = all(a[k] == b[k] for k in ("subjects", "events", "personDays"))
            checks[f"{key}: median"] = a["median"] == b["median"]
            same_days = [(r["day"], r["atRisk"], r["events"], r["censored"]) for r in a["curve"]] == \
                        [(r["day"], r["atRisk"], r["events"], r["censored"]) for r in b["curve"]]
            checks[f"{key}: days, at risk, events, censored"] = same_days
            if same_days:
                s_ok, l_ok = True, True
                for r, q in zip(a["curve"], b["curve"]):
                    worst["survival"] = max(worst["survival"], abs(r["survival"] - q["survival"]))
                    s_ok &= abs(r["survival"] - q["survival"]) <= SURVIVAL_TOLERANCE
                    for side in ("lower", "upper"):
                        l_ok &= limit_agrees(r[side], q[side], q["survival"])
                        if r[side] is not None and math.isfinite(q[side]):
                            worst["limit"] = max(worst["limit"], abs(r[side] - q[side]))
                checks[f"{key}: survival"] = bool(s_ok)
                checks[f"{key}: limits"] = bool(l_ok)
            r_ok = len(a["risks"]) == len(b["risks"])
            for r, q in zip(a["risks"], b["risks"]):
                r_ok &= r["day"] == q["day"]
                if q["risk"] is None:
                    r_ok &= r["risk"] is None
                    continue
                r_ok &= r["risk"] is not None and abs(r["risk"] - q["risk"]) <= SURVIVAL_TOLERANCE
                for side in ("lower", "upper"):
                    if q.get(side) is None or not math.isfinite(q[side]):
                        r_ok &= r[side] is None
                    elif r[side] is None:
                        r_ok &= abs(q[side] - q["risk"]) < 1e-12
                    else:
                        r_ok &= abs(r[side] - q[side]) <= LIMIT_TOLERANCE
            checks[f"{key}: risks"] = bool(r_ok)
    a, b = ours["logRank"], theirs["logRank"]
    if a is None or b is None:
        checks["log-rank"] = a is None and b is None
    else:
        checks["log-rank"] = (abs(a["chiSquare"] - b["chiSquare"]) <= TEST_TOLERANCE * max(1, abs(b["chiSquare"]))
                              and a["degreesOfFreedom"] == b["degreesOfFreedom"] and abs(a["p"] - b["p"]) <= TEST_TOLERANCE)
    medians = [{"group": b["name"], "fieldwork": a["median"], "atHalf": b["median"], "lifelines": b["lifelinesMedian"]}
               for a, b in zip(ours["groups"], theirs["groups"])] if checks["groups"] else []
    return {"agrees": all(checks.values()), "checks": checks, "largestDifference": worst, "medians": medians,
            "logRank": {"fieldwork": a, "lifelines": b}}


def probes(cases, theirs):
    def censored_first(c):
        # The made-up arm A has an event and two censorings on day 3: counted first, the censored are not at risk.
        r = next(r for r in c[1]["groups"][0]["curve"] if r["day"] == 3)
        r["atRisk"] -= r["censored"]

    def plain_greenwood(c):
        for g in c[0]["groups"]:
            v, n = 0.0, None
            for r in g["curve"]:
                if r["events"]:
                    v += r["events"] / (r["atRisk"] * (r["atRisk"] - r["events"])) if r["atRisk"] > r["events"] else 0
                if r["lower"] is not None:
                    se = r["survival"] * math.sqrt(v)
                    r["lower"], r["upper"] = r["survival"] - 1.959963984540054 * se, r["survival"] + 1.959963984540054 * se

    def k_degrees(c):
        c[1]["logRank"]["degreesOfFreedom"] += 1

    def miscounted(c):
        c[0]["leftOut"]["no start"] -= 1

    def median_moved(c):
        c[1]["groups"][0]["median"] += 1

    def fractional_day_timed(c):
        # 4.5 days read as a time rather than left out: one fewer left out, one more subject, an extra censoring.
        case = next(x for x in c if x["leftOut"].get("days not a whole number of 0 or more"))
        case["leftOut"]["days not a whole number of 0 or more"] -= 1
        case["groups"][0]["subjects"] += 1

    out = {}
    for name, plant in [("censorings before events", censored_first), ("plain Greenwood interval", plain_greenwood),
                        ("log-rank on k degrees of freedom", k_degrees), ("a reason miscounted", miscounted),
                        ("median one day later", median_moved), ("a fractional day timed", fractional_day_timed)]:
        planted = copy.deepcopy(cases)
        plant(planted)
        out[name] = not all(compare_case(a, b)["agrees"] for a, b in zip(planted, theirs))
    return out


def run():
    fixture, digest = load_fixture(FIXTURE)
    inputs, ours = fixture["input"]["cases"], fixture["output"]["cases"]
    theirs = [lifelines_case(c) for c in inputs]
    results = [{"name": c["name"], **compare_case(a, b)} for c, a, b in zip(inputs, ours, theirs)]
    planted = probes(ours, theirs)
    return {
        "check": "98-time-to-event",
        "ranAt": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "runtime": f"{platform.python_implementation()} {platform.python_version()} on {platform.system()} {platform.machine()}",
            "isPyodide": sys.platform == "emscripten",
            "lifelines": lifelines.__version__, "numpy": np.__version__, "pandas": pd.__version__,
        },
        "fixture": {"id": fixture["fixtureId"], "sha256": digest, "application": fixture["application"],
                    "operation": fixture["operation"]},
        "criterion": ("the same subjects left out by reason; the same groups, subjects, events and person-days; the same "
                      "days, at risk, events and censorings as lifelines' event table; survival within "
                      f"{SURVIVAL_TOLERANCE:g} and limits within {LIMIT_TOLERANCE:g} of KaplanMeierFitter's exponential "
                      "Greenwood interval; lifelines' median; the risks; multivariate_logrank_test's statistic, degrees of "
                      f"freedom and p within {TEST_TOLERANCE:g}; and every planted error diverging"),
        "cases": results,
        "probes": planted,
        "agrees": bool(all(r["agrees"] for r in results) and all(planted.values())),
        "notEstablished": [
            "That censoring is uninformative, which both implementations assume: a case still in hospital at the cut is "
            "not a random survivor.",
            "Late entry (left truncation), competing risks and weighted subjects: neither side is given them.",
            "Large cohorts: the largest case times 746 subjects in five groups; the log-rank variance matrix for many groups is "
            "not tested.",
            "How a date is read from its declared form, and the rules that make a group or an event: the fixture gives the "
            "records as Time to event receives them (date-forms-001 checks the dates).",
            "The subjects are timed here from the declared rules, written again; a rule both sides share and both get "
            "wrong would agree.",
            "Pyodide: this run is CPython unless the result says otherwise; lifelines is not in the browser kernel.",
        ],
    }


if __name__ == "__main__":
    report = run()
    RESULT.write_text(json.dumps(report, indent=1, ensure_ascii=False, default=float) + "\n", encoding="utf-8")
    print("AGREES" if report["agrees"] else "DIVERGES")
    for c in report["cases"]:
        bad = [k for k, v in c["checks"].items() if not v]
        print(f"  {c['name']:<55} {'agrees' if c['agrees'] else 'DIVERGES ' + ', '.join(bad)}  "
              f"largest survival {c['largestDifference']['survival']:.1e}, limit {c['largestDifference']['limit']:.1e}")
    print("  probes", report["probes"])
