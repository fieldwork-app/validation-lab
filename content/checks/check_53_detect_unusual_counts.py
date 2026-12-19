"""Check 53: Fieldwork's Detect unusual counts, on four series, against EARS, CUSUM and EWMA written again in numpy.

Fieldwork experiment 228: Detect unusual counts holds each period of a series of counts to a threshold set from the
series' own past, by EARS C1, C2 or C3 (Hutwagner and others, J Urban Health 2003, open at PubMed Central), CUSUM
(Page, Biometrika 1954) or EWMA (Roberts, Technometrics 1959). The fixture is Fieldwork's own output on four series:

- **made-up-40**: 40 made-up days with five days of excess (days 25 to 29).
- **syndromic-gi-2026**: the gastrointestinal visits per day in the syndromic worked example, by the syndrome each visit
  was generated as, 175 days with a seeded outbreak, 13 to 22 April.
- **seasonal-weekly**: three made-up years of weekly counts with a winter peak each year: what a method without a
  seasonal baseline does with a season.
- **sparse-daily**: a made-up rare condition, most days 0, with a cluster: baselines that do not vary, and a baseline
  whose mean is 0.

**Independent.** Each method is written here from its published definition and the conventions the fixture declares
(its `declaredParameters`), with numpy for the arithmetic and scipy for the normal quantile. Nothing of Fieldwork's
code is read.

Criteria, fixed before running:

1. **The same periods computed**: a value where Fieldwork has one, none where it has none, for every measure.
2. **The same numbers**: expected, threshold, statistic and limit within 1e-6 of each other, relative where above 1:
   Fieldwork's normal quantile is Wichura's AS 241 and gives scipy's to the last digit (3.090232306167813 at 0.999).
3. **The same signals**, except on a period whose statistic lies within that tolerance of its limit, which is
   listed and not counted against.
4. **The same refusals**: where Fieldwork will not compute (a baseline whose mean is 0 for CUSUM, one that does not vary
   for EWMA), neither does this.

What this cannot establish: that a signal is an outbreak, or that any α, h or L suits a surveillance system. Both
sides compute the same statistic from the same declared baseline; neither says what it means. Nor does it check the
three seasonal methods Fieldwork added after release 0.3.0 -- Farrington flexible, Farrington with Noufaily's
settings, and the CDC's historical limits: the fixture runs five of the widget's eight methods.

Design record: fieldwork/docs/experiments/228-detect-unusual-counts.md
"""
from __future__ import annotations

import json
import math
import pathlib
import platform
import sys
from datetime import datetime, timezone

import numpy as np
from scipy.stats import norm

from .fixtures import load_fixture

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "detect-unusual-counts-001.json"
RESULT = HERE.parent / "results" / "check-53-detect-unusual-counts.json"
TOLERANCE = 1e-6
MEASURES = ("expected", "threshold", "statistic", "limit")
DEFAULTS = {"baseline": 7, "alphaC12": 0.001, "alphaC3": 0.025, "minSigma": 0.0, "baselinePeriods": 7,
            "k": 1.04, "h": 2.26, "lambda": 0.3, "L": 3.0, "reset": False}


class Refused(Exception):
    """The method cannot be computed on this series, as declared."""


def blank(x):
    return {"observed": x, "expected": None, "threshold": None, "statistic": None, "limit": None, "signal": None}


def ears(counts: np.ndarray, method: str, s: dict) -> list[dict]:
    """EARS (Hutwagner 2003). C1: the mean and sample standard deviation of the 7 periods before; C2: of the 7 before a
    guard of 2; C3: over the period and the 2 before, the sum of how far each C2 statistic exceeds 1."""
    lag = 1 if method == "ears-c1" else 3
    alpha = s["alpha"] if s.get("alpha") is not None else (DEFAULTS["alphaC3"] if method == "ears-c3" else DEFAULTS["alphaC12"])
    z = norm.ppf(1 - alpha)
    n, b = len(counts), s["baseline"]

    def c2(t):
        if t - lag - b + 1 < 0:
            return None
        window = counts[t - lag - b + 1: t - lag + 1]
        mu, sig = window.mean(), max(window.std(ddof=1), s["minSigma"])
        return {"mean": mu, "sig": sig, "stat": (counts[t] - mu) / sig if sig > 0 else None}

    rows = []
    for t in range(n):
        x, here = counts[t], c2(t)
        if here is None:
            rows.append(blank(x))
            continue
        if method != "ears-c3":
            threshold = here["mean"] + z * here["sig"]
            rows.append({"observed": x, "expected": here["mean"], "threshold": threshold, "statistic": here["stat"],
                         "limit": z, "signal": x > threshold if here["sig"] > 0 else x > here["mean"]})
            continue
        before = [c2(t - 2), c2(t - 1)]
        if any(p is None or p["stat"] is None for p in before) or here["stat"] is None:
            rows.append({**blank(x), "expected": here["mean"]})
            continue
        carried = sum(max(0.0, p["stat"] - 1) for p in before)
        c3 = carried + max(0.0, here["stat"] - 1)
        # The count that brings C3 to z: past z already from the two before, any count does.
        threshold = 0.0 if carried > z else max(0.0, here["mean"] + here["sig"] * (1 + z - carried))
        rows.append({"observed": x, "expected": here["mean"], "threshold": threshold, "statistic": c3, "limit": z,
                     "signal": c3 > z})
    return rows


def cusum(counts: np.ndarray, s: dict) -> list[dict]:
    """Page's upper CUSUM on counts standardized by the baseline's mean, as for Poisson counts:
    S(t) = max(0, S(t-1) + (x - m)/sqrt(m) - k), signalling when S reaches h; m the mean of the first periods."""
    p = s["baselinePeriods"]
    if len(counts) <= p:
        raise Refused("a baseline that leaves no period to watch")
    m = counts[:p].mean()
    if not m > 0:
        raise Refused("a baseline whose mean is 0")
    rows, S = [], 0.0
    for t, x in enumerate(counts):
        if t < p:
            rows.append({**blank(x), "expected": m})
            continue
        previous = S
        S = max(0.0, S + (x - m) / math.sqrt(m) - s["k"])
        signal = S >= s["h"]
        # The least whole count that would have brought S to h from where it stood.
        threshold = max(0, math.ceil(m + math.sqrt(m) * (s["h"] + s["k"] - previous)))
        rows.append({"observed": x, "expected": m, "threshold": threshold, "statistic": S, "limit": s["h"],
                     "signal": signal})
        if signal and s["reset"]:
            S = 0.0
    return rows


def ewma(counts: np.ndarray, s: dict) -> list[dict]:
    """Roberts' EWMA: Z(i) = lambda x + (1 - lambda) Z(i-1), from Z(0) the baseline's mean m, held to
    m + L sigma sqrt(lambda/(2 - lambda) (1 - (1 - lambda)^(2i))), sigma the baseline's sample standard deviation."""
    p, lam, L = s["baselinePeriods"], s["lambda"], s["L"]
    if len(counts) <= p:
        raise Refused("a baseline that leaves no period to watch")
    base = counts[:p]
    m, sigma = base.mean(), base.std(ddof=1)
    if not sigma > 0:
        raise Refused("a baseline that does not vary")
    rows, Z = [], m
    for t, x in enumerate(counts):
        if t < p:
            rows.append({**blank(x), "expected": m})
            continue
        i = t - p + 1
        Z = lam * x + (1 - lam) * Z
        limit = m + L * sigma * math.sqrt(lam / (2 - lam) * (1 - (1 - lam) ** (2 * i)))
        rows.append({"observed": x, "expected": m, "threshold": limit, "statistic": Z, "limit": limit,
                     "signal": Z > limit})
    return rows


def compute(counts: list[float], settings: dict) -> list[dict]:
    s = {**DEFAULTS, **settings}
    x = np.asarray(counts, dtype=float)
    if settings["method"].startswith("ears"):
        return ears(x, settings["method"], s)
    return cusum(x, s) if settings["method"] == "cusum" else ewma(x, s)


def close(a, b) -> bool:
    return abs(a - b) <= TOLERANCE * max(1.0, abs(a), abs(b))


def compare(series: dict, run: dict) -> dict:
    """One method on one series: every period, every measure."""
    label = f"{series['id']} · {run['settings']['method']}" + (f" ({run['label']})" if run.get("label") else "")
    try:
        here = compute(series["counts"], run["settings"])
    except Refused as why:
        agrees = "refused" in run
        return {"run": label, "agrees": agrees, "refused": {"fieldwork": run.get("refused"), "here": str(why)},
                "differs": [] if agrees else [f"refused here ({why}); Fieldwork computed it"]}
    if "refused" in run:
        return {"run": label, "agrees": False, "differs": [f"Fieldwork refused ({run['refused']}); computed here"]}
    differs, near, signals, largest = [], [], 0, 0.0
    for t, (f, h) in enumerate(zip(run["rows"], here)):
        period = series["periods"][t]
        for key in MEASURES:
            a, b = f[key], h[key]
            if (a is None) != (b is None):
                differs.append(f"{period} {key}: {a} in Fieldwork, {b} here")
            elif a is not None:
                largest = max(largest, abs(a - b) / max(1.0, abs(a), abs(b)))
                if not close(a, b):
                    differs.append(f"{period} {key}: {a!r} in Fieldwork, {b!r} here")
        fs, hs = f["signal"], h["signal"]
        hs = None if hs is None else bool(hs)
        if fs:
            signals += 1
        if fs != hs:
            if h["statistic"] is not None and f["limit"] is not None and close(h["statistic"], f["limit"]):
                near.append(f"{period}: statistic {h['statistic']!r} at its limit {f['limit']!r}")
            else:
                differs.append(f"{period} signal: {fs} in Fieldwork, {hs} here")
    if len(run["rows"]) != len(here):
        differs.append(f"{len(run['rows'])} periods in Fieldwork, {len(here)} here")
    return {"run": label, "agrees": not differs, "periods": len(here), "signals": signals,
            "largestRelativeDifference": largest, "atTheLimit": near, "differs": differs}


def run(fixture_path: pathlib.Path = FIXTURE) -> dict:
    fixture, digest = load_fixture(fixture_path)
    results = [compare(series, r) for series in fixture["series"] for r in series["runs"]]
    agrees = all(x["agrees"] for x in results)
    report = {
        "check": "53-detect-unusual-counts",
        "ranAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "fixture": {"id": fixture["fixtureId"], "sha256": digest, "application": fixture["application"],
                    "operation": fixture["operation"]},
        "agrees": agrees,
        "criteria": ["the same periods computed", f"the same numbers, within {TOLERANCE}",
                     "the same signals, except at the limit, listed", "the same refusals"],
        "runs": results,
        "series": [{"id": s["id"], "periods": len(s["counts"]), "total": sum(s["counts"]), "about": s["description"]}
                   for s in fixture["series"]],
        "notEstablished": [
            "That a signal is an outbreak: both sides compute the same statistic from the same baseline.",
            "That any alpha, h or L suits a surveillance system: they are decisions about false alarms.",
            "The seasonal methods: Farrington flexible, Farrington with Noufaily's settings and the CDC's historical "
            "limits, which Fieldwork added after release 0.3.0. The fixture runs five of the widget's eight methods; "
            "seasonal-weekly shows what the five without a seasonal baseline do with a season.",
            "Fieldwork's reading of a table into a series (periods put in order, a missing period counted as 0): the "
            "fixture carries the series as Fieldwork read them, so that step is checked by Fieldwork's own tests.",
        ],
        "environment": {"runtime": f"{platform.python_implementation()} {platform.python_version()}",
                        "numpy": np.__version__, "scipy": __import__("scipy").__version__,
                        "pyodide": "pyodide" in sys.modules},
    }
    return report


if __name__ == "__main__":
    out = run()
    # Written here, as every other check writes, and not inside run(): the notebook calls run(), and a notebook that
    # rewrote the recorded result each time it ran moved a file whose digest Fieldwork pins (2026-11-26).
    RESULT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print("agrees:", out["agrees"])
    for x in out["runs"]:
        print(("  ok  " if x["agrees"] else "  NO  ") + x["run"], x.get("signals", ""), x["differs"][:3])
