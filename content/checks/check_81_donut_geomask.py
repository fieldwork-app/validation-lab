"""Check 81: Move points in a donut, redrawn from its declared parameters, and each moved point's spatial k, recounted.

Move points in a donut moves each point a seeded random bearing and distance between two radii along the WGS84
geodesic. Its output is deliberately wrong, so what this check holds is a procedure: that the moved points are the ones
the declared generator, draw order and ellipsoid produce, and nothing else. Since 0.7.0 the distance can be drawn even
over the distance (unset, what every masked export before then used) or even over the ring's area; since 0.8.0 the
widget states, for each moved point, how many originals lie strictly nearer it than its own (one more is its spatial k).

The rules Fieldwork states, read here as the specification (the fixture's declaredParameters):

- The generator: state <- (1664525 state + 1013904223) mod 2^32, started at the seed, each draw state / 2^32.
- Per point, in input order: a bearing, 360 degrees times the first draw, clockwise from north; then u, the second
  draw, and the distance inner + (outer - inner) u, or sqrt(inner^2 + u (outer^2 - inner^2)) over the area.
- The point is carried that bearing and distance by the direct geodesic problem on WGS84.
- The displacement band is the least, lower-median and greatest geodesic distance from each original to its own move.
- nearerOriginals counts originals strictly nearer a moved point than its own; k is that plus one.
- With the draw unset, the distance is drawn even over the distance; no moved point carries a field pointing back.

How each figure is recomputed, by other authors:

- The generator, written here from the declared recurrence, in Python integers.
- Each move and every distance: pyproj's `Geod(ellps="WGS84")` (GeographicLib's algorithms, Karney 2013).
- The radial distribution: scipy's one-sample Kolmogorov-Smirnov test against each model's distribution function.
- Each count of nearer originals: every original measured from every moved point by pyproj, 250 by 250, no window.

Criteria, fixed before running: each moved point within 1e-6 m of pyproj's move of the same draw; every own distance
inside [inner, outer] and within 1e-6 m of the distance drawn; the band within 1e-6 m of the one recomputed; the
declared model not rejected by Kolmogorov-Smirnov at 0.01 (the other model's p recorded, not judged); a changed seed
moving every point; the draw unset moving every point where the distance draw does; no moved point carrying its
original's id or property values; every count of nearer originals, the count with k = 1 and the median k equal to the
brute force exactly; and no near tie, an original within 1e-6 m of a moved point's own distance, where strict < could
flip between geodesic implementations.

What this cannot establish: that the masking protects anyone (a seed published with the output undoes it, and k counts
points, not the people around them); that the area draw is the right choice for a study; or keeping points inside a
boundary or out of water, which the widget does since 0.9.0 when either is connected and this fixture does not connect.

Design record: fieldwork/TODO.md items 2 and 21 (gis-7), and Move points in a donut's release records 0.7.0 and 0.8.0.
"""
import math
import pathlib
import platform
import sys
from datetime import datetime, timezone

import numpy as np
import pyproj
import scipy
from scipy import stats

from .fixtures import load_fixture

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "donut-geomask-001.json"
RESULT = HERE.parent / "results" / "check-81-donut-geomask.json"
METRES_TOL = 1e-6
KS_ALPHA = 0.01
GEOD = pyproj.Geod(ellps="WGS84")


def draws(seed: int, n: int):
    """The declared generator: each point's bearing draw and distance draw, in input order."""
    state = seed % 2**32
    out = []
    for _ in range(n):
        state = (1664525 * state + 1013904223) % 2**32
        bearing = state / 2**32
        state = (1664525 * state + 1013904223) % 2**32
        out.append((bearing, state / 2**32))
    return out


def distance_of(u: float, inner: float, outer: float, draw: str) -> float:
    if draw == "area":
        return math.sqrt(inner * inner + u * (outer * outer - inner * inner))
    return inner + (outer - inner) * u


def lower_median(values):
    s = sorted(values)
    return s[(len(s) - 1) // 2]


def run(fixture_path: pathlib.Path = FIXTURE) -> dict:
    fixture, digest = load_fixture(fixture_path)
    points = fixture["input"]["points"]
    lon0 = np.array([p["coordinates"][0] for p in points], dtype=float)
    lat0 = np.array([p["coordinates"][1] for p in points], dtype=float)
    n = len(points)
    cases = []
    if not fixture["output"]["cases"]:
        cases.append({"name": "the cases", "figures": [{"what": "cases in the fixture", "fieldwork": 0,
                      "reference": "at least 1", "agrees": False}], "agrees": False})
    seen_draws = {}
    seen_exact = {}
    for c in fixture["output"]["cases"]:
        figures = []

        def add(what, a, b, agrees):
            figures.append({"what": what, "fieldwork": a, "reference": b, "agrees": bool(agrees)})

        o = c["options"]
        inner, outer, seed, draw = float(o["innerM"]), float(o["outerM"]), int(o["seed"]), o.get("radialDraw") or "distance"
        moved = c["moved"]
        add("one moved point per original", len(moved), n, len(moved) == n)
        ids = [m["id"] for m in moved]
        add("moved points named in input order", ids[:2], ["moved-1", "moved-2"], ids == [f"moved-{i + 1}" for i in range(n)])
        # NOTHING POINTS BACK (Gemini's review of PR #23): read from the moved points as the widget wrote them -- no moved
        # point's id or property value is its original's id or one of its original's property values.
        back = [m["id"] for m, p in zip(moved, points)
                if m["id"] == p["id"] or ({str(v) for v in (m.get("properties") or {}).values()}
                                          & ({p["id"]} | {str(v) for v in (p.get("properties") or {}).values()}))]
        add("no moved point carries its original's id or property values", back[:10], [],
            "properties" in moved[0] and back == [])
        lon1 = np.array([m["coordinates"][0] for m in moved], dtype=float)
        lat1 = np.array([m["coordinates"][1] for m in moved], dtype=float)
        # THE REDRAW: the declared generator, bearing then distance, carried by pyproj's direct geodesic.
        d = draws(seed, n)
        bearings = np.array([360.0 * b for b, _ in d])
        drawn = np.array([distance_of(u, inner, outer, draw) for _, u in d])
        lon_r, lat_r, _ = GEOD.fwd(lon0, lat0, bearings, drawn)
        _, _, gap = GEOD.inv(lon1, lat1, lon_r, lat_r)
        worst = float(np.max(gap))
        add("each moved point against pyproj's move of the same draw", f"worst {worst:.1e} m", f"within {METRES_TOL} m",
            worst <= METRES_TOL)
        # EVERY OWN DISTANCE, measured afresh from Fieldwork's points.
        _, _, own = GEOD.inv(lon0, lat0, lon1, lat1)
        inside = int(np.sum((own >= inner - METRES_TOL) & (own <= outer + METRES_TOL)))
        add(f"own distances inside [{inner:g}, {outer:g}] m", inside, n, inside == n)
        off = float(np.max(np.abs(own - drawn)))
        add("each own distance against the distance drawn", f"worst {off:.1e} m", f"within {METRES_TOL} m",
            off <= METRES_TOL)
        band = c["displacement"]
        reference_band = {"minimum": float(own.min()), "median": float(lower_median(own)), "maximum": float(own.max())}
        band_off = max(abs(band[k] - reference_band[k]) for k in reference_band)
        add("the displacement band (least, lower median, greatest)", band, reference_band, band_off <= METRES_TOL)
        # THE RADIAL DISTRIBUTION, against both models; only the declared one is judged.
        cdf = {"distance": lambda r: np.clip((r - inner) / (outer - inner), 0, 1),
               "area": lambda r: np.clip((r * r - inner * inner) / (outer * outer - inner * inner), 0, 1)}
        ks = {m: float(stats.kstest(own, cdf[m]).pvalue) for m in cdf}
        add(f"Kolmogorov-Smirnov p against the declared model, even over the {draw}", float(f"{ks[draw]:.3e}"),
            f"not below {KS_ALPHA}", ks[draw] >= KS_ALPHA)
        other = "area" if draw == "distance" else "distance"
        # The same u under both draws, each through its own model's distribution function, is u again: so a seed's
        # declared-model p is the same under both draws, and the other model's p is what tells them apart.
        # A CHANGED SEED, A CHANGED DRAW: the seed drives the moves rather than decorating them.
        key = (inner, outer, draw)
        # THE DRAW UNSET is the distance draw (Gemini's review of PR #23): a workflow saved before 0.7.0 moves where it did.
        if "radialDraw" not in o:
            same_as = seen_exact.get((inner, outer, seed, "distance"))
            identical = same_as is not None and bool(np.array_equal(same_as[0], lon1) and np.array_equal(same_as[1], lat1))
            add("with the draw unset, every point where the distance draw at the same seed puts it", identical, True, identical)
        seen_exact[(inner, outer, seed, draw)] = (lon1, lat1)
        # EVERY POINT, in metres (Gemini's review of PR #23): allclose in degrees would pass if one point of 250 moved.
        if key in seen_draws and seen_draws[key][0] != seed:
            _, _, shift = GEOD.inv(seen_draws[key][1], seen_draws[key][2], lon1, lat1)
            moved_all = int(np.sum(shift > METRES_TOL))
            add(f"another seed ({seen_draws[key][0]}) moves every point elsewhere", moved_all, n, moved_all == n)
        seen_draws.setdefault(key, (seed, lon1, lat1))
        # EACH MOVED POINT'S NEARER ORIGINALS, by brute force: every original from every moved point.
        counts, ties = [], 0
        for i in range(n):
            _, _, to_all = GEOD.inv(np.full(n, lon1[i]), np.full(n, lat1[i]), lon0, lat0)
            mine = to_all[i]
            counts.append(int(np.sum(to_all < mine)))
            ties += int(np.sum(np.abs(to_all - mine) <= METRES_TOL)) - 1
        given = [int(x) for x in c["nearerOriginals"]]
        wrong = [i + 1 for i, (a, b) in enumerate(zip(given, counts)) if a != b]
        add("each moved point's count of nearer originals, against brute force", wrong[:10], [],
            len(given) == n and wrong == [])
        # NO NEAR TIES (Gemini's review of PR #23): within 1e-6 m, strict < could flip between geodesic implementations.
        add("near ties (an original within 1e-6 m of the moved point's own distance)", ties, 0, ties == 0)
        k = sorted(x + 1 for x in counts)
        reference_k = {"ownNearest": sum(1 for x in k if x == 1), "median": lower_median(k), "count": n}
        add("moved points whose own original is nearest, and the median k", c["spatialK"], reference_k,
            c["spatialK"] == reference_k)
        cases.append({"name": c["name"], "draw": draw, "ks": {"declared": float(f"{ks[draw]:.3e}"), other: float(f"{ks[other]:.3e}")},
                      "spatialK": reference_k, "figures": figures, "agrees": all(f["agrees"] for f in figures)})
    return {
        "check": "81-donut-geomask",
        "ranAt": datetime.now(timezone.utc).isoformat(),
        "environment": {"runtime": f"{platform.python_implementation()} {platform.python_version()} on {platform.system()} {platform.machine()}",
                        "isPyodide": sys.platform == "emscripten", "pyproj": pyproj.__version__,
                        "scipy": scipy.__version__, "numpy": np.__version__},
        "fixture": {"id": fixture["fixtureId"], "sha256": digest, "application": fixture["application"],
                    "operation": fixture["operation"]},
        "criterion": {"moves": f"each moved point within {METRES_TOL} m of pyproj's WGS84 move of the redrawn bearing and distance",
                      "band": f"every own distance in [inner, outer] and within {METRES_TOL} m of the distance drawn; the band within {METRES_TOL} m",
                      "distribution": f"Kolmogorov-Smirnov against the declared model not below {KS_ALPHA}; the other model's p recorded",
                      "seed": "a changed seed moves every point; the draw unset is the distance draw",
                      "backReference": "no moved point carries its original's id or property values",
                      "k": "each count of strictly nearer originals, the count with k = 1 and the median k equal to brute force over every pair"},
        "cases": cases,
        "agrees": bool(cases) and all(c["agrees"] for c in cases),
        "notEstablished": [
            "That the masking protects anyone: the seed is published with the output, which undoes it, and k counts points, not the people living around them.",
            "That the area draw is the right choice for a study, which is the analyst's to judge.",
            "Keeping points inside a boundary or out of water: the widget does both since release 0.9.0 when a boundary or a water layer is connected, but this fixture connects neither, so this check does not exercise them.",
            "A Kolmogorov-Smirnov p above 0.01 fails to reject a model; it does not prove the draw follows it. The redraw is the proof; the test only shows the two agree in shape.",
            "Pyodide: this run is CPython unless the result says otherwise.",
        ],
    }


if __name__ == "__main__":
    import json
    report = run()
    RESULT.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("AGREES" if report["agrees"] else "DIVERGES")
    for c in report["cases"]:
        bad = [f for f in c["figures"] if not f["agrees"]]
        print(f"  {c['name']:52} {len(c['figures']) - len(bad)}/{len(c['figures'])}  ks {c['ks']}  k {c['spatialK']}")
        for f in bad[:10]:
            print("    DIVERGES", f)
    print(f"Wrote {RESULT.relative_to(HERE.parent.parent)}")
