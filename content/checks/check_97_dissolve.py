"""Check 97: polygons combined by a column, against shapely (GEOS) and PROJ (pyproj).

Fieldwork gis-5 (2026-12-26): Combined area, given Combine by a column, makes one polygon per value of the column, the
union of the polygons holding it, with how many parts it holds and the sums of chosen number columns. Polygons with no
value join one group whose value is null.

**Independent.** Nothing here imports Fieldwork code. PROJ projects each polygon to EPSG:32636; GEOS unions each group
there; the groups, parts and sums are rebuilt from the rules the fixture declares.

- **The groups**: the same values in the order they first appear, the null group included.
- **parts and sums**: exactly.
- **The pieces**: as many separate pieces as GEOS's union has.
- **The area**: within 0.01 m² (Fieldwork rounds to 2 decimals) of GEOS's planar area in EPSG:32636.
- **The shape**: Fieldwork's polygon, projected the same way, differs from GEOS's union by under 1 m² of symmetric
  difference.

Probes: a population summed with the text value counted, the null group dropped, a hole filled, two pieces merged and a
vertex moved by 1 m must each diverge.
"""
import copy
import json
import pathlib
import platform
import sys
from datetime import datetime, timezone

import numpy as np
import pyproj
import shapely
from shapely.geometry import shape
from shapely.ops import unary_union

from .fixtures import load_fixture

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "dissolve-001.json"
RESULT = HERE.parent / "results" / "check-97-dissolve.json"
AREA_TOLERANCE_M2 = 0.01
SHAPE_TOLERANCE_M2 = 1.0
TO_UTM = pyproj.Transformer.from_crs(4326, 32636, always_xy=True)


def utm(geometry):
    return shapely.transform(shape(geometry), lambda xy: np.column_stack(TO_UTM.transform(xy[:, 0], xy[:, 1])))


def number(v):
    if v is None or (isinstance(v, str) and not v.strip()):
        return None
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return v
    try:
        return float(v.strip())
    except ValueError:
        return None


def expected(fixture):
    params, polygons = fixture["input"]["params"], fixture["input"]["polygons"]
    by, sums = params["groupBy"], params.get("sum", [])
    groups = {}
    for p in polygons:
        v = p["properties"].get(by)
        key = None if v is None or (isinstance(v, str) and not v.strip()) else v
        groups.setdefault(json.dumps(key), {"value": key, "members": []})["members"].append(p)
    out = []
    for g in groups.values():
        union = unary_union([utm(p["geometry"]) for p in g["members"]])
        pieces = len(union.geoms) if hasattr(union, "geoms") else 1
        props = {by: g["value"], "parts": len(g["members"])}
        for c in sums:
            props[c] = sum(n for n in (number(p["properties"].get(c)) for p in g["members"]) if n is not None)
        out.append({"properties": props, "pieces": pieces, "area": union.area, "union": union})
    return out


def compare(ours, theirs):
    results = []
    if len(ours) != len(theirs):
        return [{"agrees": False, "why": f"{len(ours)} polygons against {len(theirs)}"}]
    for a, b in zip(ours, theirs):
        mine = utm(a["geometry"])
        difference = mine.symmetric_difference(b["union"]).area
        checks = {"group": a["properties"] == b["properties"], "pieces": a["pieces"] == b["pieces"],
                  "area": abs(a["areaSquareMetres"] - b["area"]) <= AREA_TOLERANCE_M2,
                  "shape": difference < SHAPE_TOLERANCE_M2}
        results.append({"name": a["name"], "agrees": all(checks.values()), "checks": checks,
                         "properties": a["properties"], "pieces": a["pieces"],
                         "areaSquareMetres": a["areaSquareMetres"], "geosArea": round(b["area"], 6),
                         "symmetricDifferenceM2": difference})
    return results


def probes(fixture, theirs):
    ours = fixture["output"]["features"]
    to_lonlat = pyproj.Transformer.from_crs(32636, 4326, always_xy=True)

    def text_counted(c):
        next(f for f in c if f["name"] == "South")["properties"]["population"] += 1

    def null_dropped(c):
        c.pop(next(i for i, f in enumerate(c) if f["properties"]["district"] is None))

    def hole_filled(c):
        f = next(f for f in c if f["name"] == "South")
        f["geometry"]["coordinates"] = [[ring[0]] for ring in f["geometry"]["coordinates"]]

    def merged(c):
        f = next(f for f in c if f["name"] == "North")
        f["geometry"]["coordinates"] = f["geometry"]["coordinates"][:1]
        f["pieces"] = 1

    def moved(c):
        f = next(f for f in c if f["name"] == "North")
        x, y = TO_UTM.transform(*f["geometry"]["coordinates"][0][0][1])
        f["geometry"]["coordinates"][0][0][1] = list(to_lonlat.transform(x + 1, y))

    out = {}
    for name, plant in [("text value counted", text_counted), ("null group dropped", null_dropped),
                        ("hole filled", hole_filled), ("two pieces merged", merged), ("vertex moved 1 m", moved)]:
        planted = copy.deepcopy(ours)
        plant(planted)
        out[name] = not all(r["agrees"] for r in compare(planted, theirs))
    return out


def run():
    fixture, digest = load_fixture(FIXTURE)
    theirs = expected(fixture)
    results = compare(fixture["output"]["features"], theirs)
    planted = probes(fixture, theirs)
    agrees = all(r["agrees"] for r in results) and all(planted.values())
    return {
        "check": "97-dissolve",
        "ranAt": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "runtime": f"{platform.python_implementation()} {platform.python_version()} on {platform.system()} {platform.machine()}",
            "isPyodide": sys.platform == "emscripten",
            "shapely": shapely.__version__, "geos": shapely.geos_version_string,
            "pyproj": pyproj.__version__, "proj": pyproj.proj_version_str,
        },
        "fixture": {"id": fixture["fixtureId"], "sha256": digest, "application": fixture["application"],
                    "operation": fixture["operation"]},
        "criterion": (f"the same groups in the same order, parts and sums exactly, the same number of pieces, the area within "
                      f"{AREA_TOLERANCE_M2:g} m² of GEOS's union in EPSG:32636 and under {SHAPE_TOLERANCE_M2:g} m² of symmetric "
                      "difference from it; and every planted error diverging"),
        "features": [{k: v for k, v in r.items()} for r in results],
        "probes": planted,
        "agrees": bool(agrees),
        "notEstablished": [
            "Real layers: seven made-up rectangles; a ministry's health areas, whose shared borders are drawn twice and "
            "slightly differently, leave slivers this does not test.",
            "Floating-point sums of many values: the sums here are of a handful of integers.",
            "Columns other than one grouping column and one summed column.",
            "Polygons far from the zone's central meridian, where the planar area is stretched.",
            "Pyodide: this run is CPython unless the result says otherwise.",
        ],
    }


if __name__ == "__main__":
    report = run()
    RESULT.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("AGREES" if report["agrees"] else "DIVERGES")
    for f in report["features"]:
        print(f"  {f.get('name', '?'):<12} {json.dumps(f.get('properties'))}  pieces {f.get('pieces')}  "
              f"area {f.get('areaSquareMetres')} vs {f.get('geosArea')}  symdiff {f.get('symmetricDifferenceM2', 0):.2e}  "
              + ("agrees" if f["agrees"] else "DIVERGES " + json.dumps(f.get("checks", f.get("why")))))
    print("  probes", report["probes"])
