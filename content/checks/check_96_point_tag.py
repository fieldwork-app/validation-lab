"""Check 96: each point tagged with the polygon that holds it, against shapely (GEOS).

Fieldwork gis-5 (2026-12-26): Keep points inside the area, with a polygon layer connected, names the polygon that holds
each point and may copy chosen columns of that polygon onto it. Points outside every polygon may be kept too, with the
name and the copied columns empty.

**Independent.** Nothing here imports Fieldwork code. GEOS, through shapely, decides for each point and each polygon
whether the point is in the interior (`contains`) or on a ring (`touches`); the holder, the tags and the counts are then
rebuilt from the rules the fixture declares.

- **The holder**: the first polygon in layer order holding the point in its interior, else the first on whose boundary
  it lies, else none.
- **The tags**: the holder's name and each carried column's value, or null.
- **What is kept**: by keepBoundary and keepOutside, in the points' order.
- **The counts**: inside, on a boundary, outside, missing.

The polygons and the lattice of points sit on coordinates exact in binary, so a point on an edge is on it for both
implementations; a second lattice off the first falls between edges.

Probes: a point's zone changed, a carried value changed, a boundary point kept under the strict setting, an outside
point dropped when it should be kept, and the overlap given to the later polygon must each diverge.
"""
import copy
import json
import pathlib
import platform
import sys
from datetime import datetime, timezone

import shapely
from shapely.geometry import Point, shape

from .fixtures import load_fixture

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "point-tag-001.json"
RESULT = HERE.parent / "results" / "check-96-point-tag.json"


def located(feature):
    g = feature.get("geometry")
    c = (g or {}).get("coordinates") or []
    return len(c) >= 2 and all(isinstance(v, (int, float)) for v in c[:2])


def holder_of(point, polygons, order):
    inside = next((p for p in order if polygons[p].contains(point)), None)
    if inside is not None:
        return inside, "inside"
    edge = next((p for p in order if polygons[p].touches(point)), None)
    return (edge, "boundary") if edge is not None else (None, "outside")


def expected(fixture, order=None):
    inp = fixture["input"]
    attr, carry = inp["attribute"], inp["carry"]
    polygons = {p["id"]: shape(p["geometry"]) for p in inp["polygons"]}
    by_id = {p["id"]: p for p in inp["polygons"]}
    order = order or [p["id"] for p in inp["polygons"]]
    places = []
    for f in inp["points"]:
        places.append((f, holder_of(Point(f["geometry"]["coordinates"][:2]), polygons, order) if located(f) else (None, "missing")))

    def tag(f, holder):
        p = by_id.get(holder, {})
        props = p.get("properties", {})
        return {"id": f["properties"]["case_id"], attr: p.get("name") if holder else None,
                **{c: props.get(c) if holder else None for c in carry}}

    cases = []
    for s in inp["settings"]:
        counts = {"inside": 0, "boundary": 0, "outside": 0, "missing": 0}
        kept = []
        for f, (holder, where) in places:
            counts[where] += 1
            if where == "inside" or (where == "boundary" and s["keepBoundary"]):
                kept.append(tag(f, holder))
            elif s["keepOutside"]:
                kept.append(tag(f, None))
        cases.append({"name": s["name"], "counts": counts, "kept": kept})
    return cases


def compare(ours, theirs, attr):
    if [a["name"] for a in ours] != [b["name"] for b in theirs]:
        return [{"name": "settings", "agrees": False,
                 "checks": {"sameSettings": False}, "kept": 0, "tagged": 0}]
    out = []
    for a, b in zip(ours, theirs):
        ka = {k["id"]: k for k in a["kept"]}
        kb = {k["id"]: k for k in b["kept"]}
        order = [k["id"] for k in a["kept"]] == [k["id"] for k in b["kept"]]
        differing = [i for i in kb if i in ka and ka[i] != kb[i]]
        checks = {"counts": a["counts"] == b["counts"], "keptSet": set(ka) == set(kb), "keptOrder": order,
                  "tags": not differing}
        out.append({"name": a["name"], "agrees": all(checks.values()), "checks": checks,
                    "kept": len(a["kept"]), "tagged": sum(1 for k in a["kept"] if k[attr] is not None),
                    **({"differing": differing[:10]} if differing else {})})
    return out


def probes(fixture, theirs):
    attr = fixture["input"]["attribute"]
    ours = fixture["output"]["cases"]

    def zone(c):
        next(k for k in c[0]["kept"] if k[attr] == "Alpha")[attr] = "Beta"

    def carried(c):
        next(k for k in c[0]["kept"] if k["population"] is not None)["population"] += 1

    def boundary_kept(c):
        strict = next(x for x in c if x["name"] == "strict")
        loose = next(x for x in c if x["name"] == "boundary-kept-outside-kept")
        kept = {k["id"] for k in strict["kept"]}
        strict["kept"].append(next(k for k in loose["kept"] if k["id"] not in kept and k[attr] is not None))

    def outside_dropped(c):
        case = next(x for x in c if x["name"] == "strict-outside-kept")
        case["kept"].remove(next(k for k in case["kept"] if k[attr] is None))

    out = {}
    for name, plant in [("zone changed", zone), ("carried value changed", carried),
                        ("boundary point kept under strict", boundary_kept), ("outside point dropped", outside_dropped)]:
        planted = copy.deepcopy(ours)
        plant(planted)
        out[name] = not all(r["agrees"] for r in compare(planted, theirs, attr))
    # The overlap of B and C given to C: rebuilt with C before B, the lab's own answer must differ from Fieldwork's.
    order = [p["id"] for p in fixture["input"]["polygons"]]
    swapped = order[:1] + [order[2], order[1]] + order[3:]
    out["overlap given to the later polygon"] = not all(r["agrees"] for r in compare(ours, expected(fixture, swapped), attr))
    return out


def run():
    fixture, digest = load_fixture(FIXTURE)
    attr = fixture["input"]["attribute"]
    theirs = expected(fixture)
    results = compare(fixture["output"]["cases"], theirs, attr)
    planted = probes(fixture, theirs)
    agrees = all(r["agrees"] for r in results) and all(planted.values())
    return {
        "check": "96-point-tag",
        "ranAt": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "runtime": f"{platform.python_implementation()} {platform.python_version()} on {platform.system()} {platform.machine()}",
            "isPyodide": sys.platform == "emscripten",
            "shapely": shapely.__version__, "geos": shapely.geos_version_string,
        },
        "fixture": {"id": fixture["fixtureId"], "sha256": digest, "application": fixture["application"],
                    "operation": fixture["operation"]},
        "criterion": ("for every setting, the same counts, the same points kept in the same order, and for each the same "
                      "polygon name and carried values as GEOS's contains and touches give by the declared rules; and every "
                      "planted error diverging"),
        "cases": results,
        "probes": planted,
        "agrees": bool(agrees),
        "notEstablished": [
            "Points within a rounding error of an edge: every boundary point here is exactly on it; a point 1e-15 degrees off "
            "an edge is decided by each implementation's own exact arithmetic, which this does not compare.",
            "Real layers: these are four made-up zones; a country's health zones, with slivers and gaps between neighbours, "
            "have not been tried.",
            "Polygons crossing the antimeridian, and invalid polygons (self-crossing rings), which neither side repairs here.",
            "Speed: 838 points against four polygons; a line list of 100,000 against 500 zones has not been measured.",
            "Pyodide: this run is CPython unless the result says otherwise.",
        ],
    }


if __name__ == "__main__":
    report = run()
    RESULT.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("AGREES" if report["agrees"] else "DIVERGES")
    for c in report["cases"]:
        print(f"  {c['name']:<28} kept {c['kept']:>4}, tagged {c['tagged']:>4}  "
              + ("agrees" if c["agrees"] else "DIVERGES " + json.dumps(c["checks"]) + " " + str(c.get("differing"))))
    print("  probes", report["probes"])
