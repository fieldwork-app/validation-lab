"""Check 102: land per unit, a held level's units less their lakes and river areas, against shapely (GEOS) and PROJ (pyproj).

Fieldwork 0.238 item 16: a Polygon layer of a held level's units carries the boundaries repository's lists of lakes and
river areas, and land_km2 -- the unit less its lakes and less its river areas not already lake. Rwanda's districts
(lakes and rivers listed over the whole country; Rutsiro and Karongi on Lake Kivu) and four Brazilian municipalities
(rivers listed for Sudeste only, so Chuí, in Rio Grande do Sul, has no land figure), with features merged inside a list
and across its edge.

**Independent of Fieldwork, not of the lists' maker.** Nothing here imports Fieldwork code: every unit, lake and river
area is measured again from its polygon, and the columns are rebuilt from the rules the fixture declares. But the lists
Fieldwork reads were made by the boundaries repository's own Python scripts, with shapely and pyproj's geodesic area,
as this check is. A defect GEOS or PROJ's geodesic routine shared with those scripts would not show here. So every area
is also measured a second way -- PROJ's Lambert azimuthal equal-area projection centred on the unit, then a planar
area -- a different code path from the geodesic one, to the tolerance below.

- **Counts and empties**: exactly, the null of a merged feature's counts and of a unit the river list does not hold
  included.
- **Areas against Fieldwork**: within 0.0005 km² for each value the lists round to 3 decimals that went into the figure,
  plus 0.0005 km² for Fieldwork's own rounding. A unit's land rests on three rounded values, so within 0.002 km²; a
  merged feature of two units, within 0.0035 km².
- **The geodesic areas against the equal-area ones**: within 0.001 km² plus 1 part in 100,000 of the area.
- **lake_share**, the lakes' km² over the units': within 0.000005 for its own 5-decimal rounding, plus what the
  areas' 3-decimal rounding can move it, (0.0005 km² for each unit) × (1 + the share) ÷ the units' km².

Probes: land with the river areas left in, river areas not less their lakes, a land figure for Chuí, a merged
feature's counts added, a merged feature's lake shares averaged, a lake dropped and a hectare added to one unit's land
must each diverge.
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
from shapely import make_valid
from shapely.geometry import shape
from shapely.ops import unary_union

from .fixtures import load_fixture

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "land-area-001.json"
RESULT = HERE.parent / "results" / "check-102-land-area.json"
ROUNDED_KM2 = 0.0005
EQUAL_AREA_KM2 = 0.001
EQUAL_AREA_RELATIVE = 1e-5
SHARE_ROUNDING = 0.5e-5
GEOD = pyproj.Geod(ellps="WGS84")
AREAS = ("lake_km2", "unit_km2", "river_km2", "river_km2_not_lake", "land_km2")


def valid(geometry):
    g = shape(geometry)
    return g if g.is_valid else make_valid(g)


def geodesic_km2(g):
    return abs(GEOD.geometry_area_perimeter(g)[0]) / 1e6 if not g.is_empty else 0.0


def equal_area_km2(g, centre):
    if g.is_empty:
        return 0.0
    to = pyproj.Transformer.from_crs(4326, pyproj.CRS.from_proj4(
        f"+proj=laea +lat_0={centre.y} +lon_0={centre.x} +ellps=WGS84 +units=m +no_defs"), always_xy=True)
    return shapely.transform(g, lambda xy: np.column_stack(to.transform(xy[:, 0], xy[:, 1]))).area / 1e6


def measure_unit(unit, lakes, rivers):
    """One unit's figures from its polygons, by the declared rules, each area measured both ways."""
    g = valid(unit["geometry"])
    centre = g.representative_point()
    both = lambda x: (geodesic_km2(x), equal_area_km2(x, centre))
    lake_parts = [x for x in (g.intersection(l) for l in lakes) if geodesic_km2(x) > 0]
    river_parts = [x for x in (g.intersection(r) for r in rivers) if geodesic_km2(x) > 0]
    unit_km2 = both(g)
    lake_areas = [both(x) for x in lake_parts]
    lake_km2 = tuple(sum(a[i] for a in lake_areas) for i in (0, 1))
    m = {"unit_km2": unit_km2, "lake_km2": lake_km2, "lakes": len(lake_parts)}
    if not unit["inRiverList"]:
        return {**m, "inRiverList": False}
    river = unary_union(river_parts) if river_parts else shapely.Polygon()
    all_lakes = unary_union(lakes) if lakes else shapely.Polygon()
    return {**m, "inRiverList": True, "rivers": len(river_parts), "river_km2": both(river),
            "river_km2_not_lake": both(river.difference(all_lakes))}


def expected(fixture):
    measured = {}
    for level in fixture["input"]["levels"]:
        lakes = [valid(l["geometry"]) for l in level["lakes"]]
        rivers = [valid(r["geometry"]) for r in level["rivers"]]
        for u in level["units"]:
            measured[(level["boundaryID"], u["shapeID"])] = measure_unit(u, lakes, rivers)
    out = []
    for case in fixture["input"]["cases"]:
        ms = [measured[(case["boundaryID"], u)] for u in case["units"]]
        one = len(ms) == 1
        add = lambda key, i: sum(m[key][i] for m in ms)
        cols = {"lakes": ms[0]["lakes"] if one else None, "lake_km2": (add("lake_km2", 0), add("lake_km2", 1)),
                "unit_km2": (add("unit_km2", 0), add("unit_km2", 1))}
        cols["lake_share"] = cols["lake_km2"][0] / cols["unit_km2"][0] if cols["unit_km2"][0] > 0 else None
        rivers = all(m["inRiverList"] for m in ms)
        if rivers:
            cols.update({"rivers": ms[0]["rivers"] if one else None,
                         "river_km2": (add("river_km2", 0), add("river_km2", 1)),
                         "river_km2_not_lake": (add("river_km2_not_lake", 0), add("river_km2_not_lake", 1))})
            cols["land_km2"] = tuple(cols["unit_km2"][i] - cols["lake_km2"][i] - cols["river_km2_not_lake"][i] for i in (0, 1))
        else:
            cols.update({"rivers": None, "river_km2": None, "river_km2_not_lake": None, "land_km2": None})
        out.append({"name": case["name"], "terms": len(ms), "columns": cols})
    return out


def compare(ours, theirs):
    results = []
    if len(ours) != len(theirs):
        return [{"agrees": False, "why": f"{len(ours)} cases against {len(theirs)}"}]
    for a, b in zip(ours, theirs):
        checks, gaps = {"name": a["name"] == b["name"]}, {}
        share, ref_share, unit = a["columns"]["lake_share"], b["columns"]["lake_share"], b["columns"]["unit_km2"][0]
        if share is None or ref_share is None:
            checks["lake_share"] = share is None and ref_share is None
        else:
            allowed = SHARE_ROUNDING + ROUNDED_KM2 * b["terms"] * (1 + ref_share) / unit
            checks["lake_share"] = abs(share - ref_share) <= allowed + 1e-12
            gaps["lake_share"] = {"fieldwork": share, "measured": round(ref_share, 8), "gap": round(abs(share - ref_share), 8),
                                  "allowed": allowed}
        for key in ("lakes", "rivers"):
            checks[key] = a["columns"][key] == b["columns"][key]
        for key in AREAS:
            fw, ref = a["columns"][key], b["columns"][key]
            if ref is None or fw is None:
                checks[key] = fw is None and ref is None
                continue
            # The rounded values a figure rests on: each area is one per unit, land three per unit.
            rounded = b["terms"] * (3 if key == "land_km2" else 1)
            allowed = ROUNDED_KM2 * rounded + ROUNDED_KM2
            gap = abs(fw - ref[0])
            two_ways = abs(ref[0] - ref[1]) <= EQUAL_AREA_KM2 + EQUAL_AREA_RELATIVE * abs(ref[0])
            checks[key] = gap <= allowed + 1e-9 and two_ways
            gaps[key] = {"fieldwork": fw, "geodesic": round(ref[0], 6), "equalArea": round(ref[1], 6),
                         "gap": round(gap, 6), "allowed": allowed}
        results.append({"name": a["name"], "agrees": all(checks.values()), "checks": checks, "areas": gaps,
                        "lakes": a["columns"]["lakes"], "rivers": a["columns"]["rivers"]})
    return results


def probes(fixture, theirs):
    ours = fixture["output"]["cases"]

    def case(c, name):
        return next(x for x in c if x["name"] == name)["columns"]

    def rivers_left_in(c):
        x = case(c, "Rusizi")
        x["land_km2"] = round(x["unit_km2"] - x["lake_km2"], 3)

    def rivers_not_less_lakes(c):
        x = case(c, "Santa Clara d'Oeste")
        x["river_km2_not_lake"] = x["river_km2"]
        x["land_km2"] = round(x["unit_km2"] - x["lake_km2"] - x["river_km2"], 3)

    def land_outside_the_list(c):
        x = case(c, "Chuí")
        x["land_km2"] = round(x["unit_km2"] - x["lake_km2"], 3)

    def counts_added(c):
        case(c, "Rutsiro and Karongi, merged")["lakes"] = 2

    def shares_averaged(c):
        x = case(c, "Rutsiro and Karongi, merged")
        x["lake_share"] = round((case(c, "Rutsiro")["lake_share"] + case(c, "Karongi")["lake_share"]) / 2, 5)

    def lake_dropped(c):
        x = case(c, "Rutsiro")
        x["land_km2"] = round(x["land_km2"] + x["lake_km2"], 3)
        x["lake_km2"] = 0

    def hectare_added(c):
        case(c, "Nyaruguru")["land_km2"] += 0.01

    out = {}
    for name, plant in [("river areas left in land", rivers_left_in), ("river areas not less their lakes", rivers_not_less_lakes),
                        ("land outside the river list", land_outside_the_list), ("merged counts added", counts_added),
                        ("merged lake shares averaged", shares_averaged),
                        ("a lake dropped", lake_dropped), ("a hectare added", hectare_added)]:
        planted = copy.deepcopy(ours)
        plant(planted)
        out[name] = not all(r["agrees"] for r in compare(planted, theirs))
    return out


def run():
    fixture, digest = load_fixture(FIXTURE)
    theirs = expected(fixture)
    results = compare(fixture["output"]["cases"], theirs)
    planted = probes(fixture, theirs)
    agrees = all(r["agrees"] for r in results) and all(planted.values())
    return {
        "check": "102-land-area",
        "ranAt": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "runtime": f"{platform.python_implementation()} {platform.python_version()} on {platform.system()} {platform.machine()}",
            "isPyodide": sys.platform == "emscripten",
            "shapely": shapely.__version__, "geos": shapely.geos_version_string,
            "pyproj": pyproj.__version__, "proj": pyproj.proj_version_str,
        },
        "fixture": {"id": fixture["fixtureId"], "sha256": digest, "application": fixture["application"],
                    "operation": fixture["operation"]},
        "criterion": (f"case names and counts and empties exactly; lake_share within {SHARE_ROUNDING:g} plus "
                      f"{ROUNDED_KM2:g} km² a unit times (1 + the share) over the units' km²; each area within {ROUNDED_KM2:g} km² for every value rounded to 3 "
                      f"decimals that went into it, plus {ROUNDED_KM2:g} km² for Fieldwork's own rounding, of the geodesic "
                      f"area measured here; each geodesic area within {EQUAL_AREA_KM2:g} km² plus {EQUAL_AREA_RELATIVE:g} of "
                      "itself of the same area in an equal-area projection centred on the unit; and every planted error "
                      "diverging"),
        "cases": results,
        "probes": planted,
        "agrees": bool(agrees),
        "notEstablished": [
            "That the lists' maker is right where GEOS or PROJ is wrong: the boundaries repository's scripts use shapely "
            "and pyproj's geodesic area, as this check does. The equal-area measure is a second code path inside PROJ, "
            "not a second library.",
            "That the units, lakes and river areas are right: they are geoBoundaries', HydroLAKES' and OpenStreetMap's, "
            "measured as published. A river mapped only as a line has no area and is in no figure here.",
            "Other levels and countries: Rwanda's districts and four Brazilian municipalities; the other held levels "
            "are made by the same scripts and read by the same Fieldwork code, but are not measured here.",
            "Pyodide: this run is CPython unless the result says otherwise.",
        ],
    }


if __name__ == "__main__":
    report = run()
    RESULT.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("AGREES" if report["agrees"] else "DIVERGES")
    for c in report["cases"]:
        land = c.get("areas", {}).get("land_km2", {})
        print(f"  {c.get('name', '?'):<55} land {land.get('fieldwork')} vs {land.get('geodesic')} (equal-area "
              f"{land.get('equalArea')})  " + ("agrees" if c["agrees"] else "DIVERGES " + json.dumps(c.get("checks", c.get("why")))))
    print("  probes", report["probes"])
