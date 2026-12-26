"""Check 95: a zipped Shapefile read with its .prj, against GDAL (through pyogrio) and PROJ (through pyproj).

Fieldwork gis-1 (2026-12-25): every vector door, Study area, Polygon layer, Line layer and Point data, reads a zipped
Shapefile through one reader. The `.prj` is required; WGS 84 longitude and latitude is read as it stands, a WGS 84 UTM
zone is converted to longitude and latitude, and anything else is refused. Rings are written per RFC 7946.

**Independent.** Nothing here imports Fieldwork code. GDAL's Shapefile driver reads each zip; PROJ takes a UTM layer's
coordinates to longitude and latitude. The fixtures are six made-up zips that GDAL itself wrote.

- **Layers**: the same names and kinds of shape in each zip.
- **The coordinate system**: GDAL's reading of the `.prj` names the same EPSG code; where Fieldwork refuses, GDAL finds
  no CRS (no `.prj`) or one that is neither WGS 84 nor a WGS 84 UTM zone.
- **Attributes**: every feature's columns, exactly.
- **Geometry**: the same parts, rings and vertices, each within 1e-9 degrees of PROJ's (Fieldwork rounds to 9
  decimals); every outline anticlockwise and every hole clockwise, as RFC 7946 writes them.

Probes: a vertex moved by 1e-8 degrees, a hole dropped, an attribute changed, a ring left in the Shapefile's winding
and a refusal not made must each diverge.
"""
import copy
import json
import math
import pathlib
import platform
import sys
import zipfile
from datetime import datetime, timezone

import pyogrio
import pyproj
import shapely
from shapely.geometry import mapping

from .fixtures import load_fixture, verified_asset

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "shapefile-001.json"
RESULT = HERE.parent / "results" / "check-95-shapefile.json"
VERTEX_TOLERANCE_DEGREES = 1e-9
KINDS = {"Point": "points", "MultiPoint": "points", "LineString": "lines", "MultiLineString": "lines",
         "Polygon": "polygons", "MultiPolygon": "polygons"}


def readable(epsg):
    return epsg == 4326 or (epsg is not None and (32601 <= epsg <= 32660 or 32701 <= epsg <= 32760))


def gdal_layers(path):
    """Each .shp in the zip, read by GDAL: its name, CRS, rows and geometry in longitude and latitude by PROJ."""
    with zipfile.ZipFile(path) as z:
        names = sorted(n[:-4] for n in z.namelist() if n.lower().endswith(".shp") and not n.startswith("__MACOSX/"))
    layers = []
    for name in names:
        frame = pyogrio.read_dataframe(f"/vsizip/{path}/{name}.shp")
        epsg = frame.crs.to_epsg() if frame.crs is not None else None
        if readable(epsg) and epsg != 4326:
            to = pyproj.Transformer.from_crs(epsg, 4326, always_xy=True)
            frame = frame.set_geometry(shapely.transform(frame.geometry.values, lambda xy: list(zip(*to.transform(xy[:, 0], xy[:, 1])))), crs=4326)
        rows = [{k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()} for row in frame.drop(columns="geometry").to_dict("records")]
        layers.append({"name": name, "epsg": epsg, "rows": rows,
                       "geometry": [None if g is None else mapping(g) for g in frame.geometry]})
    return layers


def parts(g):
    """A geometry as a list of parts, each a list of rings (or of one line or one point list)."""
    t, c = g["type"], g["coordinates"]
    if t == "Point":
        return [[[c]]]
    if t in ("MultiPoint", "LineString"):
        return [[list(c)]]
    if t in ("MultiLineString", "Polygon"):
        return [[list(r) for r in c]] if t == "Polygon" else [[list(r)] for r in c]
    return [[list(r) for r in p] for p in c]


def signed(ring):
    return sum((ring[j][0] - ring[i][0]) * (ring[j][1] + ring[i][1]) for i, j in zip(range(len(ring)), [len(ring) - 1, *range(len(ring) - 1)]))


def compare_geometry(ours, theirs, polygon):
    """Fieldwork's geometry against GDAL's. GDAL hands rings as the Shapefile stores them, outlines clockwise; Fieldwork
    writes them per RFC 7946, so each ring is compared reversed, and Fieldwork's winding is checked on its own."""
    a, b = parts(ours), parts(theirs)
    if len(a) != len(b) or any(len(x) != len(y) for x, y in zip(a, b)):
        return {"agrees": False, "why": f"parts and rings {[len(x) for x in a]} against GDAL's {[len(y) for y in b]}"}, 0.0
    worst, wound = 0.0, True
    for pa, pb in zip(a, b):
        for k, (ra, rb) in enumerate(zip(pa, pb)):
            if polygon:
                wound &= (signed(ra) > 0) == (k == 0)
                rb = [tuple(p) for p in reversed(rb)]
            if len(ra) != len(rb):
                return {"agrees": False, "why": "a ring of a different length"}, math.inf
            worst = max(worst, max(max(abs(p[0] - q[0]), abs(p[1] - q[1])) for p, q in zip(ra, rb)))
    ok = worst <= VERTEX_TOLERANCE_DEGREES and wound
    return {"agrees": ok, **({} if ok else {"why": "winding" if not wound else f"a vertex {worst:.1e} degrees from PROJ's"})}, worst


def compare_case(case, gdal):
    """One zip: Fieldwork's layers or refusal against GDAL's reading of it."""
    if "refused" in case:
        unreadable = [l for l in gdal if not readable(l["epsg"])]
        ok = bool(unreadable)
        return {"name": case["name"], "agrees": ok, "refused": case["refused"],
                "gdalCrs": [l["epsg"] for l in gdal],
                "checks": {"gdalFindsNoReadableCrs": ok}}
    ours = {l["name"]: l for l in case["layers"]}
    theirs = {l["name"]: l for l in gdal}
    checks = {"sameLayers": sorted(ours) == sorted(theirs)}
    worst, layers = 0.0, []
    for name in sorted(set(ours) & set(theirs)):
        o, t = ours[name], theirs[name]
        geoms = [compare_geometry(f["geometry"], g, o["kind"] == "polygons") for f, g in zip(o["features"], t["geometry"])]
        kinds = {KINDS[g["type"]] for g in t["geometry"] if g}
        layer = {"name": name, "kind": o["kind"], "crs": o["crs"], "gdalEpsg": t["epsg"], "features": len(o["features"]),
                 "checks": {"kind": kinds == {o["kind"]},
                            "crs": o["crs"] == f"EPSG:{t['epsg']}",
                            "count": len(o["features"]) == len(t["rows"]),
                            "attributes": [f["properties"] for f in o["features"]] == t["rows"],
                            "geometry": len(geoms) == len(t["geometry"]) and all(g[0]["agrees"] for g in geoms)}}
        layer["worstVertexDegrees"] = max([g[1] for g in geoms] or [0.0])
        whys = [g[0]["why"] for g in geoms if not g[0]["agrees"]]
        if whys:
            layer["why"] = whys[:3]
        worst = max(worst, layer["worstVertexDegrees"])
        layers.append(layer)
    checks["layers"] = all(all(l["checks"].values()) for l in layers)
    return {"name": case["name"], "agrees": all(checks.values()), "checks": checks, "layers": layers, "worstVertexDegrees": worst}


def probes(cases, gdal):
    """Planted errors, each of which must diverge."""
    def first_layer(c):
        return next(x for x in c if x["name"] == "zones-utm36s")["layers"][0]

    def moved(c):
        first_layer(c)["features"][2]["geometry"]["coordinates"][0][1][0] += 1e-8

    def no_hole(c):
        g = first_layer(c)["features"][0]["geometry"]
        g["coordinates"] = g["coordinates"][:1]

    def attribute(c):
        first_layer(c)["features"][1]["properties"]["zone"] = "Ile Nord"

    def winding(c):
        g = first_layer(c)["features"][2]["geometry"]
        g["coordinates"] = [list(reversed(r)) for r in g["coordinates"]]

    def not_refused(c):
        case = next(x for x in c if x["name"] == "zones-no-prj")
        case.pop("refused")
        case["layers"] = [{"name": "zones", "kind": "polygons", "crs": "EPSG:4326", "features": []}]

    out = {}
    for name, plant in {"vertexMoved1e-8": moved, "holeDropped": no_hole, "attributeChanged": attribute,
                        "shapefileWinding": winding, "noPrjRead": not_refused}.items():
        planted = copy.deepcopy(cases)
        plant(planted)
        out[name] = not all(compare_case(c, gdal[c["name"]])["agrees"] for c in planted)
    return out


def run():
    fixture, digest = load_fixture(FIXTURE)
    gdal, cases = {}, []
    for case in fixture["output"]["cases"]:
        asset = next(c["asset"] for c in fixture["input"]["cases"] if c["name"] == case["name"])
        path = FIXTURE.parent / asset
        verified_asset(fixture, path)
        gdal[case["name"]] = gdal_layers(path)
        cases.append(case)
    results = [compare_case(c, gdal[c["name"]]) for c in cases]
    planted = probes(cases, gdal)
    agrees = all(r["agrees"] for r in results) and all(planted.values())
    return {
        "check": "95-shapefile",
        "ranAt": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "runtime": f"{platform.python_implementation()} {platform.python_version()} on {platform.system()} {platform.machine()}",
            "isPyodide": sys.platform == "emscripten",
            "pyogrio": pyogrio.__version__, "gdal": pyogrio.__gdal_version_string__,
            "pyproj": pyproj.__version__, "proj": pyproj.proj_version_str, "shapely": shapely.__version__,
        },
        "fixture": {"id": fixture["fixtureId"], "sha256": digest, "application": fixture["application"],
                    "operation": fixture["operation"]},
        "criterion": (f"the same layers, kinds, EPSG code, attributes exactly and every vertex within {VERTEX_TOLERANCE_DEGREES:g} "
                      "degrees of GDAL's reading projected by PROJ, outlines anticlockwise and holes clockwise; a refusal only "
                      "where GDAL finds no CRS or one that is neither WGS 84 nor a WGS 84 UTM zone; and every planted error diverging"),
        "cases": results,
        "probes": planted,
        "agrees": bool(agrees),
        "notEstablished": [
            "Files GDAL did not write: these zips are GDAL's own, so a writer's quirks (ArcGIS, QGIS, older dBASE) are not here.",
            "Encodings other than UTF-8 by a .cpg; Windows Latin 1 by a .dbf language byte is in Fieldwork's unit tests only.",
            "dBASE dates and logicals, which GDAL writes as text from Python; they are in Fieldwork's unit tests on a hand-built .dbf.",
            "Deleted records, which GDAL does not write.",
            "Large files: these zips are under 4 KB; reading a country's layer has not been measured.",
            "Pyodide: this run is CPython unless the result says otherwise.",
        ],
    }


if __name__ == "__main__":
    report = run()
    RESULT.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("AGREES" if report["agrees"] else "DIVERGES")
    for c in report["cases"]:
        print(f"  {c['name']:<18} {'agrees' if c['agrees'] else 'DIVERGES ' + json.dumps(c['checks'])}"
              + (f"  worst {c.get('worstVertexDegrees', 0):.1e} deg" if "layers" in c else f"  refused; GDAL CRS {c['gdalCrs']}"))
        for l in c.get("layers", []):
            if not all(l["checks"].values()):
                print("     ", l["name"], l["checks"], l.get("why"))
    print("  probes", report["probes"])
