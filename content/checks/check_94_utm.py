"""Check 94: a raster in WGS84 UTM read in its own grid, against GDAL's projection (through rasterio) and shapely.

Fieldwork gis-2 (2026-12-25): every raster step reads a raster in WGS84 UTM (EPSG:32601-32660, 32701-32760) as it is
published, its cells never resampled. What meets the raster is taken into its grid: a point, an area's outline. The
projection is Fieldwork's kernel (Krüger's series to sixth order); an outline's edges, straight in longitude and
latitude as GeoJSON draws them, are cut until each piece lies within a millimetre of the projected edge.

**Independent.** Nothing here imports Fieldwork code. GDAL's `transform` (rasterio.warp) does the projection; shapely
does the geometry. The fixture gives the input in longitude and latitude and the rules in words; everything is
recomputed from them.

- **The projection**, forward at twelve places (Manila; on the equator; at a zone's edge and 5.5 degrees past its central
  meridian, as Sentinel-2 tiles reach; in the south; at 80 degrees north and south; by the antimeridian) and inverse at
  seven (a Sentinel-2 tile's corners, the false origins): within a micrometre and 1e-11 degrees.
- **The outline taken into the grid.** Every vertex given is in it, in order, where GDAL puts it; every vertex added
  lies on its edge, straight in longitude and latitude; and the projected edge, sampled at 2,000 points, lies within
  the stated millimetre of the pieces.
- **Points sampled**: 81 on a lattice over each grid and past its edges, each in the cell GDAL's easting and northing
  fall in. Exactly.
- **The cell-centre rule** (Sample a raster over areas): the cells whose centres lie in the outline, the outline's edges
  projected by GDAL at 2,000 points each; their total and count, and the count of those beyond the grid, exactly.
- **The all-touched rule** (Clip raster): the cells the outline touches at all, by shapely; the same cells.

Two grids: 20 m cells in zone 51 north by Manila, as Sentinel-2's band 11; 30 m cells in zone 34 south by Cape Town.
Four areas: a quadrilateral, one whose long edge runs 25 km past the grid and bows in UTM, one with a hole, a triangle.
"""
import json
import math
import pathlib
import platform
import sys
from datetime import datetime, timezone

import rasterio
import shapely
from rasterio.warp import transform
from shapely.geometry import LineString, Point, Polygon, box

from .fixtures import load_fixture

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "utm-001.json"
RESULT = HERE.parent / "results" / "check-94-utm.json"
FORWARD_TOLERANCE_M = 1e-6
INVERSE_TOLERANCE_DEGREES = 1e-11
# THE CUT. Fieldwork states its pieces lie within this of the projected edge; the reference edge is sampled finely enough
# that its own chords stray by micrometres, well inside it.
EDGE_TOLERANCE_M = 1e-3
SAMPLES_PER_EDGE = 2000
VERTEX_TOLERANCE_M = 1e-6
ON_EDGE_TOLERANCE_DEGREES = 1e-10


def forward(crs, points):
    xs, ys = transform("EPSG:4326", crs, [p[0] for p in points], [p[1] for p in points])
    return list(zip(xs, ys))


def inverse(crs, points):
    lons, lats = transform(crs, "EPSG:4326", [p[0] for p in points], [p[1] for p in points])
    return list(zip(lons, lats))


def projected_edge(crs, a, b, n=SAMPLES_PER_EDGE):
    """An edge straight in longitude and latitude, sampled at n + 1 points and projected by GDAL."""
    return forward(crs, [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(n + 1)])


def rings_of(geometry):
    return [geometry["coordinates"]] if geometry["type"] == "Polygon" else geometry["coordinates"]


def check_ring(crs, given, cut):
    """The ring given in degrees against the ring Fieldwork cut in the grid."""
    vertices = forward(crs, given)
    # EVERY VERTEX GIVEN, IN ORDER: each found in the cut ring at or after the last.
    at, found = 0, []
    for v in vertices:
        while at < len(cut) and math.dist(cut[at], v) > VERTEX_TOLERANCE_M:
            at += 1
        if at == len(cut):
            return {"agrees": False, "why": f"vertex {v} not in the cut ring, in order"}
        found.append(at)
    worst_off_edge, worst_from_curve = 0.0, 0.0
    for k in range(len(given) - 1):
        a, b = given[k], given[k + 1]
        pieces = cut[found[k]:found[k + 1] + 1]
        # EACH VERTEX ADDED LIES ON ITS EDGE: back in degrees, on the straight segment from a to b.
        for lon, lat in inverse(crs, pieces[1:-1]):
            worst_off_edge = max(worst_off_edge, LineString([a, b]).distance(Point(lon, lat)))
        # THE PROJECTED EDGE LIES ON THE PIECES, to the stated millimetre.
        line = LineString(pieces) if len(pieces) > 1 else Point(pieces[0])
        worst_from_curve = max(worst_from_curve, max(line.distance(Point(p)) for p in projected_edge(crs, a, b)))
    return {"agrees": worst_off_edge <= ON_EDGE_TOLERANCE_DEGREES and worst_from_curve <= EDGE_TOLERANCE_M + VERTEX_TOLERANCE_M,
            "pieces": len(cut) - 1, "edges": len(given) - 1,
            "worstAddedVertexOffEdgeDegrees": worst_off_edge, "worstEdgeFromPiecesMetres": worst_from_curve}


def outline_in_grid(crs, geometry):
    """The outline in the grid by GDAL: every edge sampled at SAMPLES_PER_EDGE points."""
    parts = []
    for polygon in rings_of(geometry):
        rings = []
        for ring in polygon:
            points = []
            for k in range(len(ring) - 1):
                points.extend(projected_edge(crs, ring[k], ring[k + 1])[:-1])
            rings.append(points + [points[0]])
        parts.append(Polygon(rings[0], rings[1:]))
    return shapely.union_all(parts)


def cells_by_rule(grid, outline):
    (ox, oy), (rx, ry), width, height = grid["origin"], grid["resolution"], grid["width"], grid["height"]
    west, south, east, north = outline.bounds
    c0, c1 = math.floor((west - ox) / rx), math.ceil((east - ox) / rx)
    r0, r1 = math.floor((north - oy) / ry), math.ceil((south - oy) / ry)
    centre, touched, outside = set(), set(), 0
    shapely.prepare(outline)
    prepared = outline
    for r in range(r0, r1):
        for c in range(c0, c1):
            x0, y1 = ox + c * rx, oy + r * ry
            # BEYOND THE GRID: counted where its centre, on the grid's lattice carried on, lies in the outline.
            if not (0 <= r < height and 0 <= c < width):
                outside += prepared.contains(Point(x0 + rx / 2, y1 + ry / 2))
                continue
            cell = box(x0, y1 + ry, x0 + rx, y1)
            if prepared.intersects(cell):
                touched.add((r, c))
                if prepared.contains(Point(x0 + rx / 2, y1 + ry / 2)):
                    centre.add((r, c))
    return centre, touched, outside


def run(fixture_path: pathlib.Path = FIXTURE) -> dict:
    fixture, digest = load_fixture(fixture_path)
    given, reported = fixture["input"], fixture["output"]
    # THE PROJECTION.
    fw = reported["projection"]
    worst_forward = max(math.dist(f["xy"], forward(f["crs"], [f["lonLat"]])[0]) for f in fw["forward"])
    worst_inverse = max(max(abs(a - b) for a, b in zip(f["lonLat"], inverse(f["crs"], [f["xy"]])[0])) for f in fw["inverse"])
    projection = {"agrees": worst_forward <= FORWARD_TOLERANCE_M and worst_inverse <= INVERSE_TOLERANCE_DEGREES,
                  "worstForwardMetres": worst_forward, "worstInverseDegrees": worst_inverse,
                  "forward": len(fw["forward"]), "inverse": len(fw["inverse"])}
    agrees = projection["agrees"]
    cases = []
    for case, out in zip(given["cases"], reported["cases"]):
        assert case["name"] == out["name"]
        grid, crs = case["grid"], case["grid"]["crs"]
        (ox, oy), (rx, ry) = grid["origin"], grid["resolution"]
        # POINTS SAMPLED in the cell their easting and northing fall in.
        expected = []
        for x, y in forward(crs, case["points"]):
            c, r = math.floor((x - ox) / rx), math.floor((y - oy) / ry)
            expected.append(r * 1000 + c if 0 <= r < grid["height"] and 0 <= c < grid["width"] else None)
        sampled = {"agrees": expected == out["sampled"], "points": len(expected),
                   "inCells": sum(v is not None for v in expected),
                   "differing": [i for i, (a, b) in enumerate(zip(expected, out["sampled"])) if a != b]}
        areas = []
        for area, got in zip(case["areas"], out["areas"]):
            assert area["id"] == got["id"]
            given_rings = [ring for polygon in rings_of(area["geometry"]) for ring in polygon]
            cut_rings = [ring for polygon in ([got["inGrid"]] if area["geometry"]["type"] == "Polygon" else got["inGrid"]) for ring in polygon]
            rings = [check_ring(crs, g, c) for g, c in zip(given_rings, cut_rings)]
            centre, touched, outside = cells_by_rule(grid, outline_in_grid(crs, area["geometry"]))
            total = sum(r * 1000 + c for r, c in centre)
            kept = {tuple(k) for k in got["allTouched"]["kept"]}
            checks = {"rings": len(given_rings) == len(cut_rings) and all(r["agrees"] for r in rings),
                      "centre": (got["centre"]["total"], got["centre"]["cells"]) == (total, len(centre)),
                      "centreOutside": got["centre"]["cellsOutside"] == outside,
                      "allTouched": kept == touched}
            areas.append({"id": area["id"], "agrees": all(checks.values()), "checks": checks, "rings": rings,
                          "reference": {"centre": {"total": total, "cells": len(centre), "cellsOutside": outside},
                                        "allTouched": len(touched)},
                          "fieldwork": {"centre": got["centre"], "allTouched": len(kept)},
                          "allTouchedOnlyFieldwork": sorted(map(list, kept - touched)),
                          "allTouchedOnlyReference": sorted(map(list, touched - kept))})
        case_agrees = sampled["agrees"] and all(a["agrees"] for a in areas)
        agrees &= case_agrees
        cases.append({"name": case["name"], "crs": crs, "agrees": case_agrees, "sampled": sampled, "areas": areas})
    return {
        "check": "94-utm",
        "ranAt": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "runtime": f"{platform.python_implementation()} {platform.python_version()} on {platform.system()} {platform.machine()}",
            "isPyodide": sys.platform == "emscripten",
            "rasterio": rasterio.__version__, "gdal": rasterio.__gdal_version__,
            "shapely": shapely.__version__, "geos": shapely.geos_version_string,
        },
        "fixture": {"id": fixture["fixtureId"], "sha256": digest, "application": fixture["application"],
                    "operation": fixture["operation"]},
        "criterion": (f"forward within {FORWARD_TOLERANCE_M:g} m and inverse within {INVERSE_TOLERANCE_DEGREES:g} degrees of GDAL; "
                      f"each outline's given vertices in it, in order, within {VERTEX_TOLERANCE_M:g} m, each added vertex on its edge "
                      f"within {ON_EDGE_TOLERANCE_DEGREES:g} degrees, and each projected edge within {EDGE_TOLERANCE_M:g} m of the pieces; "
                      "the points' values, the cell-centre totals and counts, and the all-touched cells exactly"),
        "projection": projection,
        "cases": cases,
        "agrees": bool(agrees),
        "notEstablished": [
            "That a file's own CRS tags are right: the grids here are made up, and a GeoTIFF's tags are a claim.",
            "The drawn copy a Map shows, which is taken onto longitude and latitude for drawing only.",
            "Contour lines and Travel over ground in a UTM grid, which have unit tests but no check here.",
            "Datums other than WGS84, and projected systems other than UTM, which Fieldwork refuses.",
            "That the grid's metres are the ground's: within a zone they differ by the scale factor, up to about 0.1%.",
            "Pyodide: this run is CPython unless the result says otherwise.",
        ],
    }


if __name__ == "__main__":
    report = run()
    RESULT.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("AGREES" if report["agrees"] else "DIVERGES")
    p = report["projection"]
    print(f"  projection  {'agrees' if p['agrees'] else 'DIVERGES'}  forward {p['worstForwardMetres']:.1e} m, inverse {p['worstInverseDegrees']:.1e} deg")
    for c in report["cases"]:
        print(f"  {c['name']:<16} points {'agree' if c['sampled']['agrees'] else 'DIVERGE ' + str(c['sampled']['differing'])}")
        for a in c["areas"]:
            worst = max(r.get("worstEdgeFromPiecesMetres", math.inf) for r in a["rings"])
            print(f"    {a['id']:<14} {'agrees' if a['agrees'] else 'DIVERGES ' + str([k for k, v in a['checks'].items() if not v])}"
                  f"  edge {worst:.1e} m, pieces {[r.get('pieces') for r in a['rings']]}")
