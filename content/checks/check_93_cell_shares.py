"""Check 93: Sample a raster over areas, each cell by the share of it the area covers, against shapely's intersections.

Since release 0.13.0 (Fieldwork gis-4, 2026-12-25), Sample a raster can count each cell by the share of it an area
covers instead of whole by its centre. Fieldwork finds the share of each cell the outline crosses by Green's theorem in
its kernel (kernel/src/coverage.rs) and corrects the centre rule's sums over those cells (src/raster-coverage.ts).

The rules Fieldwork states, read here as the specification (the fixture's declaredParameters):

- A cell is the square its row and column give on the grid, in longitude and latitude.
- Its share is the area of the cell inside the polygon over the cell's area, both in longitude and latitude; holes are
  taken away, and a multipolygon's parts are added.
- An area's total is the sum of share times value over the cells with a value inside the raster's window; a cell with
  no data adds nothing and is counted apart; a cell beyond the window is counted as outside.
- `cells` counts cells with a share above zero and a value; `cellsCovered` adds their shares.
- The mean is the total over `cellsCovered`; the standard deviation weighs each cell's squared value by its share, of
  the cells as the whole population; the smallest and largest are of the cells with a share above zero.

How each figure is recomputed, by other authors: shapely (GEOS) intersects every cell of each area's bounding box with
the polygon and takes the intersection's planar area in degrees. Nothing here imports Fieldwork code, and the method
differs: GEOS clips polygons, Fieldwork integrates along the edges.

Criteria, fixed before running: every crossed cell's share within 1e-12 of shapely's; the same cells with a share above
zero; each total, `cellsCovered` and the mean within 1e-9 relative; the standard deviation within 1e-8 relative, as
the code holds it (a difference of two sums loses digits); the counts of cells, no-data cells and cells outside equal exactly; the smallest and largest equal exactly.

What this cannot establish: that a share in longitude and latitude is the share of the ground (a cell's two halves
north and south are not equal in area on the Earth, though at 0.25 degrees the difference is small); that a value is
spread evenly over its cell, which weighing by share assumes; or anything about a raster not on longitude and latitude.

Design record: fieldwork/docs/audits/gis_audit.md section 6, and Sample a raster's release record 0.13.0.
"""
import json
import math
import pathlib
import platform
import sys
from datetime import datetime, timezone

import shapely
from shapely.geometry import box, shape

from .fixtures import load_fixture

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "cell-shares-001.json"
RESULT = HERE.parent / "results" / "check-93-cell-shares.json"
SHARE_TOLERANCE = 1e-12
RELATIVE_TOLERANCE = 1e-9


def close(a, b, tol=RELATIVE_TOLERANCE):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def reference(geometry, grid, values):
    """Each cell's share by shapely, and the area's figures from them."""
    (ox, oy), (rx, ry) = grid["origin"], grid["resolution"]
    width, height, no_data = grid["width"], grid["height"], grid["noData"]
    polygon = shape(geometry)
    west, south, east, north = polygon.bounds
    cols = range(math.floor((west - ox) / rx) - 1, math.floor((east - ox) / rx) + 2)
    lo, hi = sorted(((north - oy) / ry, (south - oy) / ry))
    rows = range(math.floor(lo) - 1, math.floor(hi) + 2)
    cell_area = abs(rx * ry)
    shares = {}
    for r in rows:
        for c in cols:
            x0, x1 = ox + c * rx, ox + (c + 1) * rx
            y0, y1 = sorted((oy + r * ry, oy + (r + 1) * ry))
            s = polygon.intersection(box(x0, y0, x1, y1)).area / cell_area
            if s > 0:
                shares[(r, c)] = s
    total = covered = squares = 0.0
    cells = no_data_cells = outside = 0
    smallest = largest = None
    for (r, c), s in shares.items():
        if not (0 <= r < height and 0 <= c < width):
            outside += 1
            continue
        v = values[r * width + c]
        if v is None or not math.isfinite(v) or v == no_data:
            no_data_cells += 1
            continue
        total += s * v
        covered += s
        squares += s * v * v
        cells += 1
        smallest = v if smallest is None else min(smallest, v)
        largest = v if largest is None else max(largest, v)
    mean = total / covered if covered else None
    sd = math.sqrt(max(0.0, squares / covered - mean * mean)) if covered else None
    return shares, {"total": total if cells else None, "cells": cells, "cellsCovered": covered,
                    "cellsNoData": no_data_cells, "cellsOutside": outside,
                    "mean": mean, "sd": sd, "min": smallest, "max": largest}


def run(fixture_path: pathlib.Path = FIXTURE) -> dict:
    fixture, digest = load_fixture(fixture_path)
    grid = fixture["declaredParameters"]["grid"]
    values = fixture["input"]["values"]
    reported_cells = {}
    for cell in fixture["output"]["cells"]:
        reported_cells.setdefault(cell["area"], {})[(cell["row"], cell["col"])] = cell["share"]
    cases, agrees = [], True
    for area, reported in zip(fixture["input"]["areas"], fixture["output"]["areas"]):
        assert area["id"] == reported["id"]
        shares, figures = reference(area["geometry"], grid, values)
        # Fieldwork lists the cells its outline crosses; shapely every cell with a share. A cell wholly inside, crossed
        # by no edge, is 1 in shapely and absent from Fieldwork's list, and the centre rule counted it whole.
        theirs = reported_cells.get(area["id"], {})
        worst = 0.0
        missing = []
        for key, s in shares.items():
            if key in theirs:
                worst = max(worst, abs(theirs[key] - s))
            elif abs(s - 1.0) > SHARE_TOLERANCE:
                missing.append(list(key))
        extra = [list(k) for k, s in theirs.items() if s > SHARE_TOLERANCE and k not in shares]
        checks = {
            "shares": worst <= SHARE_TOLERANCE and not missing and not extra,
            "total": close(reported["total"], figures["total"]),
            "cellsCovered": close(reported["cellsCovered"], figures["cellsCovered"]),
            "mean": close(reported["mean"], figures["mean"]),
            "sd": close(reported["sd"], figures["sd"], 1e-8),
            "counts": (reported["cells"], reported["cellsNoData"], reported["cellsOutside"])
                      == (figures["cells"], figures["cellsNoData"], figures["cellsOutside"]),
            "range": (reported["min"], reported["max"]) == (figures["min"], figures["max"]),
        }
        case_agrees = all(checks.values())
        agrees &= case_agrees
        cases.append({"id": area["id"], "agrees": case_agrees, "checks": checks,
                      "worstShareDifference": worst, "missingCells": missing, "extraCells": extra,
                      "fieldwork": reported, "reference": figures})
    return {
        "check": "93-cell-shares",
        "ranAt": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "runtime": f"{platform.python_implementation()} {platform.python_version()} on {platform.system()} {platform.machine()}",
            "isPyodide": sys.platform == "emscripten",
            "shapely": shapely.__version__,
            "geos": shapely.geos_version_string,
        },
        "fixture": {"id": fixture["fixtureId"], "sha256": digest, "application": fixture["application"],
                    "operation": fixture["operation"], "declaredRule": fixture["declaredParameters"]["rule"]},
        "criterion": (f"each crossed cell's share within {SHARE_TOLERANCE:g} of shapely's intersection, the same cells; "
                      f"each total, cells covered and mean within {RELATIVE_TOLERANCE:g} relative and the standard "
                      "deviation within 1e-8; counts and the smallest and largest exactly"),
        "cases": cases,
        "agrees": bool(agrees),
        "notEstablished": [
            "That a share in longitude and latitude is the share of the ground: a cell's northern and southern halves differ in area on the Earth.",
            "That a value is spread evenly over its cell, which weighing by share assumes.",
            "Anything about a raster that is not on longitude and latitude.",
            "Pyodide: this run is CPython unless the result says otherwise.",
        ],
    }


if __name__ == "__main__":
    report = run()
    RESULT.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("AGREES" if report["agrees"] else "DIVERGES")
    for c in report["cases"]:
        print(f"  {c['id']:<28} {'agrees' if c['agrees'] else 'DIVERGES'}  worst share {c['worstShareDifference']:.1e}"
              + ("" if c["agrees"] else f"  {[k for k, v in c['checks'].items() if not v]}"))
