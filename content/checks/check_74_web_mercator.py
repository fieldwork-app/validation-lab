"""Check 74: Raster input's Web Mercator reading against rasterio (GDAL): its transform and its reprojection.

Raster input 0.20.0 reads a GeoTIFF in Web Mercator (EPSG:3857), such as Meta's canopy height map CHMv2, onto a grid of
latitude and longitude. The fixture holds Mercator grids whose cells each say where they are (row * 1000 + column), and
the grid and cells Fieldwork read each of them onto.

**Independent.** Nothing here imports Fieldwork code. Two things are checked, each from the fixture's input alone:

- **The grid**, by the rule the fixture states, with GDAL's `transform` doing the projection (rasterio and pyproj
  together crash the browser kernel, see 00-kernel-check): cells square in degrees, as wide in
  longitude as the file's columns; rows counted from the equator; the rows kept those whose centres lie in the file's
  span of latitude, (south, north] — so a centre landing exactly on an edge belongs to the file below it, where it is
  the first row.
- **The cells**, by rasterio's `reproject` (GDAL's warper) from the Mercator grid onto the grid stated here, with
  nearest-neighbour resampling. GDAL takes the source cell under each target cell's centre; so should Fieldwork. The
  transform is exact (tolerance 0), not GDAL's default approximation to an eighth of a cell.

The cases are over Manila, Oslo (60° N, where about half the file's rows fall between centres), Cape Town (south of the
equator), across the equator, at CHMv2's own cell, 1.19 m, and two tiles whose seam lands exactly on a lattice centre.

**The seam.** The last two cases are the halves of one file, cut where a lattice centre falls. Beside the per-case
comparison, the rows the two keep are listed together: every row of the whole span, each exactly once, none twice and
none lost. Until 2026-12-16 the span was [south, north), so that centre was the northern tile's last row, which had no
file row under it and was clamped back — every cell of that row read differently split from unsplit.

**What it does not establish.**

- That CHMv2's heights are right: the cells here are synthetic, so a value read wrongly cannot hide behind a plausible one.
- Another resampling: Fieldwork offers nearest only, so a mean or a sum over the rows skipped is not checked.
- Files in other projections, which Raster input still refuses.
- The pictures the dialog draws from a file's overview, which are not reprojected.
- Sub-window reads: each case in the fixture reads the whole grid.
- That GDAL agrees on the seam row itself. Projected back, a centre sitting exactly on the file's edge comes out
  1.7e-11° outside GDAL's window, so its warper writes nodata there rather than reading a row. Those cells are counted
  and named under `onGDALsEdge`, and the row is checked by the stated rule and by the tiles holding every row once.
"""
import json
import pathlib
import platform
import sys
from datetime import datetime, timezone

import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject, transform

from .fixtures import load_fixture

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "web-mercator-001.json"
RESULT = HERE.parent / "results" / "check-74-web-mercator.json"
TOLERANCE_DEGREES = 1e-9
# WHEN A CENTRE COUNTS AS ON THE EDGE. The rule's own slack is a billionth of a cell, 3e-13° at 30 m, which is finer than
# GDAL's inverse Mercator and the lattice formula agree: across these cases they differ by up to 2e-11°. So the same 1e-9°
# as the grid comparison is allowed here, applied to both bounds. Centres are a whole cell apart — 2.7e-4° at 30 m — so a
# slack 5 orders of magnitude smaller cannot move a centre that genuinely lies inside the span.
EDGE_DEGREES = TOLERANCE_DEGREES


def grid_here(source):
    """The grid by the stated rule, with GDAL's projection."""
    (x0, y0), (dx, dy), width, height = source["origin"], source["resolution"], source["width"], source["height"]
    (west, east, _), (north, _, south) = transform("EPSG:3857", "EPSG:4326", [x0, x0 + width * dx, x0], [y0, y0, y0 + height * dy])
    cell = (east - west) / width
    # The span is half-open the other way round from an image's: (south, north]. A centre exactly on the edge between two
    # tiles is the southern tile's first row, not the northern tile's last, so the two keep every row once between them.
    centres = [j for j in range(int(np.floor(south / cell)) - 2, int(np.ceil(north / cell)) + 2)
               if south + EDGE_DEGREES < (j + 0.5) * cell <= north + EDGE_DEGREES]
    top, bottom = max(centres), min(centres)
    return {"origin": [west, (top + 1) * cell], "resolution": [cell, -cell], "width": width, "height": top - bottom + 1}


def cells_here(source, grid):
    """rasterio's nearest-neighbour reprojection of the source onto the grid."""
    (x0, y0), (dx, dy), width, height = source["origin"], source["resolution"], source["width"], source["height"]
    rows, columns = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    cells = (rows * 1000 + columns).astype(np.float32)
    out = np.full((grid["height"], grid["width"]), np.nan, dtype=np.float32)
    (lon, lat), (cx, cy) = grid["origin"], grid["resolution"]
    reproject(cells, out, src_transform=Affine(dx, 0, x0, 0, dy, y0), src_crs="EPSG:3857",
              dst_transform=Affine(cx, 0, lon, 0, cy, lat), dst_crs="EPSG:4326",
              resampling=Resampling.nearest, src_nodata=None, dst_nodata=np.nan,
              # Exact: GDAL's default approximates the transform to an eighth of a cell, which can move a row at its edge.
              tolerance=0)
    return out


def compare(source, made):
    here = grid_here(source)
    theirs = made["grid"]
    grid_differs = {k: {"fieldwork": theirs[k], "here": here[k]} for k in ("width", "height")
                    if theirs[k] != here[k]}
    largest = max(abs(a - b) for a, b in zip(theirs["origin"] + theirs["resolution"], here["origin"] + here["resolution"]))
    expected_len = theirs["height"] * theirs["width"]
    raw = np.array(made["values"], dtype=np.float32)
    if raw.size != expected_len:
        grid_differs["valuesLength"] = {"fieldwork": int(raw.size), "expected": int(expected_len)}
        return {"name": source["name"], "source": [source["width"], source["height"]], "grid": [theirs["width"], theirs["height"]],
                "gridDiffers": grid_differs, "largestGridDifferenceDegrees": largest,
                "cellsCompared": 0, "cellsDiffering": 0, "firstDiffering": [],
                "fileRowsNotRead": source["height"], "agrees": False}
    want = cells_here(source, here if not grid_differs else theirs)
    got = raw.reshape(theirs["height"], theirs["width"])
    differ = np.argwhere(~((got == want) | (np.isnan(got) & np.isnan(want))))
    edge = on_gdals_edge(source, here if not grid_differs else theirs, differ, want)
    differ = np.array([rc for rc in differ if int(rc[0]) not in edge["rows"]], dtype=int).reshape(-1, 2)
    taken = {int(v) // 1000 for v in got[~np.isnan(got)].ravel()}
    return {"name": source["name"], "source": [source["width"], source["height"]], "grid": [theirs["width"], theirs["height"]],
            "gridDiffers": grid_differs, "largestGridDifferenceDegrees": largest,
            "cellsCompared": int(got.size), "cellsDiffering": int(len(differ)),
            "firstDiffering": [{"row": int(r), "column": int(c), "fieldwork": float(got[r, c]), "rasterio": float(want[r, c])}
                               for r, c in differ[:5]],
            "onGDALsEdge": {"rows": sorted(edge["rows"]), "cells": edge["cells"], "furthestDegrees": edge["furthest"]},
            "fileRowsNotRead": source["height"] - len(taken),
            "agrees": not grid_differs and largest <= TOLERANCE_DEGREES and not len(differ)}


def on_gdals_edge(source, grid, differ, want):
    """Rows where rasterio wrote nodata because the target centre lands on the source's own edge.

    A centre that sits exactly on the file's top edge is, in GDAL's own latitude, a fraction of a billionth of a degree
    outside it — the projection disagreement the grid comparison already allows — so GDAL's warper counts it outside the
    source and writes nodata, rather than reading a different row. It has no opinion there, and no opinion is not a
    disagreement. Only a row whose centre is within EDGE_DEGREES of an edge qualifies, and the distance is reported.
    """
    rows = {int(r) for r, c in differ if np.isnan(want[int(r), int(c)])}
    if not rows:
        return {"rows": set(), "cells": 0, "furthest": 0.0}
    (x0, y0), (dx, dy) = source["origin"], source["resolution"]
    (_, _, _), (north, _, south) = transform("EPSG:3857", "EPSG:4326", [x0, x0, x0], [y0, y0, y0 + source["height"] * dy])
    lat, cy = grid["origin"][1], grid["resolution"][1]
    past = {r: max(lat + (r + 0.5) * cy - north, south - (lat + (r + 0.5) * cy)) for r in sorted(rows)}
    on_edge = {r for r, degrees in past.items() if 0 <= degrees <= EDGE_DEGREES}
    return {"rows": on_edge, "cells": int(sum(1 for r, c in differ if int(r) in on_edge)),
            "furthest": max((past[r] for r in on_edge), default=0.0)}


def seam(fixture):
    """The two tiles meeting on a lattice centre: every row of the span, each exactly once."""
    pair = [(s, m) for s, m in zip(fixture["input"]["cases"], fixture["output"]["cases"]) if "seam" in s["name"]]
    if len(pair) != 2:
        return {"status": "not in this fixture", "tiles": [s["name"] for s, _ in pair]}
    rows = []
    for source, _ in pair:
        grid = grid_here(source)  # this check's own grid, not Fieldwork's, which `compare` has already read
        cell = grid["resolution"][0]
        top = int(round(grid["origin"][1] / cell)) - 1
        rows += [top - r for r in range(grid["height"])]
    whole = range(min(rows), max(rows) + 1)
    twice = sorted(j for j in set(rows) if rows.count(j) > 1)
    lost = sorted(j for j in whole if j not in rows)
    return {"status": "checked", "tiles": [s["name"] for s, _ in pair], "rows": len(rows),
            "latticeRows": len(whole), "keptTwice": twice, "lost": lost,
            "agrees": not twice and not lost and len(rows) == len(whole)}


def run(fixture_path=FIXTURE):
    fixture, digest = load_fixture(fixture_path)
    cases = [compare(s, m) for s, m in zip(fixture["input"]["cases"], fixture["output"]["cases"], strict=True)]
    tiles = seam(fixture)
    report = {"check": "74-web-mercator", "fixture": {"id": fixture["fixtureId"], "sha256": digest, "application": fixture["application"],
                          "operation": fixture["operation"]},
              "release": fixture["operation"]["release"],
              "agrees": bool(cases) and all(c["agrees"] for c in cases) and tiles.get("agrees", True),
              "cases": cases, "seam": tiles,
              "environment": {"python": platform.python_version(), "numpy": np.__version__, "rasterio": rasterio.__version__,
                              "gdal": rasterio.__gdal_version__},
              "ranAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "notEstablished": ["That CHMv2's heights are right: the cells are synthetic.",
                                 "Any resampling but nearest.",
                                 "Files in other projections, which Raster input refuses.",
                                 "The dialog's pictures drawn from a file's overview.",
                                 "Sub-window reads: each case in the fixture reads the whole grid.",
                                 "That GDAL agrees on a row whose centre lands on the file's own edge: its warper counts "
                                 "that centre outside the source, by 1.7e-11 of a degree, and writes nodata. The seam row "
                                 "is checked by the stated rule and by the two tiles holding every row once, not by the warper."]}
    if sys.platform != "emscripten":
        RESULT.parent.mkdir(parents=True, exist_ok=True)
        RESULT.write_text(json.dumps(report, indent=1) + "\n")
    return report


if __name__ == "__main__":
    rep = run()
    print("agrees:", rep["agrees"])
    for c in rep["cases"]:
        print(" ", c["name"], c["source"], "->", c["grid"], "; grid", c["gridDiffers"] or "same",
              f"(largest {c['largestGridDifferenceDegrees']:.1e}°)", "; cells differing", c["cellsDiffering"],
              "of", c["cellsCompared"], "; file rows not read", c["fileRowsNotRead"])
    print("  seam:", json.dumps(rep["seam"]))
