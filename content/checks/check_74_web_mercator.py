"""Check 74: Raster input's Web Mercator reading against rasterio (GDAL): its transform and its reprojection.

Raster input 0.20.0 reads a GeoTIFF in Web Mercator (EPSG:3857), such as Meta's canopy height map CHMv2, onto a grid of
latitude and longitude. The fixture holds Mercator grids whose cells each say where they are (row * 1000 + column), and
the grid and cells Fieldwork read each of them onto.

**Independent.** Nothing here imports Fieldwork code. Two things are checked, each from the fixture's input alone:

- **The grid**, by the rule the fixture states, with GDAL's `transform` doing the projection (rasterio and pyproj
  together crash the browser kernel, see 00-kernel-check): cells square in degrees, as wide in
  longitude as the file's columns; rows counted from the equator; the rows kept those whose centres lie in the file's
  span of latitude, [south, north).
- **The cells**, by rasterio's `reproject` (GDAL's warper) from the Mercator grid onto the grid stated here, with
  nearest-neighbour resampling. GDAL takes the source cell under each target cell's centre; so should Fieldwork. The
  transform is exact (tolerance 0), not GDAL's default approximation to an eighth of a cell.

The cases are over Manila, Oslo (60° N, where about half the file's rows fall between centres), Cape Town (south of the
equator), across the equator, and at CHMv2's own cell, 1.19 m.

**What it does not establish.**

- That CHMv2's heights are right: the cells here are synthetic, so a value read wrongly cannot hide behind a plausible one.
- Another resampling: Fieldwork offers nearest only, so a mean or a sum over the rows skipped is not checked.
- Files in other projections, which Raster input still refuses.
- The pictures the dialog draws from a file's overview, which are not reprojected.
- Sub-window reads: each case in the fixture reads the whole grid.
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


def grid_here(source):
    """The grid by the stated rule, with GDAL's projection."""
    (x0, y0), (dx, dy), width, height = source["origin"], source["resolution"], source["width"], source["height"]
    (west, east, _), (north, _, south) = transform("EPSG:3857", "EPSG:4326", [x0, x0 + width * dx, x0], [y0, y0, y0 + height * dy])
    cell = (east - west) / width
    centres = [j for j in range(int(np.floor(south / cell)) - 2, int(np.ceil(north / cell)) + 2)
               if south <= (j + 0.5) * cell < north]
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
    taken = {int(v) // 1000 for v in got[~np.isnan(got)].ravel()}
    return {"name": source["name"], "source": [source["width"], source["height"]], "grid": [theirs["width"], theirs["height"]],
            "gridDiffers": grid_differs, "largestGridDifferenceDegrees": largest,
            "cellsCompared": int(got.size), "cellsDiffering": int(len(differ)),
            "firstDiffering": [{"row": int(r), "column": int(c), "fieldwork": float(got[r, c]), "rasterio": float(want[r, c])}
                               for r, c in differ[:5]],
            "fileRowsNotRead": source["height"] - len(taken),
            "agrees": not grid_differs and largest <= TOLERANCE_DEGREES and not len(differ)}


def run(fixture_path=FIXTURE):
    fixture, digest = load_fixture(fixture_path)
    cases = [compare(s, m) for s, m in zip(fixture["input"]["cases"], fixture["output"]["cases"], strict=True)]
    report = {"check": "74-web-mercator", "fixture": {"id": fixture["fixtureId"], "sha256": digest, "application": fixture["application"],
                          "operation": fixture["operation"]},
              "release": fixture["operation"]["release"], "agrees": bool(cases) and all(c["agrees"] for c in cases), "cases": cases,
              "environment": {"python": platform.python_version(), "numpy": np.__version__, "rasterio": rasterio.__version__,
                              "gdal": rasterio.__gdal_version__},
              "ranAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "notEstablished": ["That CHMv2's heights are right: the cells are synthetic.",
                                 "Any resampling but nearest.",
                                 "Files in other projections, which Raster input refuses.",
                                 "The dialog's pictures drawn from a file's overview.",
                                 "Sub-window reads: each case in the fixture reads the whole grid."]}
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
