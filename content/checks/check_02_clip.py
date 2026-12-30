"""Check 02: Fieldwork Clip raster against rasterio.mask.

Rebuilds each clip case from the GeoTIFF, the cutline and the case options, then
compares the cropped window, the included-cell set and the retained values.

A second fixture, clip-on-edge-001, holds cutlines whose edges pass exactly through cell
centres. Whether such a centre is inside is decided by floating-point rounding on both
sides, and rasterio's answer itself changes with the grid. Those cells are reported apart,
as "on an edge, decided by rounding", neither agreement nor disagreement; any other cell
that differs there is a disagreement like any other.
Independent by construction: nothing here imports Fieldwork code.
Design record: fieldwork/docs/experiments/41-validation-lab.md
"""
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

from .fixtures import load_fixture, verified_asset

import numpy as np
import rasterio
import rasterio.mask
import scipy
import shapely
from scipy.ndimage import binary_dilation

ROOT = Path(__file__).resolve().parent.parent




def rows_to_mask(rows: list[str]) -> np.ndarray:
    return np.array([[c == "1" for c in row] for row in rows], dtype=bool)


def reference_mask(tif: Path, cutline: dict, all_touched: bool):
    """rasterio's own clip: returns the included mask and the cropped window."""
    with rasterio.open(tif) as dataset:
        data, transform = rasterio.mask.mask(
            dataset, [cutline], all_touched=all_touched, crop=True, filled=True, nodata=np.nan
        )
    band = data[0]
    return ~np.isnan(band), transform, band


# A centre within this fraction of a cell of the cutline is on it: a ten-millionth of the smaller cell side, 1e-9
# degrees on this 0.01-degree grid. Far below any real distance between a centre and an edge, far above the rounding
# of either side's arithmetic, and in the grid's own units, so it holds on a finer grid or one in metres.
ON_CUTLINE_CELLS = 1e-7


def centre_on_cutline(boundary, x: float, y: float, resolution) -> bool:
    tolerance = ON_CUTLINE_CELLS * min(abs(resolution[0]), abs(resolution[1]))
    return bool(boundary.distance(shapely.geometry.Point(x, y)) < tolerance)


def centres_on_cutline(grid: dict, cutline: dict, ref_full, fw_full) -> dict:
    """Every centre on the cutline in the grid, and which side kept each."""
    boundary = shapely.geometry.shape(cutline).boundary
    res_x, res_y = grid["resolution"]
    kept = {"both": 0, "rasterioOnly": 0, "fieldworkOnly": 0, "neither": 0}
    cells = []
    for row in range(grid["height"]):
        for column in range(grid["width"]):
            x = grid["origin"][0] + (column + 0.5) * res_x
            y = grid["origin"][1] + (row + 0.5) * res_y
            if not centre_on_cutline(boundary, x, y, grid["resolution"]):
                continue
            r, f = bool(ref_full[row, column]), bool(fw_full[row, column])
            kept["both" if r and f else "rasterioOnly" if r else "fieldworkOnly" if f else "neither"] += 1
            cells.append({"row": row, "column": column, "longitude": x, "latitude": y, "reference": r, "fieldwork": f})
    return {"centresOnCutline": len(cells), "kept": kept, "cells": cells}


def compare_case(case: dict, tif: Path, cutline: dict, grid: dict, p_cutline: dict) -> dict:
    options = case["options"]
    method, margin = options["method"], options.get("marginPixels", 0)
    all_touched = method == "all-touched"
    ref_mask, ref_transform, ref_band = reference_mask(tif, cutline, all_touched)
    fw_mask = rows_to_mask(case["includedRows"])

    modelled = None
    if margin:
        # rasterio has no margin parameter. The margin is a Euclidean distance in native
        # pixels from the cell rectangle, so its closest discrete analogue is a one-pixel
        # dilation including diagonals. This is a model of the margin, not an equivalence.
        modelled = "one-pixel binary dilation with a 3x3 square structuring element"
        ref_mask = binary_dilation(ref_mask, structure=np.ones((3, 3), dtype=bool))
        ref_transform = rasterio.Affine(
            ref_transform.a, ref_transform.b, ref_transform.c - abs(grid["resolution"][0]),
            ref_transform.d, ref_transform.e, ref_transform.f + abs(grid["resolution"][1]),
        )

    # Fieldwork and rasterio may crop to different windows, so align both masks onto a
    # common grid before comparing. Reporting "0 differing cells" merely because the
    # windows disagree would hide the thing this check exists to find.
    window = case["window"]
    res_x, res_y = grid["resolution"]
    def place(mask, origin):
        col = round((origin[0] - grid["origin"][0]) / res_x)
        row = round((origin[1] - grid["origin"][1]) / res_y)
        full = np.zeros((grid["height"], grid["width"]), dtype=bool)
        full[row:row + mask.shape[0], col:col + mask.shape[1]] = mask
        return full

    ref_full = place(ref_mask, [ref_transform.c, ref_transform.f])
    fw_full = place(fw_mask, window["origin"])
    window_agrees = (
        ref_mask.shape == (window["height"], window["width"])
        and abs(ref_transform.c - window["origin"][0]) < 1e-9
        and abs(ref_transform.f - window["origin"][1]) < 1e-9
    )
    mask_agrees = bool(np.array_equal(ref_full, fw_full))
    # A window can differ only by rows or columns in which neither side keeps a cell. That is a difference in where
    # the crop stops, not in which cells are kept, and it is reported as such.
    window_rows_and_columns_empty = bool(mask_agrees and not window_agrees)
    boundary = shapely.geometry.shape(cutline).boundary
    differing = []
    for row, column in zip(*np.nonzero(ref_full != fw_full)):
        row, column = int(row), int(column)
        west = grid["origin"][0] + column * res_x
        north = grid["origin"][1] + row * res_y
        # Is this cell's rectangle touching a cutline vertex coordinate exactly? That is
        # where a closed-rectangle touch test and a half-open one must disagree.
        ring = p_cutline["coordinates"][0] if p_cutline["type"] == "Polygon" else p_cutline["coordinates"][0][0]
        on_pixel_edge = any(
            abs((x - grid["origin"][0]) / res_x - round((x - grid["origin"][0]) / res_x)) < 1e-9
            and min(west, west + res_x) - abs(res_x) <= x <= max(west, west + res_x) + abs(res_x)
            or abs((y - grid["origin"][1]) / res_y - round((y - grid["origin"][1]) / res_y)) < 1e-9
            and min(north, north + res_y) - abs(res_y) <= y <= max(north, north + res_y) + abs(res_y)
            for x, y in ring
        )
        differing.append({
            "row": row, "column": column,
            "reference": bool(ref_full[row, column]), "fieldwork": bool(fw_full[row, column]),
            "longitude": west + 0.5 * res_x, "latitude": north + 0.5 * res_y,
            "besidePixelAlignedCutline": on_pixel_edge,
            "centreOnCutline": centre_on_cutline(boundary, west + 0.5 * res_x, north + 0.5 * res_y, grid["resolution"]),
        })

    # The values are compared on the common grid, cell by cell, over every cell both sides keep: so neither a window
    # that differs nor a cell kept by one side only (an on-cutline centre decided by rounding) stops the comparison.
    # The margin case is left out: its reference is a model of the margin, not a clip.
    values_agree = None
    values_compared = 0
    if margin == 0:
        def place_values(values, mask, origin):
            col = round((origin[0] - grid["origin"][0]) / res_x)
            row = round((origin[1] - grid["origin"][1]) / res_y)
            full = np.full((grid["height"], grid["width"]), np.nan)
            window_values = np.full(mask.shape, np.nan)
            window_values[mask] = values
            full[row:row + mask.shape[0], col:col + mask.shape[1]] = window_values
            return full
        ref_values = place_values(ref_band[ref_mask], ref_mask, [ref_transform.c, ref_transform.f])
        fw_values = place_values(np.array(case["includedValues"], dtype=float), fw_mask, window["origin"])
        shared = ref_full & fw_full
        values_compared = int(shared.sum())
        values_agree = bool(values_compared > 0 and np.array_equal(ref_values[shared], fw_values[shared]))

    return {
        "options": options,
        "marginModelledAs": modelled,
        "referenceWindow": {"origin": [ref_transform.c, ref_transform.f],
                            "width": int(ref_mask.shape[1]), "height": int(ref_mask.shape[0])},
        "fieldworkWindow": {"origin": window["origin"], "width": window["width"], "height": window["height"]},
        "windowAgrees": window_agrees,
        "windowDiffersOnlyByEmptyRowsOrColumns": window_rows_and_columns_empty,
        "referenceIncluded": int(ref_mask.sum()),
        "fieldworkIncluded": int(fw_mask.sum()),
        "maskAgrees": mask_agrees,
        "differingCells": differing[:60],
        "differingCellCount": len(differing),
        "differingOnCutline": sum(1 for d in differing if d["centreOnCutline"]),
        "differingOffCutline": sum(1 for d in differing if not d["centreOnCutline"]),
        "retainedValuesAgree": values_agree,
        "valuesComparedOn": values_compared,
        "_full": (ref_full, fw_full),
    }


def check_grid(tif: Path, grid: dict) -> dict:
    """The GeoTIFF is the grid the fixture declares: its size, origin and resolution."""
    with rasterio.open(tif) as dataset:
        opened = {"width": dataset.width, "height": dataset.height,
                  "origin": [dataset.transform.c, dataset.transform.f],
                  "resolution": [dataset.transform.a, dataset.transform.e],
                  "crs": str(dataset.crs), "dtype": dataset.dtypes[0]}
    if (opened["width"], opened["height"]) != (grid["width"], grid["height"]):
        raise SystemExit(f"{tif.name}: GeoTIFF dimensions disagree with declaredParameters.sourceGrid")
    for got, want in zip(opened["origin"] + opened["resolution"], grid["origin"] + grid["resolution"]):
        if abs(got - want) > 1e-12:
            raise SystemExit(f"{tif.name}: GeoTIFF transform disagrees with declaredParameters.sourceGrid")
    return opened


def run(fixture_path: Path) -> dict:
    fixture, digest = load_fixture(fixture_path)
    p = fixture["declaredParameters"]
    tif = fixture_path.parent / p["sourceRaster"]
    # The raster is checked by its bytes, which survive the transport; only JSON is
    # re-serialised. Its digest is declared in the fixture rather than in a sidecar.
    verified_asset(fixture, tif)

    grid = p["sourceGrid"]
    opened = check_grid(tif, grid)

    cutline = shapely.geometry.mapping(shapely.geometry.shape(p["cutline"]))
    cases = [compare_case(case, tif, cutline, grid, p["cutline"]) for case in fixture["output"]]
    for case in cases:
        case.pop("_full")

    return {
        "check": "02-clip",
        "ranAt": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "runtime": f"CPython {platform.python_version()} on {platform.system()} {platform.machine()}",
            "isPyodide": "pyodide" in sys.modules or platform.system() == "Emscripten",
            "rasterio": rasterio.__version__, "gdal": rasterio.__gdal_version__,
            "shapely": shapely.__version__, "geos": shapely.geos_version_string,
            "scipy": scipy.__version__, "numpy": np.__version__,
        },
        "fixture": {"id": fixture["fixtureId"], "sha256": digest,
                    "rasterSHA256": fixture["input"]["rasterSHA256"],
                    "application": fixture["application"], "operation": fixture["operation"]},
        "openedGrid": opened,
        "cases": cases,
        "agrees": all(c["maskAgrees"] and c["retainedValuesAgree"] is not False for c in cases),
    }


def agrees_off_cutline(result: dict) -> bool:
    """The on-edge verdict: no cell differs off the cutline, and the retained values were compared and agree."""
    return result["differingOffCutline"] == 0 and result["retainedValuesAgree"] is True


def run_on_edge(fixture_path: Path) -> dict:
    """Cutlines through cell centres. A cell whose centre is on the cutline is reported apart: both sides decide it by
    rounding. `agreesOffCutline` covers every other cell, and only it is a verdict."""
    fixture, digest = load_fixture(fixture_path)
    p = fixture["declaredParameters"]
    tif = fixture_path.parent / p["sourceRaster"]
    verified_asset(fixture, tif)
    grid = p["sourceGrid"]
    check_grid(tif, grid)
    if p["shapes"] != [case["shape"] for case in fixture["output"]]:
        raise SystemExit("clip-on-edge-001: declaredParameters.shapes does not name the output's cases in order")
    shapes = []
    for case, source_cutline in zip(fixture["output"], fixture["input"]["cutlines"], strict=True):
        if case["cutline"] != source_cutline:
            raise SystemExit(f"clip-on-edge-001: the case {case['shape']!r} carries a cutline other than its input's")
        cutline = shapely.geometry.mapping(shapely.geometry.shape(source_cutline))
        result = compare_case(case, tif, cutline, grid, source_cutline)
        ref_full, fw_full = result.pop("_full")
        tally = centres_on_cutline(grid, cutline, ref_full, fw_full)
        shapes.append({"shape": case["shape"], **result, "onCutline": tally,
                       "agreesOffCutline": agrees_off_cutline(result)})
    return {
        "fixture": {"id": fixture["fixtureId"], "sha256": digest, "rasterSHA256": fixture["input"]["rasterSHA256"],
                    "application": fixture["application"], "operation": fixture["operation"]},
        "shapes": shapes,
        "agreesOffCutline": all(s["agreesOffCutline"] for s in shapes),
        "probes": on_edge_probes(fixture, tif, grid),
    }


def _window_arrays(case: dict):
    """A case's kept cells and their values as arrays over its own window, values NaN where not kept."""
    mask = rows_to_mask(case["includedRows"])
    values = np.full(mask.shape, np.nan)
    values[mask] = case["includedValues"]
    return mask, values


def _with(case: dict, mask, values) -> dict:
    return {**case, "includedRows": ["".join("1" if c else "0" for c in row) for row in mask],
            "includedValues": [float(v) for v in values[mask]]}


def _judge(case: dict, tif: Path, grid: dict, source_cutline: dict) -> dict:
    cutline = shapely.geometry.mapping(shapely.geometry.shape(source_cutline))
    result = compare_case(case, tif, cutline, grid, source_cutline)
    result.pop("_full")
    return {"agreesOffCutline": agrees_off_cutline(result), "retainedValuesAgree": result["retainedValuesAgree"]}


def on_edge_probes(fixture: dict, tif: Path, grid: dict) -> dict:
    """Planted changes to Fieldwork's answer for the first cutline. Rounding may move a centre on the cutline, and only
    that: a cell off it, or a value anywhere, must still be caught, including when an on-cutline cell also moved.
    True means the check judged the planted case as it should."""
    case, source_cutline = fixture["output"][0], fixture["input"]["cutlines"][0]
    boundary = shapely.geometry.shape(source_cutline).boundary
    res_x, res_y = grid["resolution"]
    ox = round((case["window"]["origin"][0] - grid["origin"][0]) / res_x)
    oy = round((case["window"]["origin"][1] - grid["origin"][1]) / res_y)
    mask, values = _window_arrays(case)
    on, off = [], []
    for r, c in zip(*np.nonzero(mask)):
        x = grid["origin"][0] + (ox + c + 0.5) * res_x
        y = grid["origin"][1] + (oy + r + 0.5) * res_y
        (on if centre_on_cutline(boundary, x, y, grid["resolution"]) else off).append((int(r), int(c)))
    if not on or not off:
        raise SystemExit("clip-on-edge-001: the first cutline keeps no cell on it, or none off it, to plant a change in")
    def planted(flip=None, nudge=None):
        m, v = mask.copy(), values.copy()
        if flip:
            m[flip] = False
            v[flip] = np.nan
        if nudge:
            v[nudge] = v[nudge] + 1
        return _with(case, m, v)
    judged = {
        "an on-cutline cell dropped, values still compared": (lambda j: j["agreesOffCutline"] and j["retainedValuesAgree"] is True),
        "an on-cutline cell dropped and an off-cutline value changed": (lambda j: not j["agreesOffCutline"]),
        "an off-cutline cell dropped": (lambda j: not j["agreesOffCutline"]),
        "an off-cutline value changed": (lambda j: not j["agreesOffCutline"]),
    }
    cases = {
        "an on-cutline cell dropped, values still compared": planted(flip=on[0]),
        "an on-cutline cell dropped and an off-cutline value changed": planted(flip=on[0], nudge=off[0]),
        "an off-cutline cell dropped": planted(flip=off[0]),
        "an off-cutline value changed": planted(nudge=off[0]),
    }
    return {name: bool(judged[name](_judge(c, tif, grid, source_cutline))) for name, c in cases.items()}


if __name__ == "__main__":
    report = run(ROOT / "fixtures" / "clip-all-touched-001.json")
    report["onEdge"] = run_on_edge(ROOT / "fixtures" / "clip-on-edge-001.json")
    out = ROOT / "results" / "check-02-clip.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    for case in report["cases"]:
        o = case["options"]
        label = f"{o['method']} margin {o.get('marginPixels', 0)}"
        verdict = "included sets agree" if case["maskAgrees"] else f"included sets DIFFER in {case['differingCellCount']} cells"
        window = "window agrees" if case["windowAgrees"] else (
            f"window differs: reference {case['referenceWindow']['width']}x{case['referenceWindow']['height']}"
            f" at {case['referenceWindow']['origin']}, Fieldwork {case['fieldworkWindow']['width']}"
            f"x{case['fieldworkWindow']['height']} at {case['fieldworkWindow']['origin']}")
        values = "" if case["retainedValuesAgree"] is None else (
            ", values agree" if case["retainedValuesAgree"] else ", VALUES DIFFER")
        print(f"{label:28s} {verdict}; {window}"
              f" (reference {case['referenceIncluded']} cells, Fieldwork {case['fieldworkIncluded']}){values}")
    print("\nCutlines through cell centres (clip-on-edge-001), cell centre inside:")
    for shape in report["onEdge"]["shapes"]:
        tally = shape["onCutline"]
        k = tally["kept"]
        print(f"  {shape['shape']}: {shape['differingOffCutline']} cells differ off the cutline; "
              f"{tally['centresOnCutline']} centres on it, decided by rounding "
              f"(both kept {k['both']}, rasterio only {k['rasterioOnly']}, Fieldwork only {k['fieldworkOnly']}, neither {k['neither']})")
    print(f"  off the cutline: {'agrees' if report['onEdge']['agreesOffCutline'] else 'DIFFERS'}")
    for name, caught in report["onEdge"]["probes"].items():
        print(f"  planted, {name}: {'judged right' if caught else 'MISSED'}")
    print(f"\nrasterio {report['environment']['rasterio']} / GDAL {report['environment']['gdal']}"
          f" · {report['environment']['runtime']}")
    print(f"Wrote {out.relative_to(ROOT)}")
