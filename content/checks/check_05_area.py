"""Check 05: Fieldwork Calculate area against pyproj on the WGS84 ellipsoid, edges straight in longitude and latitude.

**Moved to straight edges, 2026-12-25 (Fieldwork gis-3).** Fieldwork's outlines are GeoJSON, whose edges are straight
lines in longitude and latitude (RFC 7946 section 3.1.1), and since release 0.5.0 Calculate area measures the polygon
those edges draw, on the WGS84 ellipsoid (kernel/src/earth.rs `straight_ring_area`). From 2026-12-02 to 2026-12-25 it
took each edge as a geodesic instead, and before that it measured on a sphere of 6,371,008.8 m.

Reference: each ring's edges cut into straight pieces at most 1e-4 degrees long, then pyproj's Geod (GeographicLib)
area of that ring. A geodesic and a straight piece that short part by far less than a millimetre, so the cut ring's
geodesic area is the straight-edged area to well inside the criterion. Fieldwork integrates the straight edges
directly (Gauss-Legendre over latitude); nothing is shared between the two.

Criterion, stated before running: each case within 1e-9 relative, holes subtracted.

Reported, never failed: the area with geodesic edges, as the widget gave it from 2026-12-02 to 2026-12-25, and the old
spherical area. What this cannot establish: that a boundary's edges are straight on the ground in longitude and
latitude; a surveyed boundary's corners are joined however its surveyor joined them.

Independent by construction: nothing here imports Fieldwork code.
Design record: fieldwork/docs/experiments/57-parity-evidence.md
"""
import hashlib
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

from .fixtures import load_fixture, verified_asset

import pyproj

RELATIVE_TOLERANCE = 1e-9  # Stated before running.
SEGMENT_DEGREES = 1e-4    # The longest straight piece an edge is cut into for the reference.
ROOT = Path(__file__).resolve().parent.parent
OLD_SPHERE_M = 6371008.8  # the sphere the widget measured on until 2026-12-02, reported for comparison




def ring_area_parallels(ring, radius):
    """Area of a ring whose boundary follows parallels and meridians, on a sphere.

    Written as the sum (lon2 - lon1) * (2 + sin lat1 + sin lat2), which is a different
    expression from the running-triple form the widget's library uses, so agreement is
    evidence about the implementation rather than a transliteration of it.
    """
    total = 0.0
    for (lon1, lat1), (lon2, lat2) in zip(ring, ring[1:]):
        total += math.radians(lon2 - lon1) * (
            2 + math.sin(math.radians(lat1)) + math.sin(math.radians(lat2))
        )
    return abs(total) * radius * radius / 2.0


def polygon_area_parallels(geometry, radius):
    rings = geometry["coordinates"]
    outer = ring_area_parallels(rings[0], radius)
    holes = sum(ring_area_parallels(r, radius) for r in rings[1:])
    return outer - holes


def geodesic_area(geometry, geod):
    """Geodesic-edged polygon area on the WGS84 ellipsoid, holes subtracted, using GeographicLib via pyproj."""
    rings = geometry["coordinates"]
    def one(ring):
        lons = [p[0] for p in ring]
        lats = [p[1] for p in ring]
        area, _perimeter = geod.polygon_area_perimeter(lons, lats)
        return abs(area)
    return one(rings[0]) - sum(one(r) for r in rings[1:])


def cut(ring, step=SEGMENT_DEGREES):
    """The ring with each edge cut into straight pieces in longitude and latitude, none longer than `step` degrees."""
    out = []
    for (x0, y0), (x1, y1) in zip(ring, ring[1:]):
        dx = x1 - x0
        if dx > 180: dx -= 360
        if dx < -180: dx += 360
        n = max(1, math.ceil(max(abs(dx), abs(y1 - y0)) / step))
        out.extend((x0 + dx * k / n, y0 + (y1 - y0) * k / n) for k in range(n))
    out.append(tuple(ring[-1]))
    return out


def straight_area(geometry, geod):
    """The area of the polygon whose edges are straight in longitude and latitude, holes subtracted."""
    rings = geometry["coordinates"]
    def one(ring):
        pieces = cut(ring)
        area, _perimeter = geod.polygon_area_perimeter([p[0] for p in pieces], [p[1] for p in pieces])
        return abs(area)
    return one(rings[0]) - sum(one(r) for r in rings[1:])


def run(fixture_path: Path) -> dict:
    fixture, digest = load_fixture(fixture_path)
    declared = fixture["declaredParameters"]
    if declared["model"] != "wgs84-ellipsoid":
        raise SystemExit(f"This check covers the WGS84 ellipsoid, not {declared['model']}.")
    radius = OLD_SPHERE_M
    wgs84 = pyproj.Geod(ellps="WGS84")

    geometries = {case["id"]: case["geometry"] for case in fixture["input"]["cases"]}
    cases, agrees = [], True
    for reported in fixture["output"]:
        geometry = geometries[reported["id"]]
        reference = straight_area(geometry, wgs84)
        geodesic = geodesic_area(geometry, wgs84)
        fieldwork = reported["squareMetres"]
        relative = abs(fieldwork - reference) / reference
        case_agrees = relative <= RELATIVE_TOLERANCE
        agrees &= case_agrees
        old_sphere = polygon_area_parallels(geometry, radius)
        cases.append({
            "id": reported["id"],
            "fieldworkSquareMetres": fieldwork,
            "referenceSquareMetres": reference,
            "relativeDifference": relative,
            "agrees": case_agrees,
            "context": {
                "geodesicEdgesSquareMetres": geodesic,
                "geodesicEdgesRelativeToFieldwork": (geodesic - fieldwork) / fieldwork,
                "oldSphereParallelEdgesSquareMetres": old_sphere,
                "oldSphereRelativeToFieldwork": (old_sphere - fieldwork) / fieldwork,
            },
        })

    return {
        "check": "05-area",
        "ranAt": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "runtime": f"{platform.python_implementation()} {platform.python_version()} on {platform.system()} {platform.machine()}",
            "isPyodide": sys.platform == "emscripten",
            "pyproj": pyproj.__version__,
            "proj": pyproj.proj_version_str,
        },
        "fixture": {
            "id": fixture["fixtureId"],
            "sha256": digest,
            "application": fixture["application"],
            "operation": fixture["operation"],
            "declaredMethod": declared["method"],
        },
        "criterion": f"relative difference at most {RELATIVE_TOLERANCE:g} against the area on the WGS84 ellipsoid of the polygon with edges straight in longitude and latitude (pyproj Geod on edges cut at {SEGMENT_DEGREES:g} degrees)",
        "reported": {
            "geodesicEdges": "The area the widget gave from 2026-12-02 to 2026-12-25: each edge a geodesic on the WGS84 ellipsoid.",
            "oldSphere": f"The area the widget gave until 2026-12-02: a sphere of {OLD_SPHERE_M:,.1f} m, edges along parallels and meridians.",
        },
        "cases": cases,
        "agrees": bool(agrees),
    }


if __name__ == "__main__":
    result = run(ROOT / "fixtures" / "measure-area-001.json")
    out = ROOT / "results" / "check-05-area.json"
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"check 05: agrees={result['agrees']} over {len(result['cases'])} cases -> {out.relative_to(ROOT.parent)}")
    for case in result["cases"]:
        c = case["context"]
        print(f"  {case['id']:<24} rel {case['relativeDifference']:.3e}"
              f"  geodesic edges {c['geodesicEdgesRelativeToFieldwork']*100:+.5f}%"
              f"  the old sphere {c['oldSphereRelativeToFieldwork']*100:+.4f}%")
