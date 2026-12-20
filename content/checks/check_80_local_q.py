"""Check 80: Spatial autocorrelation's adjusted local p (q) and the label read from it, against statsmodels and esda.

Spatial autocorrelation 0.6.0 can adjust each area's local Moran p over the areas tested, by Holm's step-down or by
Benjamini and Hochberg's false discovery rate, give the adjusted value as q (`local_q`), and label an area by its
quadrant only where q is below 0.05. Check 63 holds the local p themselves against an exact count; this check holds
what is done with them.

The rules Fieldwork states, read here as the specification (the fixture's declaredParameters):

- q is Holm's or Benjamini and Hochberg's adjustment of the areas' local p, never above 1; with none, q is p.
- An area is labelled by its quadrant -- 1 High among high, 2 Low among high, 3 Low among low, 4 High among low --
  where q < 0.05, and Not distinguishable from chance otherwise.
- A permutation p is never below 1 / (shuffles + 1).

How each figure is recomputed, by other authors:

- q: statsmodels `multipletests` on Fieldwork's own local p, so the adjustment is checked apart from the shuffles.
- Which areas Benjamini and Hochberg label: esda's `fdr(p, 0.05)`, the cutoff below which they reject, used as esda's
  users use it -- an area at p below it is labelled. esda and Fieldwork both test strictly, so the areas below the
  cutoff are exactly the areas with q < 0.05.
- Each quadrant: esda `Moran_Local` on libpysal's queen weights for the 8 by 8 lattice, row-standardised.

Criteria, fixed before running: each q within 1e-12 of multipletests; with none, q equal to p; the areas labelled
under Benjamini and Hochberg the same set as those below esda's cutoff; each quadrant equal to esda's and each label the
quadrant's word exactly where q < 0.05; and no p below 1 / (shuffles + 1).

What this cannot establish: that the local p are right, which is check 63's; that adjusting over these areas is the
right family; or anything about a real map, since this layer is made up.

Design record: fieldwork/TODO.md item 5 (stat-3) and the Spatial autocorrelation release record 0.6.0.
"""
import pathlib
import platform
import sys
from datetime import datetime, timezone

import esda
import libpysal
import numpy as np
import statsmodels
from statsmodels.stats.multitest import multipletests

from .fixtures import load_fixture

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "spatial-autocorrelation-q-001.json"
RESULT = HERE.parent / "results" / "check-80-local-q.json"
Q_TOL = 1e-12


def run(fixture_path: pathlib.Path = FIXTURE) -> dict:
    fixture, digest = load_fixture(fixture_path)
    declared = fixture["declaredParameters"]
    significance = declared["significance"]
    words = {d["quadrant"]: d["label"] for d in declared["labels"]}
    unlabelled = declared["unlabelled"]
    features = fixture["input"]["features"]
    # THE LATTICE, as libpysal builds it: s0 to s63 in rows from (0, 0), the order the layer is written in.
    side = int(round(len(features) ** 0.5))
    order = [f"s{i}" for i in range(side * side)]
    lattice_ok = [f["id"] for f in features] == order and all(
        f["geometry"]["coordinates"][0][0] == [i % side, i // side] for i, f in enumerate(features))
    y = np.array([f["properties"]["y"] for f in features], dtype=float)
    w = libpysal.weights.lat2W(side, side, rook=False)
    w.transform = "r"
    local = esda.Moran_Local(y, w, transformation="r", permutations=0)
    quadrant = {order[i]: int(local.q[i]) for i in range(len(order))}
    cases = []
    if not fixture["output"]["cases"]:
        cases.append({"name": "the cases", "figures": [{"what": "cases in the fixture", "fieldwork": 0,
                      "reference": "at least 1", "agrees": False}], "agrees": False})
    for c in fixture["output"]["cases"]:
        figures = []

        def add(what, a, b, agrees):
            figures.append({"what": what, "fieldwork": a, "reference": b, "agrees": bool(agrees)})

        add("the layer is the 8 by 8 lattice libpysal builds", lattice_ok, True, lattice_ok)
        method, shuffles = c["options"]["multiplicity"], c["options"]["shuffles"]
        areas = c["local"]
        # EVERY AREA ONCE, IN THE LAYER'S ORDER, and the case's own count (Gemini's review of PR #22).
        ids = [a["id"] for a in areas]
        add("each area once, in the layer's order", ids == order, True, ids == order)
        add("areas tested, as the case counts them", c["areas"], len(features), c["areas"] == len(features))
        p = np.array([a["p"] for a in areas])
        q = np.array([a["q"] for a in areas])
        floor = 1 / (shuffles + 1)
        add("no p below 1 / (shuffles + 1)", float(p.min()), floor, bool(p.min() >= floor - 1e-15))
        if method == "none":
            reference = p
            add("with none, q is p", "q", "p", bool(np.array_equal(p, q)))
        else:
            reference = multipletests(p, method={"holm": "holm", "fdr": "fdr_bh"}[method])[1]
            worst = float(np.max(np.abs(q - reference)))
            add("each q against multipletests on the same p", f"worst {worst:.1e}", f"within {Q_TOL}", worst <= Q_TOL)
        # THE LABELS FIELDWORK GAVE, read from its labels, not from its q (Gemini's review of PR #22).
        labelled = sorted(a["id"] for a in areas if a["cluster"] != unlabelled)
        if method == "fdr":
            cutoff = float(esda.fdr(p, significance))
            below = sorted(a["id"] for a in areas if a["p"] < cutoff)
            add(f"areas labelled, against those below esda's fdr cutoff ({cutoff:.6f})", labelled, below, labelled == below)
        wrong_quadrant = [a["id"] for a in areas if a["quadrant"] != quadrant[a["id"]]]
        add("each quadrant, against esda's Moran_Local", wrong_quadrant, [], wrong_quadrant == [])
        # EACH LABEL FROM THE REFERENCE: esda's quadrant, where statsmodels' q (or p, unadjusted) is below 0.05.
        wrong_label = [a["id"] for a, r in zip(areas, reference)
                       if a["cluster"] != (words[quadrant[a["id"]]] if r < significance else unlabelled)]
        add("each label: esda's quadrant where the reference q < 0.05, otherwise none", wrong_label, [], wrong_label == [])
        cases.append({"name": c["name"], "method": method, "shuffles": shuffles, "labelled": len(labelled),
                      "figures": figures, "agrees": all(f["agrees"] for f in figures)})
    return {
        "check": "80-local-q",
        "ranAt": datetime.now(timezone.utc).isoformat(),
        "environment": {"runtime": f"{platform.python_implementation()} {platform.python_version()} on {platform.system()} {platform.machine()}",
                        "isPyodide": sys.platform == "emscripten", "statsmodels": statsmodels.__version__,
                        "esda": esda.__version__, "libpysal": libpysal.__version__, "numpy": np.__version__},
        "fixture": {"id": fixture["fixtureId"], "sha256": digest, "application": fixture["application"],
                    "operation": fixture["operation"]},
        "criterion": {"q": f"within {Q_TOL} of multipletests on Fieldwork's p; with none, q is p",
                      "labelled": "under Benjamini and Hochberg, the areas below esda's fdr cutoff exactly",
                      "labels": "each quadrant as esda's Moran_Local; each label the quadrant's word exactly where q < 0.05",
                      "floor": "no p below 1 / (shuffles + 1)"},
        "cases": cases,
        "agrees": bool(cases) and all(c["agrees"] for c in cases),
        "notEstablished": [
            "That the local p are right: check 63 holds them against an exact count. Here they are taken as given.",
            "That the areas of a layer are the right family to adjust over, which is the analyst's to judge.",
            "Anything about a real map: the layer is made up.",
            "Pyodide: this run is CPython unless the result says otherwise.",
        ],
    }


if __name__ == "__main__":
    import json
    report = run()
    RESULT.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("AGREES" if report["agrees"] else "DIVERGES")
    for c in report["cases"]:
        bad = [f for f in c["figures"] if not f["agrees"]]
        print(f"  {c['name']:40} {len(c['figures']) - len(bad)}/{len(c['figures'])}  labelled {c['labelled']}")
        for f in bad[:10]:
            print("    DIVERGES", f)
    print(f"Wrote {RESULT.relative_to(HERE.parent.parent)}")
