"""Check 63: Spatial autocorrelation against PySAL (libpysal for the neighbours, esda for Moran's I).

Spatial autocorrelation asks whether neighbouring areas are more alike than chance would make them: Moran's I over the
layer, and each area's local Moran with a label for the areas that sit among neighbours like themselves.

The rules Fieldwork states, read here as the specification:

- Parts with one id are one area; an area with no value is left out.
- Neighbours share a vertex, coordinates compared exactly (queen contiguity). An area that shares none is joined to its
  nearest by centroid, both ways, or, where the case asks (since 0.5.0), left out before the neighbours are built.
  Weights are row standardised.
- Global I = n/S0 * sum(z * Wz) / sum(z^2), with E[I] = -1/(n-1). Local I_i = (n-1) z_i lag_i / sum(z^2), z standardised
  by the population standard deviation; quadrant 1 HH, 2 LH, 3 LL, 4 HL.
- By rate, each area's rate standardised first as Assuncao and Reis (1999).
- The layer's z and p by formula, as ArcGIS states them (since release 0.4.0): z = (I - E[I]) / sqrt(V[I]), V[I] under
  randomization (Cliff and Ord), and p from both tails of the standard normal.
- p-values from 999 shuffles (the layer's as pShuffled since 0.4.0): the smaller tail count plus 1, over the shuffles plus 1, a shuffle tied with the observed
  value counted in either tail. Global by permuting all values, local by conditional randomisation.

How each figure is recomputed, by other authors:

- **Neighbours**: libpysal `Queen.from_dataframe` on the layer dissolved by id; each island joined to its
  `KNN.from_dataframe(k=1)` nearest both ways, here. libpysal's `attach_islands` is run beside it, and where it joins
  an island one way only, that is listed as a finding about libpysal. Where a case leaves islands out, libpysal's own
  islands are taken out of the layer and Queen is built again on the rest.
- **I, E[I], each local I and quadrant**: esda `Moran`, `Moran_Local`, `Moran_Rate` and `Moran_Local_Rate`
  (`adjusted=True`, esda's `assuncao_rate`).
- **V[I], z and p by formula**: esda's `VI_rand`, `z_rand` and `p_rand` (two-tailed, esda's default), on the same
  weights and the same values, rates standardised where by rate.
- **Global p from the shuffles**: exact where every ordering of the values can be listed (n! up to 200,000), a tie counted in either
  tail; otherwise esda's own, from 99,999 permutations. Fieldwork's shuffles are a different random stream (mulberry32
  with the declared seed), so its p is a 999-draw estimate of the same quantity.
- **Local p**: exact, wherever the draws can be listed (C(n-1, k) up to 200,000): every set of k values from the other
  n-1 areas, counted here, a draw within 1e-9 of the observed counted as at least as extreme in either tail. Where
  they cannot be listed, esda's own p from 99,999 permutations.

**Amended after the first run, 2026-12-08, and recorded as such.** The first run took esda's local p as the reference
throughout; six of 83 fell outside the criterion, all on whole-number values. Counted by hand, area a0 of the grid has
22 of 560 draws at or above its observed lag, 18 of them exact ties; Fieldwork gave 0.008 (ties lost below by rounding)
and esda 0.039. Rounding split ties in both implementations, in different directions. Fieldwork was repaired (Spatial
autocorrelation 0.1.1: a tie within 1e-9 counts at or above) and the reference made exact. esda's p is still recorded
beside each, and where it differs from the exact p beyond the criterion that is listed as a finding about esda, not a
failure of this check.

**Amended again, 2026-12-09, after the review of Fieldwork PR #10 and #39.** The exact local p counts a tie in either
tail (esda's folding counts it on the upper tail only, and Fieldwork had followed it). A fifth layer, two islands with
the first nearest the second, found Fieldwork cutting both islands off from the mainland (repaired), and found
libpysal's `attach_islands` joining the second island one way only: it sets an island's list to its nearest alone,
losing the first island's link. The reference now joins islands both ways from libpysal's KNN, and the global p is
exact where the orderings can be listed.

**Amended 2026-12-11, for release 0.4.0** (Fieldwork 0.226): the layer's z and p by formula are compared with esda's,
and the shuffles' p is read from `pShuffled`. Criteria 4 to 6 added before the run.

**Amended 2026-12-19, for release 0.5.0** (Fieldwork 0.235): an island can be left out instead of joined to its
nearest. Two cases added, the grid with its island left out and the layer with a gap and a far square left out, under
the same six criteria, unchanged. Before the reference knew the rule, both disagreed: it had joined the islands. After
Gemini's review of PR #20, the same day: an eighth case, the 6 by 6 grid with islands left out where it has none, which
the reference had refused as a rule it did not know; and criterion 1 now also compares why each area was left out,
stated here before the run.

Criteria, fixed before running:

1. The same areas left out, each for the same reason (no usable value, or an island left out; since 2026-12-19), the
   same islands, and the same neighbours area by area, exactly.
2. I, E[I], each local I: within 1e-12 relative (1e-12 absolute near 0). Each quadrant exactly.
3. Each p within 4 standard errors of a 999-draw estimate of the reference p, plus 2/1000 for the discreteness of p:
   |p_fw - p_ref| <= 4 * sqrt(p_ref (1 - p_ref) / 999) + 0.002.
4. V[I] under randomization within 1e-12 relative of esda's VI_rand; not a number in both where there are fewer than
   four areas.
5. z by formula within 1e-11 relative of esda's z_rand.
6. p by formula within 2e-7 relative of esda's p_rand: Fieldwork's normal tail is Numerical Recipes' erfc fit, relative
   error below 1.2e-7.

What this cannot establish: that queen contiguity is the right notion of neighbour for a layer, that rate adjustment
suits its populations, or that a labelled cluster means anything. Agreement means two implementations give the same
figures on these made-up layers; where both share a definition's weakness, they agree on it.

Design record: fieldwork/docs/experiments/247 (clustered beyond chance over areas).
"""
import json
import math
import pathlib
import platform
import sys
from datetime import datetime, timezone

import itertools

import numpy as np
import geopandas as gpd
import esda
import libpysal
from esda.smoothing import assuncao_rate
from libpysal.weights import KNN, W, Queen, attach_islands
from shapely.geometry import shape
from shapely.ops import unary_union

from .fixtures import load_fixture

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "spatial-autocorrelation-001.json"
RESULT = HERE.parent / "results" / "check-63-spatial-autocorrelation.json"
REL, ABS = 1e-12, 1e-12
# THE LAYER'S z AND p BY FORMULA (Fieldwork 0.226, Spatial autocorrelation 0.4.0: as ArcGIS states them). Fieldwork's
# normal tail is Numerical Recipes' erfc fit, relative error below 1.2e-7, so p is held to that, not to REL.
P_NORMAL_REL = 2e-7
PERMUTATIONS = 99_999
SEED = 63
EXACT_LIMIT = 200_000
TIE = 1e-9


def reaches(s, observed):
    return s >= observed - TIE * max(abs(observed), abs(s))


def exact_local_p(z, i, k, observed_sum):
    """The share of all k-subsets of the other areas whose local statistic is at least as extreme as the observed one,
    on the smaller tail: those at or above it, or those at or below it, A TIE COUNTED IN EITHER TAIL. Fieldwork's rule
    (CHANGELOG 0.222.0) is that a draw matching the observed value counts as at least as extreme. esda folds instead to
    min(at or above, all less at or above), which counts a tie only on the upper tail; and where an area's value is
    the layer's mean every draw ties, so that folding gives the smallest p there is to an area that is evidence of
    nothing (the review of PR #10, 2026-12-09). Here that area's p is 1. None where there are too many subsets to list."""
    others = [z[j] for j in range(len(z)) if j != i]
    if math.comb(len(others), k) > EXACT_LIMIT:
        return None
    total = up = down = 0
    target = z[i] * observed_sum
    for c in itertools.combinations(others, k):
        total += 1
        s = z[i] * sum(c)
        if reaches(s, target):
            up += 1
        if reaches(target, s):
            down += 1
    return min(up, down) / total


def exact_global_p(z, neighbours, ids):
    """The share of every ordering of the values over the areas whose Moran's I is at least as extreme as the observed,
    on the smaller tail, a tie counted in either; None where there are more orderings than EXACT_LIMIT. Rows
    standardised, so I is z'Wz / z'z."""
    n = len(z)
    if math.factorial(n) > EXACT_LIMIT:
        return None
    index = {fid: k for k, fid in enumerate(ids)}
    rows = [[index[j] for j in neighbours[fid]] for fid in ids]
    ss = sum(v * v for v in z)

    def moran(values):
        return sum(values[i] * sum(values[j] for j in rows[i]) / len(rows[i]) for i in range(n)) / ss

    observed = moran(z)
    total = up = down = 0
    for order in itertools.permutations(z):
        s = moran(order)
        total += 1
        up += reaches(s, observed)
        down += reaches(observed, s)
    return min(up, down) / total


def close(a, b) -> bool:
    return abs(a - b) <= max(ABS, REL * abs(b))


def close_or_both_nan(a, b, rel=REL) -> bool:
    a = float("nan") if a is None else a
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= max(ABS, rel * abs(b))


def p_close(p_fw: float, p_ref: float, shuffles: int) -> bool:
    return abs(p_fw - p_ref) <= 4 * math.sqrt(p_ref * (1 - p_ref) / shuffles) + 0.002


def number(x):
    if isinstance(x, bool) or x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x) if math.isfinite(x) else None
    try:
        return float(str(x).replace(",", "").strip())
    except ValueError:
        return None


# Fieldwork's reason for an island left out, as Spatial autocorrelation 0.5.0 words it. The other reasons these layers
# meet ("no y", and by rate a population of 0 or negative events) are an area without a usable value. An area with no
# outline is left out too, and no layer here has one, so this check does not read that reason.
ISLAND_LEFT_OUT = "no shared border, and islands are left out"


def reference_case(case):
    o = case["options"]
    by_id = {}
    for f in case["features"]:
        by_id.setdefault(f["id"], []).append(f)
    kept, excluded = [], []
    for fid, parts in by_id.items():
        props = parts[0]["properties"]
        if o["measure"] == "rate":
            e, b = number(props.get(o["eventsField"])), number(props.get(o["populationField"]))
            if e is None or b is None or not b > 0 or e < 0:
                excluded.append((fid, "no value"))
                continue
            kept.append((fid, unary_union([shape(p["geometry"]) for p in parts]), e, b))
        elif o["measure"] == "value":
            y = number(props.get(o["valueField"]))
            if y is None:
                excluded.append((fid, "no value"))
                continue
            kept.append((fid, unary_union([shape(p["geometry"]) for p in parts]), y, None))
        else:
            raise ValueError(f"a measure this check does not know: {o['measure']!r}")
    ids = [k[0] for k in kept]
    gdf = gpd.GeoDataFrame({"id": ids}, geometry=[k[1] for k in kept], index=ids)
    w = Queen.from_dataframe(gdf, use_index=True, silence_warnings=True)
    islands = sorted(w.islands)
    rule = o.get("islands", "nearest")
    if rule not in ("nearest", "leave-out"):
        raise ValueError(f"an island rule this check does not know: {rule!r}")
    if rule == "leave-out" and islands:
        # ISLANDS LEFT OUT (Fieldwork's Spatial autocorrelation 0.5.0): libpysal's own islands taken out of the layer,
        # and Queen built again on what is left, so none is joined to anything. A layer with none is left as it is
        # (Gemini, PR #20: it had been refused as a rule this check did not know).
        excluded += [(i, "island") for i in islands]
        kept = [k for k in kept if k[0] not in set(islands)]
        ids = [k[0] for k in kept]
        gdf = gpd.GeoDataFrame({"id": ids}, geometry=[k[1] for k in kept], index=ids)
        w = Queen.from_dataframe(gdf, use_index=True, silence_warnings=True)
        islands = sorted(w.islands)
    attach_finding = None
    if islands:
        knn = KNN.from_dataframe(gdf, k=1, use_index=True, silence_warnings=True)
        # EACH ISLAND TO ITS NEAREST, BOTH WAYS, joined here from libpysal's own KNN (k = 1). attach_islands means to
        # join them both ways, and sets an island's list to its nearest alone, so a link an earlier island made to it is
        # lost and the weights go one way (found 2026-12-09, the review of Fieldwork PR #39). Where it differs, that is
        # recorded as a finding about libpysal, as esda's p is.
        joined = {i: list(w.neighbors[i]) for i in ids}
        for island in islands:
            nb = knn.neighbors[island][0]
            if nb not in joined[island]:
                joined[island].append(nb)
            if island not in joined[nb]:
                joined[nb].append(island)
        theirs = attach_islands(w, knn)
        if any(sorted(theirs.neighbors[i]) != sorted(joined[i]) for i in ids):
            attach_finding = {i: sorted(theirs.neighbors[i]) for i in ids if sorted(theirs.neighbors[i]) != sorted(joined[i])}
        w = W(joined, id_order=ids, silence_warnings=True)
    neighbours = {i: sorted(w.neighbors[i]) for i in ids}
    w.transform = "r"
    np.random.seed(SEED)
    if o["measure"] == "rate":
        e = np.array([k[2] for k in kept]); b = np.array([k[3] for k in kept])
        g = esda.Moran_Rate(e, b, w, adjusted=True, transformation="r", permutations=PERMUTATIONS)
        loc = esda.Moran_Local_Rate(e, b, w, adjusted=True, transformation="r", permutations=PERMUTATIONS,
                                    seed=SEED, n_jobs=1)
    else:
        y = np.array([k[2] for k in kept])
        g = esda.Moran(y, w, transformation="r", permutations=PERMUTATIONS)
        loc = esda.Moran_Local(y, w, transformation="r", permutations=PERMUTATIONS, seed=SEED, n_jobs=1)
    y_used = (assuncao_rate(np.array([k[2] for k in kept]), np.array([k[3] for k in kept]))
              if o["measure"] == "rate" else np.array([k[2] for k in kept]))
    z = (y_used - y_used.mean()) / y_used.std()
    index = {fid: n for n, fid in enumerate(ids)}
    exact_global = exact_global_p(list(z), neighbours, ids)
    exact = {fid: exact_local_p(list(z), index[fid], len(neighbours[fid]), sum(z[index[j]] for j in neighbours[fid]))
             for fid in ids}
    return {"ids": ids, "excluded": sorted(i for i, _ in excluded), "why": sorted(excluded), "islands": islands, "neighbours": neighbours, "exact": exact,
            "attachIslands": attach_finding,
            "links": int(sum(len(v) for v in neighbours.values())),
            "global": {"i": float(g.I), "expected": float(g.EI), "p": float(g.p_sim), "exact": exact_global,
                       "variance": float(g.VI_rand), "z": float(g.z_rand), "pNormal": float(g.p_rand)},
            "local": {i: {"localI": float(loc.Is[k]), "quadrant": int(loc.q[k]), "p": float(loc.p_sim[k])}
                      for k, i in enumerate(ids)}}


def run(fixture_path: pathlib.Path = FIXTURE) -> dict:
    fixture, digest = load_fixture(fixture_path)
    shuffles = fixture["declaredParameters"]["shuffles"]
    inputs, outputs = fixture["input"]["cases"], fixture["output"]["cases"]
    cases, esda_findings, libpysal_findings = [], [], []
    if [c["name"] for c in inputs] != [c["name"] for c in outputs]:
        cases.append({"name": "the cases", "figures": [{"what": "case names", "fieldwork": [c["name"] for c in outputs],
                      "reference": [c["name"] for c in inputs], "agrees": False}], "agrees": False})
        inputs = outputs = []
    for case, out in zip(inputs, outputs, strict=True):
        ref = reference_case(case)
        figures = []

        def add(what, a, b, agrees):
            figures.append({"what": what, "fieldwork": a, "reference": b, "agrees": bool(agrees)})

        left = sorted(e["name"] for e in out["excluded"])
        add("areas left out", left, ref["excluded"], left == ref["excluded"])
        # WHY EACH WAS LEFT OUT (Gemini, PR #20): an island left out has a value, and is drawn for that reason, so an
        # area left out under the wrong reason would be a wrong label even with the right set of areas.
        why = sorted((e["name"], "island" if e["why"] == ISLAND_LEFT_OUT else "no value") for e in out["excluded"])
        add("why each was left out", why, ref["why"], why == ref["why"])
        add("islands", sorted(out["islands"]), ref["islands"], sorted(out["islands"]) == ref["islands"])
        add("neighbour links", out["links"], ref["links"], out["links"] == ref["links"])
        add("areas with neighbour lists", sorted(out["neighbours"]), sorted(ref["ids"]),
            sorted(out["neighbours"]) == sorted(ref["ids"]))
        for i in ref["ids"]:
            a = out["neighbours"].get(i)
            add(f"{i}: neighbours", a, ref["neighbours"][i], a == ref["neighbours"][i])
        add("global I", out["global"]["i"], ref["global"]["i"], close(out["global"]["i"], ref["global"]["i"]))
        add("E[I]", out["global"]["expected"], ref["global"]["expected"],
            close(out["global"]["expected"], ref["global"]["expected"]))
        # The layer's z and two-tailed p by formula, V[I] under randomization: esda's VI_rand, z_rand, p_rand.
        g_fw = out["global"]
        # Indexed, not .get: a missing figure fails loudly. JSON null is how NaN arrives, and is read as NaN.
        add("V[I] under randomization", g_fw["variance"], ref["global"]["variance"],
            close_or_both_nan(g_fw["variance"], ref["global"]["variance"]))
        add("z by formula", g_fw["z"], ref["global"]["z"], close_or_both_nan(g_fw["z"], ref["global"]["z"], 1e-11))
        add("p by formula, two-tailed", g_fw["p"], ref["global"]["pNormal"],
            close_or_both_nan(g_fw["p"], ref["global"]["pNormal"], P_NORMAL_REL))
        p_shuffled = g_fw["pShuffled"]
        q = ref["global"]["exact"]
        if q is None:
            add(f"global p from shuffles ({shuffles} against esda's {PERMUTATIONS:,})", p_shuffled, ref["global"]["p"],
                p_close(p_shuffled, ref["global"]["p"], shuffles))
        else:
            figures.append({"what": "global p from shuffles (exact, every ordering)", "fieldwork": p_shuffled, "reference": q,
                            "esda": ref["global"]["p"], "agrees": bool(p_close(p_shuffled, q, shuffles))})
            if not p_close(ref["global"]["p"], q, PERMUTATIONS):
                esda_findings.append({"case": case["name"], "area": "(global)", "exact": q, "esda": ref["global"]["p"],
                                      "fieldwork": p_shuffled})
        local = {a["id"]: a for a in out["local"]}
        tested = sorted(a["id"] for a in out["local"])
        add("areas tested", tested, sorted(ref["ids"]), tested == sorted(ref["ids"]))
        for i in ref["ids"]:
            a, r = local.get(i), ref["local"][i]
            if a is None:
                add(f"{i}: tested", None, True, False)
                continue
            add(f"{i}: local I", a["localI"], r["localI"], close(a["localI"], r["localI"]))
            add(f"{i}: quadrant", a["quadrant"], r["quadrant"], a["quadrant"] == r["quadrant"])
            q = ref["exact"][i]
            reference = q if q is not None else r["p"]
            figures.append({"what": f"{i}: local p" + (" (exact)" if q is not None else " (esda, 99,999)"),
                            "fieldwork": a["p"], "reference": reference, "esda": r["p"],
                            "agrees": bool(p_close(a["p"], reference, shuffles))})
            if q is not None and not p_close(r["p"], q, PERMUTATIONS):
                esda_findings.append({"case": case["name"], "area": i, "exact": q, "esda": r["p"], "fieldwork": a["p"]})
        if ref["attachIslands"]:
            libpysal_findings.append({"case": case["name"], "attachIslands": ref["attachIslands"],
                                      "bothWays": {i: ref["neighbours"][i] for i in ref["attachIslands"]}})
        cases.append({"name": case["name"], "figures": figures, "agrees": all(f["agrees"] for f in figures)})
    return {
        "check": "63-spatial-autocorrelation",
        "ranAt": datetime.now(timezone.utc).isoformat(),
        "environment": {"runtime": f"{platform.python_implementation()} {platform.python_version()} on {platform.system()} {platform.machine()}",
                        "isPyodide": sys.platform == "emscripten", "esda": esda.__version__,
                        "libpysal": libpysal.__version__, "geopandas": gpd.__version__, "numpy": np.__version__},
        "fixture": {"id": fixture["fixtureId"], "sha256": digest, "application": fixture["application"],
                    "operation": fixture["operation"]},
        "criterion": {"neighbours": "the same areas left out, each for the same reason, islands and neighbour lists, exactly",
                      "statistics": f"I, E[I], V[I] and each local I within {REL} relative ({ABS} absolute near 0); z by formula within "
                                      f"1e-11; each quadrant exactly",
                        "pByFormula": f"two-tailed p within {P_NORMAL_REL} relative of esda's p_rand (Fieldwork's erfc fit)",
                      "p": f"|p_fw - p_ref| <= 4 sqrt(p_ref (1 - p_ref) / {shuffles}) + 0.002; p_ref exact, a tie counted in either "
                             f"tail, where at most {EXACT_LIMIT} draws or orderings, else esda with {PERMUTATIONS} permutations"},
        "cases": cases,
        "esdaFindings": {"note": "Areas where esda's own local p, from 99,999 permutations, is further from the exact p than "
                                 "its permutations allow: ties split by rounding in esda. Recorded, not counted against "
                                 "Fieldwork.", "areas": esda_findings},
        "libpysalFindings": {"note": "Layers where libpysal's attach_islands joins an island one way only: it sets an island's "
                                     "list to its nearest alone, losing a link an earlier island made to it. The reference "
                                     "joins each island to its KNN (k = 1) nearest both ways. Recorded, not counted against "
                                     "Fieldwork.", "layers": libpysal_findings},
        "notEstablished": [
            "That the method is right. Agreement means Fieldwork and PySAL give the same figures on these layers; where "
            "both share a definition's weakness, they agree on it.",
            "Each p-value exactly: the two use different random streams, so agreement is within what the shuffles allow, "
            "and with this many comparisons one may fall outside by chance alone.",
            "A real layer. These are made-up squares; a published boundary file, simplified, may not share vertices "
            "where areas meet, and queen contiguity would then find islands that are not.",
            "Islands joined by centroid on shapes other than squares: libpysal's centroid is the area-weighted one.",
            "That queen contiguity, row standardisation or rate adjustment suit any particular layer, or that a "
            "labelled cluster means anything.",
            "That the normal curve suits a small layer: the z and p by formula agree with esda's, but ArcGIS asks for "
            "30 or more features, and six of these eight cases have fewer (17, 17, 13, 4, 16 and 11 areas).",
        ],
        "agrees": bool(cases) and all(c["agrees"] for c in cases),
    }


if __name__ == "__main__":
    report = run()
    RESULT.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("AGREES" if report["agrees"] else "DIVERGES")
    for c in report["cases"]:
        bad = [f for f in c["figures"] if not f["agrees"]]
        print(f"  {c['name']:75} {len(c['figures']) - len(bad)}/{len(c['figures'])}")
        for f in bad[:12]:
            print("    DIVERGES", f)
    for f in report["esdaFindings"]["areas"]:
        print("  esda differs from exact:", f)
    for f in report["libpysalFindings"]["layers"]:
        print("  attach_islands one way:", f)
    print(f"Wrote {RESULT.relative_to(HERE.parent.parent)}")
