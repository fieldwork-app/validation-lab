"""Check 76: Genetic distance (Tamura-Nei 1993, p-distance, SNP, and WHO 2009 SDRM site masking),
checked independently in Python, verified for cluster component parity with NetworkX, and checked
against R's ape::dist.dna where R + ape are installed.

Fieldwork's Genetic distance widget, on main since release 0.232.0 (`src/genetic-distance.ts`, Experiment
259), computes pairwise Tamura-Nei 1993 (TN93; Mol Biol Evol 10:512-526), SNP, and p-distance over aligned
nucleotide sets with three IUPAC ambiguity modes (`resolve`, `average`, `skip`) and first-class HXB2 WHO 2009
SDRM masking (43 codons = 129 nt positions).

Criteria, fixed before running:
1. Every pairwise distance agrees with the independent Python Tamura-Nei 1993 / SNP implementation to within
   1e-7 absolute (matching Fieldwork's 8-decimal rounded output), with exact overlap_bp counts.
2. The WHO 2009 SDRM mask covers exactly 43 codons (129 nt) and eliminates convergent K103N + M184V distance.
3. Connected components on the 6 projected Steegen et al. 2016 isolates at TN93 <= 0.015 match NetworkX
   (3 disjoint pairs).
4. R's ape::dist.dna, given the same sequences, returns the same distance to within 1e-7 for every case where
   it is being asked the same question: the five whose sequences are canonical ACGT, with any masked column
   deleted before it is asked. The three IUPAC cases and the Steegen cluster carry ambiguity codes or gaps,
   where ape's treatment is its own and a disagreement would say nothing about Fieldwork.

What this cannot establish: a second opinion on the three ambiguity modes or on the gapped Steegen cluster,
which ape is not asked about; `hivtrace` CLI runs; epidemiological transmission directionality (genetic links
are not proven transmission).

Design record: fieldwork docs/experiments/259-genomic-epidemiology-phase-b.md.
"""
import json
import math
import pathlib
import platform
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

import networkx as nx

from .fixtures import load_fixture

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "genetic-distance-001.json"
RESULT = HERE.parent / "results" / "check-76-genetic-distance.json"
R_HELPER = HERE / "r_genetic_distance.R"

# THE WHO 2009 SURVEILLANCE DRUG RESISTANCE MUTATIONS, written out here from Bennett et al., PLoS ONE
# 2009;4(3):e4724, Tables 1 and 2 (open access), not read from Fieldwork. Each is the mutation as the paper
# names it: wild-type residue, codon, substitution. Several mutations share a codon, and it is the codon that
# is masked, so the positions below are the paper's mutations and the set of codons follows from them.
WHO_2009_SDRM_PI = (
    "L23I L24I D30N V32I M46I M46L I47V I47A G48V G48M I50V I50L F53L F53Y I54V I54L I54M I54A I54T I54S "
    "G73S G73T G73C G73A L76V V82A V82T V82F V82S V82C V82M V82L N83D I84V I84A I84C I85V N88D N88S L90M"
).split()
WHO_2009_SDRM_NRTI = (
    "M41L K65R D67N D67G D67E T69D T69ins K70R K70E L74V L74I V75M V75T V75A V75S F77L Y115F F116Y "
    "Q151M M184V M184I L210W T215Y T215F T215I T215S T215C T215D T215V T215E K219Q K219E K219N K219R"
).split()
WHO_2009_SDRM_NNRTI = (
    "L100I K101E K101P K103N K103S V106M V106A V179F Y181C Y181I Y181V Y188L Y188H Y188C "
    "G190A G190S G190E P225H M230L"
).split()
# HIV-1 HXB2 (GenBank K03455.1) pol gene starts, as published: protease codon 1 at 2253, reverse
# transcriptase codon 1 at 2550.
HXB2_PR_START_1BASED = 2253
HXB2_RT_START_1BASED = 2550


def _codons(tokens):
    """The codon numbers the paper's mutation names carry, each once, in order."""
    return sorted({int("".join(ch for ch in t[1:] if ch.isdigit())) for t in tokens})


def who_2009_sdrm_offsets(window_start_1based, window_length):
    """The 0-based nucleotide offsets a WHO 2009 SDRM mask covers in a reference-coordinate window.

    Derived here from the published mutation list and the published HXB2 gene starts, so an off-by-one in
    Fieldwork's own coordinates shows up as a set that does not match rather than passing on a count alone.
    """
    offsets = set()
    for start, codons in ((HXB2_PR_START_1BASED, _codons(WHO_2009_SDRM_PI)),
                          (HXB2_RT_START_1BASED, _codons(WHO_2009_SDRM_NRTI + WHO_2009_SDRM_NNRTI))):
        for codon in codons:
            first = start + (codon - 1) * 3
            for k in range(3):
                offset = first + k - window_start_1based
                if 0 <= offset < window_length:
                    offsets.add(offset)
    return offsets


def ape_second_opinion(sequences, metric):
    """Ask R's ape::dist.dna for pairwise distances on canonical ACGT unmasked pairs when R + ape are available."""
    if sys.platform == "emscripten":
        return {"status": "not available", "reason": "R is not available in the browser kernel"}
    rscript = shutil.which("Rscript")
    if not rscript:
        return {"status": "not available", "reason": "Rscript is not installed"}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump({"metric": metric, "sequences": sequences}, tf)
        tpath = pathlib.Path(tf.name)
    try:
        proc = subprocess.run([rscript, str(R_HELPER), str(tpath)], capture_output=True, text=True, check=False)
    finally:
        tpath.unlink(missing_ok=True)
    if proc.returncode == 3:
        return {"status": "not available", "reason": proc.stdout.strip() or proc.stderr.strip() or "ape/jsonlite not installed"}
    if proc.returncode != 0:
        return {"status": "failed", "reason": (proc.stderr or proc.stdout).strip()[:300]}
    pairs, version = {}, None
    for line in proc.stdout.strip().splitlines():
        if line.startswith("#ape\t"):
            version = line.split("\t", 1)[1].strip()
            continue
        a, b, raw = line.split("\t")
        pairs[(a, b)] = None if raw == "NA" else float(raw)
    return {"status": "answered", "version": version, "pairs": pairs}

IUPAC = {
    "A": ("A",), "C": ("C",), "G": ("G",), "T": ("T",), "U": ("T",),
    "R": ("A", "G"), "Y": ("C", "T"), "M": ("A", "C"), "K": ("G", "T"),
    "S": ("C", "G"), "W": ("A", "T"),
    "B": ("C", "G", "T"), "D": ("A", "G", "T"), "H": ("A", "C", "T"), "V": ("A", "C", "G"),
    "N": ("A", "C", "G", "T"),
}


def pair_distance(seq_a, seq_b, metric, mode, masked_set):
    n = 0
    p1 = p2 = q = 0.0
    counts = {"A": 0.0, "C": 0.0, "G": 0.0, "T": 0.0}
    for i, (ca, cb) in enumerate(zip(seq_a, seq_b, strict=True)):
        if i in masked_set or ca == "-" or cb == "-":
            continue
        ba, bb = IUPAC.get(ca), IUPAC.get(cb)
        if not ba or not bb:
            continue
        if mode == "skip" and (len(ba) > 1 or len(bb) > 1):
            continue
        n += 1
        if mode == "resolve":
            shared = [x for x in ba if x in bb]
            if shared:
                w = 2.0 / len(shared)
                for x in shared:
                    counts[x] += w
                continue
        inv = 1.0 / (len(ba) * len(bb))
        for x in ba:
            for y in bb:
                counts[x] += inv
                counts[y] += inv
                if x == y:
                    continue
                if {x, y} == {"A", "G"}:
                    p1 += inv
                elif {x, y} == {"C", "T"}:
                    p2 += inv
                else:
                    q += inv
    diffs = p1 + p2 + q
    if metric == "snp":
        return diffs, n, diffs
    if metric == "p-distance":
        return diffs / n, n, diffs
    if diffs == 0:
        return 0.0, n, 0.0
    gA, gC, gG, gT = (counts[b] / (2 * n) for b in "ACGT")
    gR, gY = gA + gG, gC + gT
    P1, P2, Q = p1 / n, p2 / n, q / n
    K1, K2 = 2 * gA * gG / gR, 2 * gC * gT / gY
    K3 = 2 * (gR * gY - gA * gG * gY / gR - gC * gT * gR / gY)
    w1, w2, w3 = 1 - P1 / K1 - Q / (2 * gR), 1 - P2 / K2 - Q / (2 * gY), 1 - Q / (2 * gR * gY)
    if w1 <= 0 or w2 <= 0 or w3 <= 0:
        return None, n, diffs
    return -K1 * math.log(w1) - K2 * math.log(w2) - K3 * math.log(w3), n, diffs


def run(fixture_path=FIXTURE):
    fixture, digest = load_fixture(fixture_path)
    sdrm_indices = set(fixture["input"]["sdrmMaskIndices0Based"])
    divergences, cases = [], []
    ape_version = None
    if len(sdrm_indices) != 129:
        divergences.append({"what": "sdrm-mask-size", "got": len(sdrm_indices), "expected": 129})
    # THE MASK ITSELF, not only its size: every masked case is a window of this length that begins at HXB2
    # protease codon 1, so the offsets the WHO 2009 list gives can be worked out here and compared one for one.
    # Checking the count alone would pass an off-by-one that moved a codon, as long as it moved it inside.
    masked_lengths = {len(c["sequences"][0]["sequence"]) for c in fixture["input"]["cases"] if c["masked"]}
    sdrm_mask_derived = None
    if len(masked_lengths) == 1:
        window_length = masked_lengths.pop()
        sdrm_mask_derived = who_2009_sdrm_offsets(HXB2_PR_START_1BASED, window_length)
        if sdrm_mask_derived != sdrm_indices:
            divergences.append({
                "what": "sdrm-mask-positions",
                "window1Based": [HXB2_PR_START_1BASED, HXB2_PR_START_1BASED + window_length - 1],
                "inFixtureOnly": sorted(sdrm_indices - sdrm_mask_derived),
                "inWho2009Only": sorted(sdrm_mask_derived - sdrm_indices),
            })
    elif masked_lengths:
        divergences.append({"what": "sdrm-mask-window", "got": sorted(masked_lengths),
                            "expected": "one alignment length across the masked cases"})

    for inp, out in zip(fixture["input"]["cases"], fixture["output"]["cases"], strict=True):
        seqs = inp["sequences"]
        masked_set = sdrm_indices if inp["masked"] else set()
        max_d = inp.get("maxDistance", math.inf)
        min_ov = inp["minOverlap"]
        want_links = []
        for i in range(len(seqs)):
            for j in range(i + 1, len(seqs)):
                d, ov, diffs = pair_distance(seqs[i]["sequence"], seqs[j]["sequence"], inp["metric"], inp["ambiguityMode"], masked_set)
                if ov < min_ov or d is None:
                    continue
                if d <= max_d:
                    want_links.append({"source": seqs[i]["id"], "target": seqs[j]["id"], "distance": d, "overlapBp": ov, "differences": diffs})

        ok = len(out["links"]) == len(want_links) and out["maskedSites"] == len(masked_set)
        max_err = 0.0
        if ok:
            for got_l, want_l in zip(out["links"], want_links, strict=True):
                err = abs(got_l["distance"] - want_l["distance"])
                max_err = max(max_err, err)
                if (got_l["source"] != want_l["source"] or got_l["target"] != want_l["target"]
                        or got_l["overlapBp"] != want_l["overlapBp"] or err > 1e-7):
                    ok = False
        extra = {}
        if inp["name"] == "steegen-6-cluster-isolates-masked-tn93":
            G = nx.Graph()
            for l in out["links"]:
                G.add_edge(l["source"], l["target"], weight=l["distance"])
            comps = sorted(len(c) for c in nx.connected_components(G))
            extra["networkxComponentSizes"] = comps
            ok = ok and comps == [2, 2, 2]
        # R ape::dist.dna second opinion, asked of every case where ape is being asked the same question.
        # Canonical ACGT means no ambiguity code is present, so the ambiguity mode cannot change the answer;
        # a masked site is deleted from the columns handed to ape, which is what masking it does here.
        # The three ambiguity cases and the Steegen cluster carry IUPAC codes or gaps, where ape's own
        # treatment is its own and a disagreement would say nothing about Fieldwork.
        if all(set(s["sequence"].upper()) <= set("ACGT") for s in seqs):
            asked = [{"id": s["id"],
                      "sequence": "".join(ch for i, ch in enumerate(s["sequence"]) if i not in masked_set)}
                     for s in seqs]
            r_op = ape_second_opinion(asked, inp["metric"])
            if r_op["status"] == "answered":
                ape_err = 0.0
                for lk in out["links"]:
                    key = (lk["source"], lk["target"])
                    val = r_op["pairs"].get(key, r_op["pairs"].get((key[1], key[0])))
                    if val is None:
                        ok = False
                        continue
                    err = abs(lk["distance"] - val)
                    ape_err = max(ape_err, err)  # recorded whether or not it is within tolerance,
                    if err > 1e-7:               # so a divergence says how far apart the two are
                        ok = False
                ape_version = r_op["version"]
                extra["ape"] = {"status": "answered", "version": ape_version,
                                "sitesAsked": len(asked[0]["sequence"]), "maxAbsError": ape_err}
            else:
                extra["ape"] = r_op
        entry = {"name": inp["name"], "metric": inp["metric"], "ambiguityMode": inp["ambiguityMode"],
                 "maskedSites": out["maskedSites"], "linkCount": len(out["links"]), "maxAbsError": max_err,
                 **extra, "agrees": ok}
        cases.append(entry)
        if not ok:
            divergences.append({"what": inp["name"], **entry})

    report = {
        "check": "76-genetic-distance",
        "fixture": {
            "id": fixture["fixtureId"],
            "sha256": digest,
            "application": fixture["application"],
            "operation": fixture["operation"],
        },
        "release": fixture["operation"]["release"],
        "agrees": not divergences,
        "sdrmMask": {
            "codons": len(_codons(WHO_2009_SDRM_PI)) + len(_codons(WHO_2009_SDRM_NRTI + WHO_2009_SDRM_NNRTI)),
            "nucleotides": len(sdrm_indices),
            "derivedFromWho2009": sdrm_mask_derived is not None and sdrm_mask_derived == sdrm_indices,
            "source": "Bennett et al., PLoS ONE 2009;4(3):e4724, with HXB2 K03455.1 PR at 2253 and RT at 2550",
        },
        "cases": cases,
        "divergences": divergences,
        "environment": {"python": platform.python_version(), "networkx": nx.__version__,
                        **({"ape": ape_version} if ape_version else {})},
        "ranAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "notEstablished": [
            "A second opinion on the three ambiguity modes and on the gapped six-isolate cluster: ape is asked "
            "only about the five canonical-ACGT cases, so that a disagreement would be about the distance and "
            "not about whose ambiguity convention is whose.",
            "Anything from ape where R or the ape package is not installed on the runner: the per-case 'ape' "
            "block says which it was.",
            "That genetic closeness proves direct transmission or direction of spread.",
        ],
    }
    if sys.platform != "emscripten":
        RESULT.parent.mkdir(parents=True, exist_ok=True)
        RESULT.write_text(json.dumps(report, indent=1) + "\n")
    return report


if __name__ == "__main__":
    r = run()
    print("agrees:", r["agrees"])
    for d in r["divergences"]:
        print(" ", d)
