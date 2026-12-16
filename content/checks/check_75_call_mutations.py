"""Check 75: Call mutations (pairwise reference alignment and IUPAC codon translation), checked independently
in Python and against Steegen et al. 2016's published Stanford CPR v6.0 WHO 2009 SDRM calls.

Fieldwork's Call mutations widget, on main since release 0.232.0 (`src/pairwise-align-and-call.ts`, Experiment
259), aligns raw unaligned nucleotide sequences to a declared reference (HIV-1 HXB2 K03455.1) and translates
PR (2253..2549) and RT (2550..4229) codons with explicit IUPAC ambiguity handling (`strict-phased` vs
`permissive`).

Criteria, fixed before running:
1. Every synthetic edge case (wild-type, single-base IUPAC mixture AAW -> K103N, reverse-complement detection,
   unphased 2-base codon RTR under strict-phased vs permissive, 3-bp deletion D67del, 3-bp insertion T69ins,
   and NNN ambiguous codon) matches the independent Python reference implementation on strand, mutations,
   deletions, insertions, and ambiguousCodons.
2. Every one of the five public-domain GenBank HIV-1 pol isolates from Steegen et al. 2016 (KT893006.1,
   KT893009.1, KT893038.1, KT893090.1, KT893126.1) matches Steegen Table 2's published Stanford CPR v6.0
   WHO 2009 SDRMs exactly across PI, NRTI, and NNRTI, and agrees with independent Python codon translation.

What this cannot establish: full-genome (> 10 kb) pairwise alignment parity; non-WHO-SDRM polymorphisms
against live Stanford Sierra API; clinical treatment recommendations.

Design record: fieldwork docs/experiments/259-genomic-epidemiology-phase-b.md.
"""
import json
import pathlib
import platform
import sys
from datetime import datetime, timezone

import numpy as np

from .fixtures import load_fixture

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "call-mutations-001.json"
RESULT = HERE.parent / "results" / "check-75-call-mutations.json"

IUPAC = {
    "A": "A", "C": "C", "G": "G", "T": "T", "U": "T",
    "R": "AG", "Y": "CT", "M": "AC", "K": "GT", "S": "CG", "W": "AT",
    "B": "CGT", "D": "AGT", "H": "ACT", "V": "ACG", "N": "ACGT",
}
COMP = str.maketrans("ACGTURYMKSWBDHVN-", "TGCAAYRKMSWVHDBN-")
CODONS = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L", "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M", "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S", "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T", "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*", "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K", "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W", "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R", "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}
WHO_2009_SDRM = {
    "PI": {
        "L23I", "L24I", "D30N", "V32I", "M46I", "M46L", "I47V", "I47A", "G48V", "G48M", "I50V", "I50L",
        "F53L", "F53Y", "I54V", "I54L", "I54M", "I54A", "I54T", "I54S", "G73S", "G73T", "G73C", "G73A",
        "L76V", "V82A", "V82T", "V82F", "V82S", "V82C", "V82M", "V82L", "N83D", "I84V", "I84A", "I84C",
        "I85V", "N88D", "N88S", "L90M",
    },
    "NRTI": {
        "M41L", "K65R", "D67N", "D67G", "D67E", "T69D", "T69ins", "K70R", "K70E", "L74V", "L74I",
        "V75M", "V75T", "V75A", "V75S", "F77L", "Y115F", "F116Y", "Q151M", "M184V", "M184I",
        "L210W", "T215Y", "T215F", "T215I", "T215S", "T215C", "T215D", "T215V", "T215E",
        "K219Q", "K219E", "K219N", "K219R",
    },
    "NNRTI": {
        "L100I", "K101E", "K101P", "K103N", "K103S", "V106M", "V106A", "V179F", "Y181C", "Y181I", "Y181V",
        "Y188L", "Y188H", "Y188C", "G190A", "G190S", "G190E", "P225H", "M230L",
    },
}


def revcomp(seq):
    return seq.upper().translate(COMP)[::-1]


def seed_hits(ref, q, k=9):
    idx = {}
    for i in range(len(ref) - k + 1):
        idx.setdefault(ref[i:i + k], []).append(i)
    votes = {}
    for qi in range(0, len(q) - k + 1, 2):
        for ri in idx.get(q[qi:qi + k], ()):
            d = round((ri - qi) / 4) * 4
            votes[d] = votes.get(d, 0) + 1
    if not votes:
        return 0, 0
    best_d = max(votes, key=votes.get)
    return best_d, votes[best_d]


def semiglobal_align(ref, query, band=48):
    """Independent Python semi-global Gotoh alignment (free end-gaps on ref)."""
    df, hf = seed_hits(ref, query)
    rc = revcomp(query)
    dr, hr = seed_hits(ref, rc)
    strand = "-" if hr > hf * 1.2 else "+"
    q = rc if strand == "-" else query
    diag = dr if strand == "-" else df

    m, n = len(q), len(ref)
    w = 2 * band + 1
    neg = -10**9
    M = np.full((m + 1, w), neg, dtype=np.int32)
    Ix = np.full((m + 1, w), neg, dtype=np.int32)
    Iy = np.full((m + 1, w), neg, dtype=np.int32)
    TB = np.zeros((m + 1, w), dtype=np.uint8)
    for d in range(-band, band + 1):
        j = diag + d
        if 0 <= j <= n:
            M[0, d + band] = 0

    g_open, g_ext = -6, -1
    for i in range(1, m + 1):
        qb = set(IUPAC.get(q[i - 1], ""))
        for d in range(-band, band + 1):
            j = i + diag + d
            if j < 0 or j > n:
                continue
            col = d + band
            if d + 1 <= band:
                a, b = int(M[i - 1, col + 1]) + g_open + g_ext, int(Ix[i - 1, col + 1]) + g_ext
                if a >= b:
                    Ix[i, col] = a
                else:
                    Ix[i, col] = b
                    TB[i, col] |= 1 << 2
            if j > 0 and d - 1 >= -band:
                a, b = int(M[i, col - 1]) + g_open + g_ext, int(Iy[i, col - 1]) + g_ext
                if a >= b:
                    Iy[i, col] = a
                else:
                    Iy[i, col] = b
                    TB[i, col] |= 2 << 4
            if j > 0:
                rb = ref[j - 1]
                sub = 2 if (len(qb) == 1 and rb in qb) else (1 if rb in qb else -2)
                cands = (int(M[i - 1, col]), int(Ix[i - 1, col]), int(Iy[i - 1, col]))
                best = max(cands)
                if best > neg // 2:
                    M[i, col] = best + sub
                    TB[i, col] |= cands.index(best)

    best_s, best_d, state = neg, 0, 0
    for d in range(-band, band + 1):
        j = m + diag + d
        if 0 <= j <= n:
            col = d + band
            for st, arr in enumerate((M, Ix, Iy)):
                if int(arr[m, col]) > best_s:
                    best_s, best_d, state = int(arr[m, col]), d, st

    i, d = m, best_d
    aligned = {}
    ins = {}
    while i > 0:
        col = d + band
        tb = int(TB[i, col])
        j = i + diag + d
        if state == 0:
            aligned[j - 1] = q[i - 1]
            state = tb & 3
            i -= 1
        elif state == 1:
            ins[j - 1] = q[i - 1] + ins.get(j - 1, "")
            state = (tb >> 2) & 3
            i -= 1
            d += 1
        else:
            aligned[j - 1] = "-"
            state = (tb >> 4) & 3
            d -= 1
    return strand, aligned, ins


def translate_gene(ref_pol, window_start1, gene, aligned, ins, policy):
    muts, dels, ins_calls, ambig = [], [], [], []
    n_codons = (gene["end1"] - gene["start1"] + 1) // 3
    for c in range(1, n_codons + 1):
        p0 = (gene["start1"] - window_start1) + (c - 1) * 3
        if p0 not in aligned or (p0 + 1) not in aligned or (p0 + 2) not in aligned:
            continue
        r_aa = CODONS[ref_pol[p0:p0 + 3]]
        ins_len = sum(len(ins.get(p0 + k, "")) for k in range(3))
        if ins_len > 0 and ins_len % 3 == 0:
            ins_calls.append(f"{r_aa}{c}ins")
        tri = [aligned[p0], aligned[p0 + 1], aligned[p0 + 2]]
        if tri == ["-", "-", "-"]:
            dels.append(f"{r_aa}{c}del")
            continue
        if "-" in tri:
            continue
        sets = [IUPAC[b] for b in tri]
        aas = sorted({CODONS[x + y + z] for x in sets[0] for y in sets[1] for z in sets[2]})
        amb_pos = sum(len(s) > 1 for s in sets)
        if (policy == "strict-phased" and amb_pos >= 2 and len(aas) > 1) or len(aas) > 4:
            ambig.append(c)
            continue
        for aa in aas:
            if aa != "*" and aa != r_aa:
                muts.append(f"{r_aa}{c}{aa}")
    return {"mutations": muts, "deletions": dels, "insertions": ins_calls, "ambiguousCodons": ambig}


def run(fixture_path=FIXTURE):
    fixture, digest = load_fixture(fixture_path)
    ref_pol = fixture["input"]["referencePol2253to4229"]
    win_start = fixture["declaredParameters"]["referenceWindow1Based"][0]
    genes = {g["name"]: g for g in fixture["declaredParameters"]["genes"]}
    divergences = []

    synth_results = []
    for inp, out in zip(fixture["input"]["syntheticCases"], fixture["output"]["syntheticCases"], strict=True):
        strand, aln, ins = semiglobal_align(ref_pol, inp["sequence"])
        rt_want = translate_gene(ref_pol, win_start, genes["RT"], aln, ins, inp["policy"])
        pr_want = translate_gene(ref_pol, win_start, genes["PR"], aln, ins, inp["policy"])
        ok = (
            out["strand"] == strand
            and out["RT"]["mutations"] == rt_want["mutations"]
            and out["RT"]["deletions"] == rt_want["deletions"]
            and out["RT"]["insertions"] == rt_want["insertions"]
            and out["RT"]["ambiguousCodons"] == rt_want["ambiguousCodons"]
            and out["PR"]["mutations"] == pr_want["mutations"]
        )
        entry = {"name": inp["name"], "policy": inp["policy"], "strand": out["strand"],
                 "fieldworkRT": {k: out["RT"][k] for k in ("mutations", "deletions", "insertions", "ambiguousCodons")},
                 "independentRT": rt_want, "agrees": ok}
        synth_results.append(entry)
        if not ok:
            divergences.append({"what": "synthetic", **entry})

    real_results = []
    for inp, out in zip(fixture["input"]["realIsolates"], fixture["output"]["realIsolates"], strict=True):
        strand, aln, ins = semiglobal_align(ref_pol, inp["sequence"])
        pr_want = translate_gene(ref_pol, win_start, genes["PR"], aln, ins, "strict-phased")
        rt_want = translate_gene(ref_pol, win_start, genes["RT"], aln, ins, "strict-phased")

        def sdrms(pr_m, rt_m, rt_ins):
            rt_all = set(rt_m) | set(rt_ins)
            return {
                "PI": sorted(m for m in pr_m if m in WHO_2009_SDRM["PI"]),
                "NRTI": sorted(m for m in rt_all if m in WHO_2009_SDRM["NRTI"]),
                "NNRTI": sorted(m for m in rt_all if m in WHO_2009_SDRM["NNRTI"]),
            }

        fw_sdrm = sdrms(out["PR"]["mutations"], out["RT"]["mutations"], out["RT"]["insertions"])
        ind_sdrm = sdrms(pr_want["mutations"], rt_want["mutations"], rt_want["insertions"])
        pub_sdrm = {k: sorted(v) for k, v in inp["publishedTable2Sdrm"].items()}
        ok = (out["strand"] == strand) and (fw_sdrm == ind_sdrm == pub_sdrm)
        entry = {"accession": inp["accession"], "fieldworkSdrm": fw_sdrm,
                 "independentSdrm": ind_sdrm, "publishedTable2Sdrm": pub_sdrm, "agrees": ok}
        real_results.append(entry)
        if not ok:
            divergences.append({"what": "real-isolate", **entry})

    report = {
        "check": "75-call-mutations",
        "fixture": {
            "id": fixture["fixtureId"],
            "sha256": digest,
            "application": fixture["application"],
            "operation": fixture["operation"],
        },
        "release": fixture["operation"]["release"],
        "agrees": not divergences,
        "syntheticCases": synth_results,
        "realIsolates": real_results,
        "divergences": divergences,
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "ranAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "notEstablished": [
            "That the aligner is a third party's. The banded Gotoh aligner and IUPAC codon translator compared "
            "against here are written in this repository in numpy, with the same scoring Fieldwork uses "
            "(+2 match, +1 ambiguous match, -2 mismatch, -6 gap open, -1 gap extend) and the same 1.2x strand "
            "ratio. Two implementations of one published algorithm agreeing says the algorithm was implemented "
            "twice the same way; the five Steegen isolates, called by Stanford CPR v6.0, are the outside opinion.",
            "Live Stanford Sierra API agreement on non-WHO-SDRM polymorphisms.",
            "Clinical treatment recommendations.",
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
