"""Check 75: Call mutations (pairwise reference alignment and IUPAC codon translation), checked independently
in Python, re-aligned by Biopython, and checked against Steegen et al. 2016's published Stanford CPR v6.0
WHO 2009 SDRM calls.

Fieldwork's Call mutations widget, on main since release 0.232.0 (`src/pairwise-align-and-call.ts`, Experiment
259), aligns raw unaligned nucleotide sequences to a declared reference (HIV-1 HXB2 K03455.1) and translates
PR (2253..2549) and RT (2550..4229) codons with explicit IUPAC ambiguity handling (`strict-phased` vs
`permissive`).

Criteria, fixed before running:
1. Every synthetic edge case (wild-type, single-base IUPAC mixture AAW -> K103N, reverse-complement detection,
   unphased 2-base codon RTR under strict-phased vs permissive, 3-bp deletion D67del, 3-bp insertion T69ins,
   and NNN ambiguous codon) matches the independent Python reference implementation on strand, mutations,
   deletions, insertions, and ambiguousCodons.
2. Bio.Align.PairwiseAligner, set to the scoring Fieldwork declares, lands on the same alignment of every
   sequence, and the same calls are read from it. Strand is decided there by score rather than by seed hits,
   so the two rules agreeing is two rules agreeing.
3. Every one of the five public-domain GenBank HIV-1 pol isolates from Steegen et al. 2016 (KT893006.1,
   KT893009.1, KT893038.1, KT893090.1, KT893126.1) matches Steegen Table 2's published Stanford CPR v6.0
   WHO 2009 SDRMs exactly across PI, NRTI, and NNRTI, and agrees with independent Python codon translation.

What this cannot establish: full-genome (> 10 kb) pairwise alignment parity; non-WHO-SDRM polymorphisms
against live Stanford Sierra API; clinical treatment recommendations. The codon translator all three
alignments are read with is this file's own, whoever aligned them.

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


ALIGN_ALPHABET = "ACGTURYMKSWBDHVN"


def biopython_aligner():
    """Bio.Align.PairwiseAligner set to the scoring Fieldwork declares, or None where Biopython is absent.

    The substitution matrix is built from the same rule the widget declares and this file's own aligner
    applies -- +2 for an unambiguous match, +1 where the reference base is one of an ambiguous query base's
    possibilities, -2 otherwise. Biopython charges open_gap_score for a gap's first base and
    extend_gap_score for each one after it, so a Gotoh -6 open plus -1 per base is -7 and -1 here. End gaps
    on the reference are free (end_deletion_score), which is what makes the alignment semi-global: the query
    is a fragment of the pol window, not the whole of it.
    """
    try:
        from Bio.Align import PairwiseAligner, substitution_matrices
    except ImportError:
        return None
    matrix = substitution_matrices.Array(alphabet=ALIGN_ALPHABET, dims=2)
    for ref_base in ALIGN_ALPHABET:
        for query_base in ALIGN_ALPHABET:
            possibilities = set(IUPAC.get(query_base, ""))
            matrix[ref_base, query_base] = (
                2.0 if (len(possibilities) == 1 and ref_base in possibilities)
                else (1.0 if ref_base in possibilities else -2.0))
    aligner = PairwiseAligner()
    aligner.substitution_matrix = matrix
    aligner.mode = "global"
    aligner.open_gap_score = -7.0
    aligner.extend_gap_score = -1.0
    aligner.end_deletion_score = 0.0
    return aligner


def biopython_align(ref, query, aligner):
    """The same question asked of another author's aligner, answered in this file's own alignment shape.

    Strand is decided by which of the sequence and its reverse complement scores higher, which is a
    different rule from the seed-hit ratio below -- so the two agreeing on strand is two rules agreeing,
    not one rule run twice.
    """
    if aligner is None:
        return {"status": "not available", "reason": "Biopython is not installed"}
    rc = revcomp(query)
    strand = "-" if aligner.score(ref, rc) > aligner.score(ref, query) else "+"
    q = rc if strand == "-" else query
    ref_blocks, query_blocks = aligner.align(ref, q)[0].aligned
    aligned, ins = {}, {}
    for (ref_start, ref_end), (query_start, _) in zip(ref_blocks, query_blocks):
        for k in range(ref_end - ref_start):
            aligned[int(ref_start) + k] = q[int(query_start) + k]
    for i in range(1, len(ref_blocks)):
        for j in range(int(ref_blocks[i - 1][1]), int(ref_blocks[i][0])):
            aligned[j] = "-"                      # the reference advanced and the query did not: a deletion
        q_prev_end, q_next = int(query_blocks[i - 1][1]), int(query_blocks[i][0])
        if q_next > q_prev_end:                   # the query advanced and the reference did not: an insertion
            ins[int(ref_blocks[i - 1][1]) - 1] = q[q_prev_end:q_next]
    import Bio
    return {"status": "answered", "version": Bio.__version__, "strand": strand, "aligned": aligned,
            "insertions": ins}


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
    aligner = biopython_aligner()

    def second_opinion(sequence, policy, strand, aln, ins, rt_want, pr_want):
        """Re-align with Biopython and translate the result with the same translator, then compare the calls.

        What this tests is the alignment: the codon translator is this file's either way. An identical
        alignment is reported as such, because two aligners landing on the same gaps is the stronger
        statement, and the calls are compared whether or not the alignments match.
        """
        bio = biopython_align(ref_pol, sequence, aligner)
        if bio["status"] != "answered":
            return bio, True
        bio_rt = translate_gene(ref_pol, win_start, genes["RT"], bio["aligned"], bio["insertions"], policy)
        bio_pr = translate_gene(ref_pol, win_start, genes["PR"], bio["aligned"], bio["insertions"], policy)
        agrees = (bio["strand"] == strand and bio_rt == rt_want
                  and bio_pr["mutations"] == pr_want["mutations"])
        report = {"status": "answered", "version": bio["version"], "strand": bio["strand"],
                  "sameAlignment": bio["aligned"] == aln and bio["insertions"] == ins,
                  "agrees": agrees}
        if not agrees:
            report["RT"] = bio_rt
            report["PRmutations"] = bio_pr["mutations"]
        return report, agrees

    synth_results = []
    for inp, out in zip(fixture["input"]["syntheticCases"], fixture["output"]["syntheticCases"], strict=True):
        strand, aln, ins = semiglobal_align(ref_pol, inp["sequence"])
        rt_want = translate_gene(ref_pol, win_start, genes["RT"], aln, ins, inp["policy"])
        pr_want = translate_gene(ref_pol, win_start, genes["PR"], aln, ins, inp["policy"])
        bio_report, bio_ok = second_opinion(inp["sequence"], inp["policy"], strand, aln, ins, rt_want, pr_want)
        ok = bio_ok and (
            out["strand"] == strand
            and out["RT"]["mutations"] == rt_want["mutations"]
            and out["RT"]["deletions"] == rt_want["deletions"]
            and out["RT"]["insertions"] == rt_want["insertions"]
            and out["RT"]["ambiguousCodons"] == rt_want["ambiguousCodons"]
            and out["PR"]["mutations"] == pr_want["mutations"]
        )
        entry = {"name": inp["name"], "policy": inp["policy"], "strand": out["strand"],
                 "fieldworkRT": {k: out["RT"][k] for k in ("mutations", "deletions", "insertions", "ambiguousCodons")},
                 "independentRT": rt_want, "biopython": bio_report, "agrees": ok}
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
        bio_report, bio_ok = second_opinion(inp["sequence"], "strict-phased", strand, aln, ins, rt_want, pr_want)
        ok = bio_ok and (out["strand"] == strand) and (fw_sdrm == ind_sdrm == pub_sdrm)
        entry = {"accession": inp["accession"], "fieldworkSdrm": fw_sdrm,
                 "independentSdrm": ind_sdrm, "publishedTable2Sdrm": pub_sdrm,
                 "biopython": bio_report, "agrees": ok}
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
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        **({"biopython": synth_results[0]["biopython"]["version"]}
                           if synth_results[0]["biopython"]["status"] == "answered" else {})},
        "ranAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "notEstablished": [
            "That the codon translator is a third party's. Each sequence is aligned three times -- by "
            "Fieldwork, by the banded Gotoh aligner written in numpy in this repository, and by "
            "Bio.Align.PairwiseAligner, which is another author's -- but the IUPAC codon translation of all "
            "three alignments is this file's own translate_gene. The outside opinion on the calls themselves "
            "is the five Steegen isolates, whose SDRMs were called by Stanford CPR v6.0.",
            "A third aligner, where Biopython is not installed on the runner: the result's environment says "
            "whether it answered.",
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
