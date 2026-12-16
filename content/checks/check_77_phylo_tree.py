"""Check 77: Phylogenetic tree import (Newick and Nextstrain Auspice v2 JSON) and root-to-tip distances,
checked against independent graph shortest paths in NetworkX and molecular-clock slope in SciPy.

Fieldwork's Tree input widget, on main since release 0.232.0 (`src/phylo-tree.ts`, Experiment 259), parses
Newick and Auspice v2 JSON trees, distinguishes rooted vs unrooted (trifurcating root) and cladogram vs
phylogram, and exports a tip-level DataTable (`phyloTipTable`) with exact root-to-tip distances.

Criteria, fixed before running:
1. Every tip's root-to-tip distance matches NetworkX's weighted shortest path length from root to tip
   within 1e-7 absolute, and every tip's node depth matches unweighted shortest path length exactly.
2. Rooted vs unrooted (`rooted`) and branch-length presence (`hasBranchLengths`) match on the cladogram
   and trifurcating unrooted test trees.
3. Molecular clock regression (`scipy.stats.linregress` of root-to-tip vs `num_date` on the Auspice tree)
   is finite and positive, matching the tree's dated divergence.

What this cannot establish: live parity against R `ape::read.tree` or `Bio.Phylo` where those packages are
not installed; tree inference (which is out of scope for Fieldwork).

Design record: fieldwork docs/experiments/259-genomic-epidemiology-phase-b.md.
"""
import json
import pathlib
import platform
import re
import sys
from datetime import datetime, timezone

import networkx as nx
import scipy
from scipy.stats import linregress

from .fixtures import load_fixture

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "phylo-tree-001.json"
RESULT = HERE.parent / "results" / "check-77-phylo-tree.json"


def parse_newick_to_nx(raw):
    """Independent minimal recursive-descent Newick parser returning (DiGraph, root_id, tip_ids)."""
    # Remove [...] comments outside quotes
    cleaned = re.sub(r"\[[^\]]*\]", "", raw).strip()
    assert cleaned.endswith(";")
    s = cleaned[:-1].strip()
    G = nx.DiGraph()
    pos = [0]
    nid = [0]

    def skip_ws():
        while pos[0] < len(s) and s[pos[0]].isspace():
            pos[0] += 1

    def read_label():
        skip_ws()
        if pos[0] < len(s) and s[pos[0]] == "'":
            pos[0] += 1
            start = pos[0]
            while s[pos[0]] != "'":
                pos[0] += 1
            val = s[start:pos[0]]
            pos[0] += 1
            return val
        start = pos[0]
        while pos[0] < len(s) and s[pos[0]] not in "(),:;":
            pos[0] += 1
        return s[start:pos[0]].strip().replace("_", " ")

    def read_len():
        skip_ws()
        if pos[0] < len(s) and s[pos[0]] == ":":
            pos[0] += 1
            start = pos[0]
            while pos[0] < len(s) and s[pos[0]] not in "(),;":
                pos[0] += 1
            return float(s[start:pos[0]].strip())
        return None

    def subtree():
        skip_ws()
        cur = nid[0]
        nid[0] += 1
        G.add_node(cur, label="", is_tip=True)
        if pos[0] < len(s) and s[pos[0]] == "(":
            G.nodes[cur]["is_tip"] = False
            pos[0] += 1
            while True:
                ch, bl = subtree()
                G.add_edge(cur, ch, length=bl)
                skip_ws()
                if s[pos[0]] == ",":
                    pos[0] += 1
                    continue
                if s[pos[0]] == ")":
                    pos[0] += 1
                    break
        lbl = read_label()
        bl = read_len()
        G.nodes[cur]["label"] = lbl
        return cur, bl

    root, _ = subtree()
    tips = [n for n, d in G.nodes(data=True) if d["is_tip"]]
    return G, root, tips


def parse_auspice_to_nx(doc):
    G = nx.DiGraph()
    nid = [0]

    def walk(node, parent_id, parent_div):
        cur = nid[0]
        nid[0] += 1
        attrs = node.get("node_attrs", {})
        div = attrs.get("div")
        if isinstance(div, dict):
            div = div.get("value")
        is_tip = not node.get("children")
        G.add_node(cur, label=node.get("name", ""), is_tip=is_tip, div=div)
        if parent_id is not None:
            G.add_edge(parent_id, cur, length=(div - parent_div) if (div is not None and parent_div is not None) else None)
        for ch in node.get("children", []):
            walk(ch, cur, div)
        return cur

    root = walk(doc["tree"], None, None)
    tips = [n for n, d in G.nodes(data=True) if d["is_tip"]]
    return G, root, tips


def run(fixture_path=FIXTURE):
    fixture, digest = load_fixture(fixture_path)
    divergences = []

    # 1. Dated Newick tree verified against NetworkX shortest paths
    G_nwk, root_nwk, tips_nwk = parse_newick_to_nx(fixture["input"]["newickDated"])
    want_nwk = {
        G_nwk.nodes[t]["label"]: {
            "root_to_tip": nx.shortest_path_length(G_nwk, root_nwk, t, weight="length"),
            "depth": nx.shortest_path_length(G_nwk, root_nwk, t),
        }
        for t in tips_nwk
    }
    nwk_out = fixture["output"]["newickDated"]
    nwk_err = 0.0
    nwk_ok = nwk_out["summary"]["tipCount"] == len(want_nwk) and nwk_out["summary"]["rooted"] is True
    for tip in nwk_out["tips"]:
        w = want_nwk[tip["tip_id"]]
        err = abs(tip["root_to_tip"] - w["root_to_tip"])
        nwk_err = max(nwk_err, err)
        if err > 1e-7 or tip["depth"] != w["depth"]:
            nwk_ok = False
    if not nwk_ok:
        divergences.append({"what": "newickDated", "maxAbsError": nwk_err})

    # 2. Auspice v2 JSON verified against NetworkX shortest paths + SciPy molecular clock
    G_aus, root_aus, tips_aus = parse_auspice_to_nx(fixture["input"]["auspiceJson"])
    want_aus = {
        G_aus.nodes[t]["label"]: {
            "root_to_tip": nx.shortest_path_length(G_aus, root_aus, t, weight="length"),
            "depth": nx.shortest_path_length(G_aus, root_aus, t),
        }
        for t in tips_aus
    }
    aus_out = fixture["output"]["auspiceJson"]
    aus_err = 0.0
    aus_ok = aus_out["summary"]["tipCount"] == len(want_aus) and aus_out["summary"]["rooted"] is True
    for tip in aus_out["tips"]:
        w = want_aus[tip["tip_id"]]
        err = abs(tip["root_to_tip"] - w["root_to_tip"])
        aus_err = max(aus_err, err)
        if err > 1e-7 or tip["depth"] != w["depth"]:
            aus_ok = False
    clock = linregress([t["num_date"] for t in aus_out["tips"]], [t["root_to_tip"] for t in aus_out["tips"]])
    aus_ok = bool(aus_ok and float(clock.slope) > 0)
    if not aus_ok:
        divergences.append({"what": "auspiceJson", "maxAbsError": aus_err, "clockSlope": float(clock.slope)})

    # 3. Cladogram and unrooted: read from the two Newick strings here, not taken from the summary.
    # A tree with no branch lengths and a tree whose root has three children are what the two inputs are;
    # reading the flags alone would pass whatever the widget wrote, including a flag it set from nothing.
    G_cla, root_cla, tips_cla = parse_newick_to_nx(fixture["input"]["cladogramNewick"])
    clado_lengths = [d.get("length") for _, _, d in G_cla.edges(data=True)]
    clado_summary = fixture["output"]["cladogram"]["summary"]
    clado_want = {
        "tipCount": len(tips_cla),
        "totalNodes": G_cla.number_of_nodes(),
        "hasBranchLengths": any(length is not None for length in clado_lengths),
        "missingBranchLengthCount": sum(1 for length in clado_lengths if length is None),
        "rooted": G_cla.out_degree(root_cla) <= 2,
    }
    clado_got = {key: clado_summary[key] for key in clado_want}
    clado_ok = clado_got == clado_want
    if not clado_ok:
        divergences.append({"what": "cladogram", "got": clado_got, "wanted": clado_want})

    G_unr, root_unr, tips_unr = parse_newick_to_nx(fixture["input"]["unrootedNewick"])
    unrooted_summary = fixture["output"]["unrooted"]["summary"]
    unrooted_want = {
        "tipCount": len(tips_unr),
        "totalNodes": G_unr.number_of_nodes(),
        "rooted": G_unr.out_degree(root_unr) <= 2,
        "hasBranchLengths": any(d.get("length") is not None for _, _, d in G_unr.edges(data=True)),
        "maxRootDistance": max(nx.shortest_path_length(G_unr, root_unr, t, weight="length") for t in tips_unr),
    }
    unrooted_got = {key: unrooted_summary[key] for key in unrooted_want}
    unrooted_ok = (unrooted_got["maxRootDistance"] is not None
                   and abs(unrooted_got["maxRootDistance"] - unrooted_want["maxRootDistance"]) <= 1e-7
                   and {k: v for k, v in unrooted_got.items() if k != "maxRootDistance"}
                   == {k: v for k, v in unrooted_want.items() if k != "maxRootDistance"})
    if not unrooted_ok:
        divergences.append({"what": "unrooted", "got": unrooted_got, "wanted": unrooted_want})

    report = {
        "check": "77-phylo-tree",
        "fixture": {
            "id": fixture["fixtureId"],
            "sha256": digest,
            "application": fixture["application"],
            "operation": fixture["operation"],
        },
        "release": fixture["operation"]["release"],
        "agrees": not divergences,
        "cases": [
            {"name": "newickDated", "tips": len(want_nwk), "maxAbsError": nwk_err, "agrees": nwk_ok},
            {"name": "auspiceJson", "tips": len(want_aus), "maxAbsError": aus_err,
             "clockSlopePerYear": float(clock.slope), "clockR2": float(clock.rvalue ** 2), "agrees": aus_ok},
            {"name": "cladogram", "tips": len(tips_cla), "readHere": clado_want, "agrees": clado_ok},
            {"name": "unrooted", "tips": len(tips_unr), "readHere": unrooted_want,
             "rootChildren": G_unr.out_degree(root_unr), "agrees": unrooted_ok},
        ],
        "divergences": divergences,
        "environment": {"python": platform.python_version(), "networkx": nx.__version__, "scipy": scipy.__version__},
        "ranAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "notEstablished": [
            "Live parity against R ape::read.tree or Bio.Phylo where those packages are not installed.",
            "Phylogenetic tree inference (out of scope for Fieldwork).",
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
