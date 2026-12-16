"""Check 73: Snow's deaths at each address, overall and by the nearest pump on foot, against networkx, pyproj, numpy and R.

Fieldwork's "Where were the deaths?" (Snow, Soho 1854) describes the deaths at each of the 250 addresses twice: overall,
and grouped by each address's nearest pump along the streets. The fixture holds the addresses, the pumps and the street
network as the workflow reads them, each address's nearest pump and its three legs as Fieldwork found them, and the two
tables Descriptive statistics made.

**Independent.** Everything is recomputed here from the fixture's input, by the rules the fixture states, read as the
specification and not as Fieldwork's code:

- Each junction nearest an address, or a pump: the least WGS84 geodesic (pyproj's Geod, Karney) to any junction.
- D2: networkx's Dijkstra over the streets' stated lengths, each street in the direction the network lists it; where a
  pair of junctions is listed twice, the shorter.
- The nearest pump: the least D1 + D2 + D3.
- The two tables: check 72's numpy and R, on records made from the assignment found here, not from Fieldwork's. Since
  Descriptive statistics 0.2.0 that includes the mode and the values tied as mode. The deaths at an address have a mode
  of 1; the distance to the nearest pump has none at all, every address being a different walk, so the rule that leaves
  both empty where nothing repeats is exercised here.

So the tables are checked end to end: a different pump for an address would show as a different count.

**What it does not establish.**

- That the streets are Soho's in 1854: the network is a present-day OpenStreetMap graph, as its provenance says.
- That an address's nearest pump is the one anyone there drank from.
- A house's risk: every address in the file has at least one death, so the tables describe stricken houses.
- Fieldwork's junction search in another place: it finds the nearest junction in a sinusoidal projection, here by
  geodesic; across Soho the two agree to well under a metre, which a larger network would test.
"""
import json
import pathlib
import platform
import sys
from datetime import datetime, timezone

import networkx as nx
import numpy as np
from pyproj import Geod

from .check_72_descriptive_hagelloch import expected, r_opinion, same
from .fixtures import load_fixture

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "descriptive-snow-001.json"
RESULT = HERE.parent / "results" / "check-73-descriptive-snow.json"
GEOD = Geod(ellps="WGS84")
CLOSE_M = 5.0


def graph_of(network):
    g = nx.DiGraph()
    for e in network["edges"]:
        if g.has_edge(e["from"], e["to"]) and g[e["from"]][e["to"]]["w"] <= e["lengthM"]:
            continue
        g.add_edge(e["from"], e["to"], w=e["lengthM"])
    return g


def nearest_on_foot(fixture):
    network = fixture["input"]["network"]
    g = graph_of(network)
    junctions = [(n["id"], n["coordinates"]) for n in network["nodes"] if n["id"] in g]
    ids = [j for j, _ in junctions]
    xy = np.array([c for _, c in junctions], float)

    def snap(c):
        _, _, metres = GEOD.inv(np.full(len(xy), c[0]), np.full(len(xy), c[1]), xy[:, 0], xy[:, 1])
        k = int(np.argmin(metres))
        return ids[k], float(metres[k])

    pumps = [(p["name"], *snap(p["coordinates"])) for p in fixture["input"]["pumps"]]
    back = g.reverse(copy=False)
    to_pump = {name: nx.single_source_dijkstra_path_length(back, j, weight="w") for name, j, _ in pumps}
    out = {}
    for a in fixture["input"]["addresses"]:
        j, d1 = snap(a["coordinates"])
        totals = sorted((d1 + to_pump[name][j] + d3, name, d1, to_pump[name][j], d3)
                        for name, _, d3 in pumps if j in to_pump[name])
        best = totals[0]
        out[a["name"]] = {"pump": best[1], "distance": best[0], "d1": best[2], "d2": best[3], "d3": best[4],
                          "secondWithinM": (totals[1][0] - best[0]) if len(totals) > 1 else None}
    return out


def compare_step(records, request, made):
    columns, by = request["settings"]["columns"], request["settings"]["by"]
    group_by = by or "_overall"
    want = expected(records, columns, group_by)
    if not by:
        want = {k: v for k, v in want.items() if k[3] == "All"}
    key = (lambda r: (r["key"]["column"], r["key"]["kind"], r["key"]["value"], r["key"][by], r["key"]["statistic"])) if by \
        else (lambda r: (r["key"]["column"], r["key"]["kind"], r["key"]["value"], "All", r["key"]["statistic"]))
    got = {key(r): r["value"] for r in made["table"]["rows"]}
    missing, extra = sorted(set(want) - set(got)), sorted(set(got) - set(want))
    wrong = [{"row": list(k), "fieldwork": got[k], "here": want[k]} for k in want if k in got and not same(got[k], want[k])]
    r = r_opinion(records, columns, group_by)
    entry = {"id": request["id"], "by": by, "rows": len(got), "missing": [list(k) for k in missing],
             "extra": [list(k) for k in extra], "wrong": wrong, "r": {"status": r["status"]}}
    if r["status"] == "answered":
        rows = {k: v for k, v in r["rows"].items() if by or k[3] == "All"}
        compared = [k for k in rows if k in got]
        entry["r"].update({"compared": len(compared),
                           "wrong": [{"row": list(k), "fieldwork": got[k], "r": rows[k]} for k in compared if not same(got[k], rows[k])],
                           "notInFieldwork": [list(k) for k in rows if k not in got]})
    elif "reason" in r:
        entry["r"]["reason"] = r["reason"]
    entry["agrees"] = not missing and not extra and not wrong and r["status"] != "failed" and \
        (r["status"] != "answered" or (not entry["r"]["wrong"] and not entry["r"]["notInFieldwork"]))
    return entry


def run(fixture_path=FIXTURE):
    fixture, digest = load_fixture(fixture_path)
    here = nearest_on_foot(fixture)
    theirs = {r["name"]: r for r in fixture["output"]["nearest"]}
    other_pump = [{"address": name, "fieldwork": theirs.get(name, {}).get("pump"), "here": h["pump"]}
                  for name, h in here.items() if theirs.get(name, {}).get("pump") != h["pump"]]
    legs = {leg: max(abs(theirs[n][leg] - h[leg]) for n, h in here.items() if n in theirs) for leg in ("d1", "d2", "d3", "distance")}
    close_calls = sorted(n for n, h in here.items() if h["secondWithinM"] is not None and h["secondWithinM"] < CLOSE_M)
    assignment = {"addresses": len(here), "otherPump": other_pump, "largestDifferenceM": legs,
                  "closeCalls": {"withinM": CLOSE_M, "addresses": close_calls,
                                 "samePump": all(theirs[n]["pump"] == here[n]["pump"] for n in close_calls)},
                  "agrees": not other_pump and all(v <= 1e-6 for v in legs.values())}
    records = [{"DEATHS": a["DEATHS"], "point_DEATHS": a["DEATHS"], "distance": here[a["name"]]["distance"],
                "nearest_name": here[a["name"]]["pump"], "_overall": "all"} for a in fixture["input"]["addresses"]]
    steps = [compare_step(records, request, made) for request, made in zip(fixture["input"]["steps"], fixture["output"]["steps"])]
    report = {"check": "73-descriptive-snow", "fixture": {"id": fixture["fixtureId"], "sha256": digest, "application": fixture["application"],
                          "operation": fixture["operation"]},
              "release": fixture["operation"]["release"],
              "agrees": assignment["agrees"] and all(s["agrees"] for s in steps),
              "assignment": assignment, "steps": steps,
              "environment": {"python": platform.python_version(), "numpy": np.__version__, "networkx": nx.__version__},
              "ranAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "notEstablished": ["That the streets are Soho's in 1854: the network is a present-day OpenStreetMap graph.",
                                 "A tie for the mode: neither column here has two values level at the top.",
                                 "That an address's nearest pump is the one anyone there drank from.",
                                 "A house's risk: every address in the file has at least one death.",
                                 "Fieldwork's sinusoidal junction search on a network larger than Soho's."]}
    if sys.platform != "emscripten":
        RESULT.parent.mkdir(parents=True, exist_ok=True)
        RESULT.write_text(json.dumps(report, indent=1) + "\n")
    return report


if __name__ == "__main__":
    rep = run()
    print("agrees:", rep["agrees"])
    a = rep["assignment"]
    print("  assignment:", a["addresses"], "addresses;", len(a["otherPump"]), "to another pump; largest difference",
          a["largestDifferenceM"], "; close calls", len(a["closeCalls"]["addresses"]), "same pump", a["closeCalls"]["samePump"])
    for s in rep["steps"]:
        print(" ", s["id"], s["rows"], "rows; agrees", s["agrees"], "; R:", {k: v for k, v in s["r"].items() if k != "wrong"})
