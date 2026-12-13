"""Check 69: Measure distance's time along the streets, against OSMnx.

Measure distance, along the streets in a network built for driving, gives each route a time: each road at the speed
posted on it, or at its class speed, and 2 s at each traffic signal. Fieldwork's street engine (Graphways, patched)
reads the speeds. OSMnx, by other authors, reads the same roads with its own rules: `add_edge_speeds` and
`add_edge_travel_times`, on a graph built from the same town written as OSM XML.

The rules Fieldwork states, read here as the specification (the fixture's declaredParameters.semantics):

- A driving network keeps a way unless its highway, access-free tags or service exclude it.
- A way is timed at its posted speed where its maxspeed starts with a number above 0 (mph if it says so), otherwise at
  its class speed, or 50 km an hour for a class the table does not list.
- A segment entering a node tagged highway=traffic_signals gains 2 s, in the direction traffic_signals:direction says.
- A segment's length is the WGS84 geodesic between its ends. D2 is the shortest route by length.

How each figure is recomputed:

- Which roads are driven: OSMnx's own drive filter (`_overpass._network_filter_matches('drive', tags)`), and its graph
  for which way each road may be driven (oneway, -1, reversible, roundabout).
- Each road's speed: OSMnx's `add_edge_speeds`, given Fieldwork's class speeds and 50 km an hour as the fallback, so a
  difference is in how a posted speed is read, not in the table.
- Each segment's length: pyproj's WGS84 geodesic (Karney). OSMnx's own length, on a sphere of 6,371,009 m, is recorded.
- Each segment's time: Fieldwork's length at OSMnx's speed, plus the signal delay where Fieldwork's rule puts one.
  OSMnx adds nothing at a signal, so the delay is checked against Fieldwork's own rule.
- Each journey: networkx's shortest path by geodesic length between the junctions Fieldwork joined, on OSMnx's graph
  of the ways Fieldwork kept; and again on OSMnx's own drive graph, recorded.

Each probe road's expectation was fixed before running, from both sides' code (Graphways graph.rs and filters.rs at
bf2184f; OSMnx 2.2.0 routing.py `_clean_maxspeed`, `add_edge_speeds`, and _overpass.py):

- SAME: both rules give the same answer. These must agree.
- DIFFERS: the two rules are written differently. Each is recorded as a finding about the rules, with whether it
  differed here. Not counted for or against Fieldwork.

Criteria, fixed before running: for SAME probes, the same segments in the same directions; each speed within 1e-9
km an hour; for every segment, its length within 1e-9 relative of the WGS84 geodesic; each time within 1e-6 s of
the length at OSMnx's speed plus the delay; a delay on exactly the segments entering a signal in its direction, within
0.01 s of 2 s; each journey the same path, and its length and minutes within 1e-9 relative of the path's own sum.

What this cannot establish: that a speed is right for a road (a class speed is a default, not a measurement); that a
real extract's tags are read as these are; anything about congestion, turns or road surface, which neither side
models; or a real town: this one is made up.

Design record: fieldwork TODO item 1 (0.229), travel time for the DRC story's journeys.
"""
import math
import pathlib
import platform
import sys
import warnings
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

from .fixtures import load_fixture

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "road-times-001.json"
RESULT = HERE.parent / "results" / "check-69-road-times-osmnx.json"

SPEED_TOL, LEN_REL, TIME_TOL, DELAY_TOL, SIGNAL_S = 1e-9, 1e-9, 1e-6, 0.01, 2.0

# Fixed before running. Each probe's name, as the fixture gives it, with what both sides' rules say.
EXPECT = {
    "A class speed, nothing posted": ("SAME", "Both use the class speed, 30."),
    "Posted in km/h": ("SAME", "Both read 50."),
    "Posted in mph": ("SAME", "Both multiply 30 by 1.60934."),
    "Two values with a semicolon": ("DIFFERS", "Graphways reads the leading number, 50; OSMnx's pattern does not match "
                                    "'50;70', so it takes the class speed, 45."),
    "Two lanes with a bar": ("DIFFERS", "Graphways reads the leading number, 60; OSMnx takes the mean of the lanes, 70."),
    "An implicit limit by country": ("DIFFERS", "Graphways takes the class speed, 45; OSMnx reads 'RU:urban' from its "
                                     "table of implicit limits."),
    "No limit": ("SAME", "Neither reads a number from 'none'; both take the class speed, 65."),
    "At walking pace": ("SAME", "Neither reads a number from 'walk'; both take the class speed, 30."),
    "A road of unknown class": ("SAME", "Both have 50 for 'road'."),
    "A class the speed table does not list": ("SAME", "Graphways' other-road speed is 50; OSMnx, with no tagged speed "
                                              "of that class, takes the fallback, given as 50."),
    "A driveway": ("SAME", "Both leave service roads out of a driving network."),
    "Private access": ("DIFFERS", "Graphways keeps access=private; OSMnx's drive filter leaves it out."),
    "A rest area": ("DIFFERS", "Graphways keeps highway=rest_area; OSMnx's drive filter leaves it out."),
    "One way, forward": ("SAME", "Both drive it only along the way."),
    "One way, against the drawing": ("SAME", "Both drive it only against the way."),
    "One way at some hours": ("SAME", "Both drive a reversible way in both directions."),
    "A roundabout": ("SAME", "Both drive a roundabout only along the way."),
    "A decimal comma": ("DIFFERS", "Graphways reads the leading number, 40; OSMnx reads the comma as a decimal point, 40.5."),
    "A living street": ("SAME", "Both have 10."),
    "Posted with its unit": ("SAME", "Both read 50 from '50 km/h'."),
    "No motor vehicles": ("SAME", "Both leave out motor_vehicle=no."),
    "A service area": ("DIFFERS", "Graphways keeps highway=services; OSMnx's drive filter leaves it out."),
    "Posted as zero": ("DIFFERS", "Graphways takes a posted 0 as nothing posted and uses the class speed, 30; OSMnx "
                       "reads 0, so the road takes forever to drive."),
}


def haversine(a, b, r):
    (lon1, lat1), (lon2, lat2) = a, b
    p1, p2 = math.radians(lat1), math.radians(lat2)
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))


def close_rel(a, b, rel):
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-300)


def graph(xml_path, keep_way, params):
    """OSMnx's graph of the town, of the ways `keep_way` keeps, with its speeds and times."""
    import osmnx as ox
    root = ET.parse(xml_path).getroot()
    for w in list(root.findall("way")):
        if not keep_way(int(w.get("id")), {t.get("k"): t.get("v") for t in w.findall("tag")}):
            root.remove(w)
    path = pathlib.Path(xml_path).with_suffix(".kept.osm")
    try:
        ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            G = ox.graph_from_xml(path, bidirectional=False, simplify=False, retain_all=True)
            G = ox.add_edge_speeds(G, hwy_speeds=params["classSpeedsKmh"], fallback=params["otherRoadKmh"])
            G = ox.add_edge_travel_times(G)
    finally:
        path.unlink(missing_ok=True)
    return G


def run(fixture_path: pathlib.Path = FIXTURE) -> dict:
    import networkx as nx
    import osmnx as ox
    from osmnx import _overpass
    from pyproj import Geod

    fixture, digest = load_fixture(fixture_path)
    params, inp, out = fixture["declaredParameters"], fixture["input"], fixture["output"]
    xml_path = pathlib.Path(fixture_path).parent / inp["osmXml"]
    geod = Geod(ellps="WGS84")
    at = {n["id"]: (n["lon"], n["lat"]) for n in inp["nodes"]}
    tags_of = {n["id"]: n["tags"] for n in inp["nodes"]}
    way_by_name = {w["name"]: w for w in inp["ways"]}
    if set(way_by_name) != set(EXPECT):
        raise ValueError(f"the fixture's probes are not this check's: {sorted(set(way_by_name) ^ set(EXPECT))}")

    fw_kept = {s["way"] for s in out["segments"]}
    drive = graph(xml_path, lambda wid, tags: _overpass._network_filter_matches("drive", tags), params)
    same_ways = graph(xml_path, lambda wid, tags: any(w["id"] == wid and w["name"] in fw_kept for w in inp["ways"]), params)

    def osmnx_edges(G, way_id):
        return {(u, v): d for u, v, d in G.edges(data=True) if d["osmid"] == way_id}

    # A SIGNAL'S DELAY, by Fieldwork's rule: a segment entering a signal node, along the way or against it as its
    # direction tag says (no tag: both). Fieldwork's own reading, recomputed here from the tags.
    def delay_expected(seg):
        t = tags_of.get(seg["to"], {})
        if t.get("highway") != "traffic_signals":
            return False
        d = t.get("traffic_signals:direction")
        if d not in ("forward", "backward"):
            return True
        refs = way_by_name[seg["way"]]["refs"]
        forward = any(refs[i - 1] == seg["from"] and refs[i] == seg["to"] for i in range(1, len(refs)))
        return forward == (d == "forward")

    probes, findings, segment_figures = [], [], []
    for name, (kind, why) in EXPECT.items():
        w = way_by_name[name]
        fw = [s for s in out["segments"] if s["way"] == name]
        ref = osmnx_edges(drive, w["id"])
        fw_dirs = sorted((s["from"], s["to"]) for s in fw)
        ref_dirs = sorted(ref)
        figures = [{"what": "segments driven, from and to", "fieldwork": fw_dirs, "reference": ref_dirs,
                    "agrees": fw_dirs == ref_dirs}]
        ref_speeds = sorted({d["speed_kph"] for d in ref.values()})
        fw_speeds = []
        for s in fw:
            delay = SIGNAL_S if delay_expected(s) else 0.0
            fw_speeds.append(s["lengthM"] / (s["driveS"] - delay) * 3.6)
        fw_speeds = sorted({round(v, 9) for v in fw_speeds})
        figures.append({"what": "speed, km an hour", "fieldwork": fw_speeds, "reference": [round(v, 9) for v in ref_speeds],
                        "agrees": len(fw_speeds) == len(ref_speeds)
                        and all(abs(a - b) <= SPEED_TOL for a, b in zip(fw_speeds, ref_speeds))})
        differs = not all(f["agrees"] for f in figures)
        entry = {"probe": name, "tags": w["tags"], "expected": kind, "rules": why, "figures": figures}
        if kind == "SAME":
            entry["agrees"] = not differs
            probes.append(entry)
        else:
            entry["differs"] = differs
            findings.append(entry)

    # EVERY SEGMENT FIELDWORK GIVES: its length against the WGS84 geodesic, and its time against its length at OSMnx's
    # speed for that way (from the graph of the ways Fieldwork kept) plus the delay where its rule puts one.
    worst_len, worst_time, delays = 0.0, 0.0, []
    for s in out["segments"]:
        (lon1, lat1), (lon2, lat2) = at[s["from"]], at[s["to"]]
        geo = geod.inv(lon1, lat1, lon2, lat2)[2]
        osmnx_len = haversine(at[s["from"]], at[s["to"]], 6_371_009)
        way_id = way_by_name[s["way"]]["id"]
        d = same_ways.get_edge_data(s["from"], s["to"])
        d = next((e for e in (d or {}).values() if e["osmid"] == way_id), None)
        expected = delay_expected(s)
        speed = d["speed_kph"] if d else None
        free = s["lengthM"] * 3.6 / speed if speed else None
        observed_delay = s["driveS"] - free if free is not None and math.isfinite(free) else None
        len_ok = close_rel(s["lengthM"], geo, LEN_REL)
        worst_len = max(worst_len, abs(s["lengthM"] - geo) / geo)
        row = {"from": s["from"], "to": s["to"], "way": s["way"], "lengthM": s["lengthM"], "geodesicM": geo,
               "osmnxLengthM": osmnx_len, "lengthAgrees": len_ok, "driveS": s["driveS"], "osmnxSpeedKph": speed,
               "signalExpected": expected}
        if EXPECT[s["way"]][0] == "SAME" and observed_delay is not None:
            want = SIGNAL_S if expected else 0.0
            row["delayS"] = observed_delay
            row["timeAgrees"] = abs(observed_delay - want) <= TIME_TOL
            worst_time = max(worst_time, abs(observed_delay - want))
            if expected:
                delays.append({"from": s["from"], "to": s["to"], "delayS": observed_delay})
        segment_figures.append(row)
    signal_ok = all(abs(x["delayS"] - SIGNAL_S) <= DELAY_TOL for x in delays) and bool(delays)
    no_spurious = all(abs(r["delayS"]) <= TIME_TOL for r in segment_figures if "delayS" in r and not r["signalExpected"])

    # THE JOURNEYS: the path by geodesic length between the junctions Fieldwork joined, on the ways Fieldwork kept and
    # on OSMnx's own drive network.
    def geodesic_weight(G):
        for u, v, k, d in G.edges(keys=True, data=True):
            (lon1, lat1), (lon2, lat2) = at[u], at[v]
            d["geodesic"] = geod.inv(lon1, lat1, lon2, lat2)[2]
        return G
    geodesic_weight(same_ways), geodesic_weight(drive)
    fw_seg = {(s["from"], s["to"]): s for s in out["segments"]}
    journeys = []
    for j in out["journeys"]:
        path = j["path"]
        a, b = path[0], path[-1]
        ref_path = nx.shortest_path(same_ways, a, b, weight="geodesic")
        sum_len = sum(fw_seg[(u, v)]["lengthM"] for u, v in zip(ref_path, ref_path[1:]))
        sum_s = sum(fw_seg[(u, v)]["driveS"] for u, v in zip(ref_path, ref_path[1:]))
        try:
            own = nx.shortest_path(drive, a, b, weight="geodesic")
            own_len = sum(min(e["geodesic"] for e in drive[u][v].values()) for u, v in zip(own, own[1:]))
            own_min = sum(min(e["travel_time"] for e in drive[u][v].values()) for u, v in zip(own, own[1:])) / 60
            if not math.isfinite(own_min):
                own_min = "infinite: the path crosses a road OSMnx reads as posted 0"
        except (nx.NetworkXNoPath, nx.NodeNotFound) as e:
            own, own_len, own_min = None, None, f"no route: {type(e).__name__}"
        journeys.append({
            "name": j["name"], "joined": [a, b], "fieldworkPath": path, "referencePath": ref_path,
            "d2": j["d2"], "pathLengthM": sum_len, "d2Minutes": j["d2Minutes"], "pathMinutes": sum_s / 60,
            "agrees": path == ref_path and close_rel(j["d2"], sum_len, LEN_REL) and close_rel(j["d2Minutes"], sum_s / 60, LEN_REL),
            "onOsmnxDriveNetwork": {"path": own, "lengthM": own_len, "minutes": own_min,
                                    "samePath": own == path},
        })

    signals = {"note": "OSMnx adds nothing at a traffic signal; Fieldwork's rule, 2 s each, is checked on its own "
                       "segments: the seconds beyond the segment's length at OSMnx's speed.",
               "segments": delays, "within": DELAY_TOL, "agrees": signal_ok and no_spurious,
               "noDelayElsewhere": no_spurious}
    agrees = (all(p["agrees"] for p in probes) and all(r["lengthAgrees"] for r in segment_figures)
              and all(r.get("timeAgrees", True) for r in segment_figures) and signals["agrees"]
              and all(j["agrees"] for j in journeys))
    return {
        "check": "69-road-times-osmnx",
        "ranAt": datetime.now(timezone.utc).isoformat(),
        "environment": {"runtime": f"{platform.python_implementation()} {platform.python_version()} on {platform.system()} {platform.machine()}",
                        "isPyodide": sys.platform == "emscripten", "osmnx": ox.__version__, "networkx": nx.__version__},
        "fixture": {"id": fixture["fixtureId"], "sha256": digest, "application": fixture["application"],
                    "operation": fixture["operation"]},
        "criterion": {"probes": f"SAME probes: the same segments and directions, each speed within {SPEED_TOL} km/h",
                      "segments": f"length within {LEN_REL} relative of the WGS84 geodesic; time within {TIME_TOL} s of "
                                  "the length at OSMnx's speed plus the delay",
                      "signals": f"a delay on exactly the segments entering a signal in its direction, within {DELAY_TOL} s of 2 s",
                      "journeys": f"the same path; D2 and its minutes within {LEN_REL} relative of the path's sums",
                      "DIFFERS": "recorded as findings about the two rules, not counted"},
        "probes": probes,
        "ruleFindings": findings,
        "segments": {"count": len(segment_figures), "worstLengthRelative": worst_len, "worstTimeS": worst_time,
                     "osmnxSphereNote": "OSMnx's own lengths are great circles on a 6,371,009 m sphere; recorded per segment, not compared.",
                     "rows": segment_figures},
        "signals": signals,
        "journeys": journeys,
        "notEstablished": [
            "That a speed is right for a road: a class speed is a default, not a measurement.",
            "That a real extract's tags are read as these are: this town is made up, and real maxspeed values are more varied.",
            "Congestion, turns, road surface or time of day: neither side models them.",
            "That 2 s is the right delay at a signal: it is Fieldwork's stated rule, and OSMnx has none to compare.",
            "The route on OSMnx's own network, where the two keep different roads, is recorded, not compared.",
        ],
        "agrees": agrees,
    }


if __name__ == "__main__":
    import json
    report = run()
    RESULT.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("AGREES" if report["agrees"] else "DIVERGES")
    for p in report["probes"]:
        print(f"  {p['probe']:45} {'agrees' if p['agrees'] else 'DIVERGES'}")
        for f in p["figures"]:
            if not f["agrees"]:
                print("    ", f)
    for f in report["ruleFindings"]:
        print(f"  rule: {f['probe']:39} {'differs' if f['differs'] else 'SAME in both'}")
    s = report["segments"]
    print(f"  segments {s['count']}: worst length {s['worstLengthRelative']:.2e} relative, worst time {s['worstTimeS']:.2e} s;"
          f" lengths {'all agree' if all(r['lengthAgrees'] for r in s['rows']) else 'DIVERGE'};"
          f" times {'all agree' if all(r.get('timeAgrees', True) for r in s['rows']) else 'DIVERGE'}")
    print(f"  signals: {'agree' if report['signals']['agrees'] else 'DIVERGE'}", report["signals"]["segments"])
    for j in report["journeys"]:
        o = j["onOsmnxDriveNetwork"]
        print(f"  journey {j['name']:45} {'agrees' if j['agrees'] else 'DIVERGES'}; on OSMnx's own network: "
              f"{'same path' if o['samePath'] else o['path']}, {o['minutes']}")
