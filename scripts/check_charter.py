#!/usr/bin/env python3
"""The lab's charter, checked rather than written down.

Run from the repository root:

    python scripts/check_charter.py          # report and fail on a violation
    python scripts/check_charter.py --list   # report, never fail (for reading)

README's "The rules that make it worth running" has held the lab's charter since it was written. Every rule in it was
prose, and prose does not fail a build. On 2026-12-19 nine checks were found to have been calling R for weeks --
against a rule the README states in its third line and `check_65_pool_binomial_normal.py` stated outright -- and nothing had
noticed, because nothing was looking. Fieldwork enforces its own rules with about ten validators; this repository had
one check, `run_notebooks.py`, and it verifies only that notebooks execute and that `agrees` matches what was
recorded. This script is the missing half.

It does not check every rule, and says which it cannot. On 2026-12-19 the three rules first left to review were each
taken apart to see what a machine could decide. Two could be, wholly or in their important half: a library both
sides compute with is now declared with its cost or fails (shared_modules), and a disagreement that turns to
agreement in the same change that moved its tolerance fails (disagreements_stand). The third -- that a check
recomputes from `declaredParameters` and `input` *only* -- cannot, for reasons its function records, and only the
door it guards is checked (fixtures_declare_sections). Each rule says which README bullet it is, and each prints
where it is blind.

**Known gaps are listed, dated and named, never allowed quietly.** A gap on the list is reported on every run and does
not fail the build; anything *not* on the list fails. So an existing shortfall stays visible and a new one stops the
build, which is the whole point -- the failure mode being fixed is a violation that looked exactly like conformance.
Clearing a gap means deleting its entry, not editing the rule.
"""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHECKS = ROOT / "content" / "checks"
CONTENT = ROOT / "content"

# EVERY GAP IS DATED, REASONED AND OWNED. A check named here is one the rule does not yet hold for, with what it would
# take to clear it. Nothing else is exempt. Do not add an entry to make a build green: an entry is a debt on the
# record, and a reviewer reads this list.
KNOWN_GAPS = {
    "fixtures-verified": {
        "check_23_rulesets.py": (
            "2026-12-19: reads ruleset-outreach-criteria-001, ruleset-access-review-001 and "
            "ruleset-nb06-evidence-001 with json.loads(read_text()) and takes no digest at all. Their fixtures "
            "declare integrity.algorithm 'sha-256', the name this lab superseded on 2026-10-11, so load_fixture "
            "rejects them. Clearing it needs the three re-exported from Fieldwork under sha256-canonical-json."
        ),
        "check_27_rate_ratio.py": (
            "2026-12-19: takes sha256 over the file's bytes and only records it, never comparing it -- and "
            "checks/fixtures.py documents why a byte digest cannot work here (JupyterLite re-serialises a .json, so "
            "2,724 bytes on disk arrive as 1,926). rate-ratio-snow-001 declares no integrity field at all. Clearing "
            "it needs that fixture re-exported from Fieldwork."
        ),
    },
    "fixtures-declare-sections": {
        "rate-ratio-snow-001.json": (
            "2026-12-19: a fixture from before the schema -- 'id' where every other fixture says fixtureId, and no "
            "schema, declaredParameters or integrity at all. The same debt as check_27's entry under "
            "fixtures-verified, and cleared by the same re-export from Fieldwork."
        ),
    },
    "criterion-before-comparison": {
        "70-diagnostic-accuracy-vs-scipy-and-statsmodels.ipynb":
            "2026-12-19: states its criteria in the check module's docstring but not in the notebook before the "
            "comparison cell, so a reader of the published notebook is shown a result before a tolerance.",
        "71-sample-size-vs-scipy-and-statsmodels.ipynb": "2026-12-19: as 70.",
        "72-descriptive-statistics-vs-numpy.ipynb": "2026-12-19: as 70.",
        "73-snow-deaths-by-pump-on-foot-vs-networkx-and-numpy.ipynb": "2026-12-19: as 70.",
        "74-web-mercator-vs-rasterio.ipynb": "2026-12-19: as 70.",
    },
}

# ANOTHER LANGUAGE'S RUNTIME, BY NAME. The rule is not "never leave the process": check_49_mers runs `git show` as a
# local fast path for example data, falls back to GitHub (and to pyodide.http in the browser, so a reader does get the
# data), and verifies the pinned digest either way. Nothing is computed outside Python there. What the charter forbids
# is another language computing an answer, and that is what these names are.
SPAWNS = {"subprocess.run", "subprocess.call", "subprocess.check_call", "subprocess.check_output",
          "subprocess.Popen", "subprocess.getoutput", "subprocess.getstatusoutput", "os.system", "os.popen",
          "os.execv", "os.execvp", "os.execl", "os.execlp", "os.spawnv", "os.spawnvp", "os.spawnl", "os.spawnlp",
          "os.posix_spawn", "os.posix_spawnp", "shutil.which"}
LANGUAGE_RUNTIMES = {"rscript", "r", "node", "nodejs", "deno", "bun", "julia", "perl", "ruby", "php", "scala",
                     "stata", "matlab", "octave", "sas", "java", "dotnet", "osascript"}
FOREIGN_SUFFIXES = {".r", ".R", ".js", ".mjs", ".ts", ".rb", ".pl", ".jl", ".do", ".sas", ".m"}

# WHAT EACH PIN WRAPS. The charter's third bullet says neither side shares a numerical module, and until 2026-12-19
# that was prose -- which is how the lab came to pin h3 4.5.0 against Fieldwork's h3-js 4.5.0, two bindings of one C
# library at one version, with the consequence stated four times in check_21_hex.py and nowhere a build could see it.
# Every pin in requirements-checks.txt must appear here saying what it computes with. None means it brings its own
# numerics (its own C, Fortran or Rust, written by its own authors) and shares no library with another entry.
UPSTREAMS = {
    "pyproj": "PROJ", "rasterio": "GDAL", "shapely": "GEOS", "geopandas": "GEOS", "libpysal": "GEOS",
    "h3": "h3lib", "h5py": "libhdf5", "opencv-python-headless": "OpenCV", "duckdb": "DuckDB",
    "rapidfuzz": "rapidfuzz-cpp", "jellyfish": None, "numpy": None, "scipy": None, "pandas": None,
    "networkx": None, "statsmodels": None, "patsy": None, "esda": None, "scikit-image": None,
    "segno": None, "osmnx": None, "biopython": None, "nbclient": None, "ipykernel": None, "lifelines": None,
    # Check 89: svy's estimators are its own, in Python over its own Rust core (svy_rs), with scipy's quantiles;
    # polars is the frame it reads. Neither shares a library with Fieldwork's kernel, which is its own Rust over libm.
    "svy": None, "polars": None,
    # Check 91: epiweeks counts its weeks in pure Python over the standard library's datetime; Fieldwork counts its own
    # in TypeScript over Date. No library is shared.
    "epiweeks": None,
}

# THE OTHER SIDE, DECLARED AND DATED. The lab's CI checks out the lab alone, so Fieldwork's dependencies cannot be
# read here; they are copied in and dated instead. THIS LIST GOES STALE SILENTLY -- it is the weak joint in this rule,
# and re-reading Fieldwork's package.json and kernel/Cargo.toml belongs in whatever moves FIELDWORK_DEPENDENCIES_ASOF.
FIELDWORK_DEPENDENCIES_ASOF = "2026-12-19"
FIELDWORK_UPSTREAMS = {
    "h3-js": "h3lib", "h5wasm": "libhdf5", "sql.js": "SQLite", "@turf/jsts": "JTS", "proj4": "proj4js",
    "@turf/area": None, "@turf/buffer": None, "@turf/boolean-point-in-polygon": None, "hyparquet": None,
    "qrcode-generator": None, "terrio-js": None, "cytoscape": None, "vega": None, "vega-lite": None,
    "libm": None, "i_overlay": None,
}

# A SHARED LIBRARY IS DECLARED, NOT DENIED. Each entry says what the check can no longer establish because of it. An
# intersection NOT listed here fails the build; clearing one means removing the dependency, not editing this text.
SHARED_UPSTREAMS = {
    "h3lib": (
        "2026-12-19: the lab's h3 and Fieldwork's h3-js are two bindings of the same C library, both at 4.5.0, so "
        "check 21 cannot establish that H3 indexing is right -- only that Fieldwork calls it correctly, orders the "
        "result as it says, and applies its own sparse-cell rule, which is the part that is Fieldwork's alone. The "
        "check says so in its docstring, its recorded note and its 'what this cannot establish'."
    ),
    "libhdf5": (
        "2026-12-19: the lab's h5py and Fieldwork's h5wasm are two readers over the same C library, so a defect in "
        "libhdf5 itself would be shared and check 35 would not see it. The check says so."
    ),
}

# KINSHIP THAT IS NOT SHARING, judged once and written down so it is not re-judged by whoever reads the table next.
LINEAGE_NOTES = (
    "GEOS and JTS are kin -- GEOS began as a C++ port of the Java Topology Suite -- so shapely and @turf/jsts share "
    "algorithms and a lineage, but not a codebase: the two have been maintained apart for two decades by different "
    "authors, and a defect in one does not travel. PROJ and proj4js are further apart still: proj4js is an "
    "independent reimplementation, not a binding, though both read the same EPSG parameter tables, so a wrong "
    "parameter WOULD be shared while a wrong transformation would not. Both pairs are counted independent here."
)

# WHAT A FIXTURE MAY CARRY. The charter's fourth bullet -- recompute from declaredParameters and input only -- cannot
# be decided by reading a check (see the module docstring), but the door it guards can be: a fixture carries declared
# sections and nothing else, so there is no undeclared channel for a second answer to arrive through. Each section
# says which side it is on, because that is the whole distinction: params and input are recomputed FROM, output and
# the claims beside it are only ever compared WITH.
FIXTURE_SECTIONS = {
    "schema": "which fixture schema this is", "fixtureId": "its name", "exportedAt": "when Fieldwork wrote it",
    "application": "which application exported it", "operation": "which widget or operation ran",
    "declaredParameters": "RECOMPUTE FROM: the settings Fieldwork declares it ran with",
    "input": "RECOMPUTE FROM: the data it ran on",
    "output": "COMPARE WITH: what Fieldwork produced, never an input to the recomputation",
    "selfReported": "COMPARE WITH: Fieldwork's own count of what it did -- a claim to be checked, never taken",
    "series": "BOTH, and named apart: each series' counts and periods are recomputed FROM; its runs carry what "
              "Fieldwork produced for each setting and are only compared WITH",
    "replay": "RECOMPUTE FROM: how the run was configured, in words, where parameters alone do not say",
    "assets": "the data files it points at, by digest", "integrity": "its own digest",
    "source": "where the data came from", "note": "a note to the reader",
    "alsoExercises": "which other widgets this run passes through, for the parity ledger",
    "boundaryProvenance": "where a boundary came from and who modified it",
}


class Result:
    def __init__(self) -> None:
        self.rules: list[tuple[str, str, list[str], list[str]]] = []
        self.notes: list[str] = []

    def rule(self, key: str, bullet: str, violations: list[str], gaps: dict | None = None,
             label: str = "known gap") -> None:
        """Record a rule's outcome, splitting its findings into live violations and listed ones.

        Listed is KNOWN_GAPS by default: a debt, dated. A rule may pass its own list instead -- shared-modules does,
        because a library both sides declare is not a debt but a stated limit, and is labelled so."""
        gaps = KNOWN_GAPS.get(key, {}) if gaps is None else gaps
        live = [v for v in violations if v.split(":")[0].strip() not in gaps]
        listed = [v for v in violations if v.split(":")[0].strip() in gaps]
        # A LISTED ITEM THAT NO LONGER OCCURS FAILS TOO. Left in place it is an exemption waiting: were the thing to
        # come back, it would pass without anyone having decided that it may. Clearing a gap means deleting its entry.
        found = {v.split(":")[0].strip() for v in violations}
        live += [f"{name}: listed, but no longer found -- delete its entry" for name in gaps if name not in found]
        self.rules.append((key, bullet, live, listed, gaps, label))

    @property
    def failed(self) -> bool:
        return any(live for _, _, live, *_ in self.rules)


def check_modules() -> list[Path]:
    return sorted(p for p in CHECKS.glob("check_*.py"))


def python_only(result: Result) -> None:
    """README: the lab recomputes Fieldwork's results in Python (line 3), and 'Neither side shares a numerical module'.

    THE RULE THE DRIFT BROKE. Another language in content/checks/ cannot run in the browser kernel this lab publishes
    to, so its answer is invisible to every reader of the published site -- which is how nine R arms sat unnoticed for
    weeks, each returning the same "not available" that a correctly skipped check returns.

    What is forbidden is another language computing an answer: a foreign source file in content/checks/, or a call
    naming another language's runtime. Reading bytes through a subprocess is not that, and is reported below rather
    than failed on.
    """
    found, noted = [], []
    for path in sorted(CHECKS.rglob("*")):
        if path.is_dir() or "__pycache__" in path.parts:
            continue
        if path.suffix in FOREIGN_SUFFIXES:
            found.append(f"{path.relative_to(ROOT)}: a {path.suffix} source file in content/checks/")
    # EVERY PYTHON FILE UNDER content/checks/, not only check_*.py (Gemini, PR #19): a helper module is imported by
    # the checks and runs in them, so a runtime it spawns computes their answer as surely as one spawned in a check.
    for path in sorted(p for p in CHECKS.rglob("*.py") if "__pycache__" not in p.parts):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError as error:
            found.append(f"{path.name}: will not parse ({error})")
            continue
        # ARGV[0] OF A SPAWNING CALL, AND NOTHING ELSE. Walking every string inside every call flagged
        # open(path, "r") and a graph's "node" key: thirteen false alarms across four checks. What spawns a program
        # is a known, short list of functions, and what it spawns is the first thing handed to it.
        # NAMES AS IMPORTED (Gemini, PR #19): `import subprocess as sp` and `from subprocess import run` are the same
        # functions under other names, so each local name is read back to the module and function it stands for.
        aliases = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    aliases[a.asname or a.name] = a.name
            elif isinstance(node, ast.ImportFrom) and node.module:
                for a in node.names:
                    aliases[a.asname or a.name] = f"{node.module}.{a.name}"
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                name = f"{aliases.get(func.value.id, func.value.id)}.{func.attr}"
            elif isinstance(func, ast.Name):
                name = aliases.get(func.id, func.id)
            else:
                continue
            if name not in SPAWNS:
                continue
            # WHAT IS SPAWNED: the first argument, or `args=` where there is none.
            given = node.args[0] if node.args else next((k.value for k in node.keywords if k.arg == "args"), None)
            if given is None:
                continue
            if isinstance(given, (ast.List, ast.Tuple)) and given.elts:
                given = given.elts[0]
            if isinstance(given, ast.Constant) and isinstance(given.value, str):
                # A COMMAND STRING IS READ WORD BY WORD (Gemini, PR #19): os.system, os.popen, getoutput and
                # shell=True take a whole command line, "Rscript /tmp/foo.R" or "cd x && Rscript foo.R", whose
                # basename had been read as "foo.r". Each word's own basename is compared, so a runtime anywhere in
                # the line is found.
                words = [w.split("/")[-1].split("\\")[-1].lower().removesuffix(".exe")
                         for w in re.split(r"[\s;&|()]+", given.value) if w]
                if any(w in LANGUAGE_RUNTIMES for w in words):
                    found.append(f"{path.name}: {name} spawns {given.value!r}, another language's runtime")
            elif not isinstance(given, ast.Constant):
                found.append(f"{path.name}: {name} spawns a program this script cannot read from the source; "
                             f"write what it spawns as a string literal, so this rule can read it")
        if re.search(r"\bsubprocess\b", path.read_text(encoding="utf-8")):
            noted.append(path.name)
    result.rule("python-only", "the lab recomputes in Python; no other language computes an answer", found)
    if noted:
        result.notes.append("subprocess is used by " + ", ".join(sorted(noted))
                            + " -- allowed for reading bytes, never for computing. Each must keep a path that works "
                              "in the browser kernel, or its limb is invisible to a reader of the published site.")


def no_fieldwork_code(result: Result) -> None:
    """README: 'The lab does not import or re-execute Fieldwork's JavaScript.'"""
    found = []
    for path in sorted(CONTENT.rglob("*")):
        if path.is_dir() or "__pycache__" in path.parts or ".ipynb_checkpoints" in path.parts:
            continue
        if path.suffix in {".js", ".mjs", ".ts"}:
            found.append(f"{path.relative_to(ROOT)}: Fieldwork's language, under content/")
    # READ THE IMPORTS, NOT THE PROSE. A regex over the text flagged three checks whose docstrings carry
    # "Design record: fieldwork/docs/..." -- the word "from" earlier in a sentence was enough. Only an import
    # statement counts, so the tree is parsed.
    for path in check_modules():
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for name in names:
                if "fieldwork" in name.lower():
                    found.append(f"{path.name}: imports {name}")
    result.rule("no-fieldwork-code", "no Fieldwork code is imported or re-executed here", found)


def fixtures_verified(result: Result) -> None:
    """README: 'Every fixture is identified by SHA-256 and verified before comparison.'

    Verified means load_fixture, which takes the digest over the canonical form the fixture declares and raises where
    it differs. A digest computed and written into the result, without being compared with anything, is a recorded
    number and not a verification -- two checks were doing exactly that until 2026-12-19.
    """
    found = []
    # IS IT CALLED, NOT IS IT MENTIONED. Asking whether the text holds "load_fixture" is satisfied by an unused
    # import: a planted fault that swapped the call for json.loads and left `from .fixtures import load_fixture`
    # in place went straight past this rule. The tree says what is called.
    for path in check_modules():
        text = path.read_text(encoding="utf-8")
        if not re.search(r'fixtures["\']?\s*[/)]|FIXTURE', text):
            continue
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        called = any(isinstance(n, ast.Call)
                     and (getattr(n.func, "id", None) == "load_fixture"
                          or getattr(n.func, "attr", None) == "load_fixture")
                     for n in ast.walk(tree))
        if not called:
            found.append(f"{path.name}: reads a fixture without calling load_fixture, so nothing verifies it")
    result.rule("fixtures-verified", "every fixture is verified by its declared digest before comparison", found)


def criterion_before_comparison(result: Result) -> None:
    """README: 'The tolerance is stated in the notebook before the comparison runs.'

    In the NOTEBOOK, which is what a reader opens -- not in the check module's docstring, and not in the recorded
    result. A reader shown a verdict before a tolerance has been told what to conclude, not given the means to.
    """
    found = []
    for path in sorted(CONTENT.glob("*.ipynb")):
        try:
            cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        except (json.JSONDecodeError, KeyError) as error:
            found.append(f"{path.name}: will not read as a notebook ({error})")
            continue
        comparison = next((i for i, c in enumerate(cells)
                           if c["cell_type"] == "code" and re.search(r"\brun\(", "".join(c["source"]))), None)
        if comparison is None:
            continue
        said = " ".join("".join(cells[j]["source"]) for j in range(comparison)
                        if cells[j]["cell_type"] == "markdown")
        if not re.search(r"criteri|what should happen|tolerance|within|fixed before", said, re.I):
            found.append(f"{path.name}: runs the comparison before stating a criterion")
    result.rule("criterion-before-comparison", "the tolerance is stated in the notebook before the comparison runs",
                found)


def absent_is_not_broken(result: Result) -> None:
    """Not a README bullet: the lesson learnt three times and never encoded.

    A check that could not run must not report what a check that ran and agreed reports. The 2026-12-13
    lab-checks-hardening audit found epiR failures reported as "not available"; PR #18's review found the same shape
    in checks 76, 77 and 78, where a loaded package failing at run time still gave agrees: True. Absent, broken and
    agreed are three states, never two. With the process closed to the lab this is mostly unreachable, which is why
    it is cheap to keep: it closes the door behind the drift.
    """
    found = []
    for path in check_modules():
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.ExceptHandler):
                continue
            # AN ABSENT PACKAGE REALLY IS ABSENT. check_77 returns "not available" on ImportError for Biopython,
            # which is the honest answer; what this rule is for is a *runtime* failure dressed as an absence.
            caught = node.type
            caught_names = {n.id for n in ast.walk(caught) if isinstance(n, ast.Name)} if caught else set()
            if caught_names and caught_names <= {"ImportError", "ModuleNotFoundError"}:
                continue
            for inner in ast.walk(node):
                if isinstance(inner, ast.Constant) and isinstance(inner.value, str) \
                        and "not available" in inner.value:
                    found.append(f"{path.name}: an exception handler reports 'not available', "
                                 f"so broken reads as absent")
    result.rule("absent-is-not-broken", "a check that broke never reports what a check that was skipped reports",
                found)


def shared_modules(result: Result) -> None:
    """README: 'Neither side shares a numerical module with the other -- and where a library is shared after all, the
    check says so and states what it cannot establish.'

    Until 2026-12-19 the bullet stopped at the first clause, and two checks openly contradicted it: h3 against h3-js (check 21) and h5py against h5wasm (check 35), each stating what that cost and
    neither visible to a build. The rule now says what the lab actually does, and this makes it hold: every pin says
    what it computes with, and a library on both sides is either declared with its consequence or fails.

    What this does not decide is whether two libraries are the same "in substance" when they are not the same code --
    that judgment is written once in LINEAGE_NOTES and in UPSTREAMS, dated, where a reviewer can disagree with it.
    """
    found = []
    pins = []
    for line in (ROOT / "requirements-checks.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if "==" in line:
            pins.append(line.split("==", 1)[0].strip().lower())
    for pin in pins:
        if pin not in UPSTREAMS:
            found.append(f"{pin}: pinned in requirements-checks.txt without saying what it computes with "
                         f"-- add it to UPSTREAMS, with None if it brings its own numerics")
    ours = {UPSTREAMS[p] for p in pins if UPSTREAMS.get(p)}
    theirs = {u for u in FIELDWORK_UPSTREAMS.values() if u}
    for upstream in sorted(ours & theirs):
        users = sorted(p for p in pins if UPSTREAMS.get(p) == upstream)
        others = sorted(d for d, u in FIELDWORK_UPSTREAMS.items() if u == upstream)
        found.append(f"{upstream}: the lab's {', '.join(users)} and Fieldwork's {', '.join(others)} both compute "
                     f"with it")
    result.rule("shared-modules", "where both sides compute with one library, the check says what it cannot "
                "establish", found, gaps=SHARED_UPSTREAMS, label="declared ")
    result.notes.append(f"Fieldwork's dependencies are declared here as of {FIELDWORK_DEPENDENCIES_ASOF}, because "
                        "the lab's build cannot read them; re-read package.json and kernel/Cargo.toml when that "
                        "date moves. " + LINEAGE_NOTES)


def fixtures_declare_sections(result: Result) -> None:
    """README: 'A notebook recomputes from a fixture's declaredParameters and input only.' -- the part a machine can see.

    The rule itself cannot be decided by reading a check, and the attempt is recorded so nobody repeats it: a check's
    input often lives inside `output` (check_34 recomputes from fixture["output"]["cases"][i]["input"]["rows"]), and
    handing Fieldwork's output to an oracle is correct practice when the oracle MEASURES it (check_18 asks shapely for
    the area of the polygon Fieldwork drew) and a violation only when it produces the EXPECTED value from it -- the
    same dataflow either way, differing in intent alone. A taint pass flagged 37 of 75 modules at 265 sites, nearly all
    legitimate. What can be decided is the door: a fixture carries declared sections and nothing else, so a second
    answer has no undeclared way in.
    """
    found = []
    for path in sorted((CONTENT / "fixtures").glob("*.json")):
        try:
            fixture = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            found.append(f"{path.name}: will not read as JSON ({error})")
            continue
        extra = sorted(set(fixture) - set(FIXTURE_SECTIONS))
        if extra:
            found.append(f"{path.name}: carries {', '.join(repr(k) for k in extra)}, which no fixture declares")
    result.rule("fixtures-declare-sections", "a fixture carries declared sections only, so no second answer arrives "
                "unannounced", found)


def _git(*args: str) -> str | None:
    try:
        done = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def _disagreements(value) -> int:
    """How many places in a recorded result say agrees: False -- the result itself, and every case inside it."""
    if isinstance(value, dict):
        return (value.get("agrees") is False) + sum(_disagreements(v) for v in value.values())
    if isinstance(value, list):
        return sum(_disagreements(v) for v in value)
    return 0


def _criterion(recorded: dict) -> str:
    stated = recorded.get("criterion", recorded.get("criteria"))
    return json.dumps(stated, sort_keys=True) if stated is not None else ""


TOLERANCE_NAME = re.compile(r"TOL|REL|ABS|EPS|MARGIN|THRESHOLD")


def _tolerances(source: str | None) -> dict[str, str]:
    """A check module's top-level numeric constants: where a tolerance lives when it is not in the criterion text."""
    if not source:
        return {}
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {}
    # AS THE CHECKS DECLARE THEM (Gemini, PR #19): one name, `REL, ABS = 1e-9, 1e-12` with names and values in
    # step, `LIMIT: float = 0.5`, and `TOLERANCE = {"coefficient": 1e-6}`, whose string keys are names, not values.
    def numeric(value: ast.AST) -> bool:
        if isinstance(value, ast.Dict):
            return bool(value.values) and all(numeric(v) for v in value.values)
        literals = [n for n in ast.walk(value) if isinstance(n, ast.Constant)]
        return bool(literals) and all(isinstance(n.value, (int, float)) and not isinstance(n.value, bool)
                                      for n in literals)
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            target, value = node.target, node.value
        else:
            continue
        if isinstance(target, ast.Tuple) and isinstance(value, ast.Tuple) and len(target.elts) == len(value.elts):
            pairs = list(zip(target.elts, value.elts))
        else:
            pairs = [(target, value)]
        for name, part in pairs:
            if isinstance(name, ast.Name) and name.id.isupper() and numeric(part):
                found[name.id] = ast.unparse(part)
    return found


def disagreements_stand(result: Result) -> None:
    """README: 'Disagreements are published with both values, never tuned away.' -- the tuning, which a diff shows.

    A disagreement that becomes an agreement is usually good news: Fieldwork was fixed. It is tuning when the same
    change moved the criterion -- the recorded criterion text, or a numeric constant in the check module that wrote the
    result -- because then the comparison changed and not the thing compared. A genuine fix leaves the tolerance alone,
    so this fails on a fix almost never. Deleting a result that recorded a disagreement fails too: that is the
    disagreement unpublished.

    Not decided here: whether a criterion was REWORDED to accommodate a result, without a number moving. That stays
    with the reviewer.

    Compared against the merge base: --since REF, else the pull request's base branch, else origin/main.
    """
    since = next((sys.argv[i + 1] for i, a in enumerate(sys.argv[:-1]) if a == "--since"), None)
    since = since or (f"origin/{os.environ['GITHUB_BASE_REF']}" if os.environ.get("GITHUB_BASE_REF") else "origin/main")
    base = (_git("merge-base", since, "HEAD") or "").strip()
    if not base:
        result.notes.append(f"disagreements were not compared: no merge base with {since} (a shallow clone, or no "
                            f"such ref). In CI the checkout must fetch history for this rule to look at anything.")
        result.rule("disagreements-stand", "a disagreement is never tuned away, nor its result deleted", [])
        return
    changed = _git("diff", "--name-status", "--no-renames", base, "HEAD", "--", "content/results/") or ""
    found = []
    for line in changed.splitlines():
        status, _, rel = line.partition("\t")
        if not rel.endswith(".json") or status == "A":
            continue
        before_text = _git("show", f"{base}:{rel}")
        try:
            before = json.loads(before_text) if before_text else None
        except json.JSONDecodeError:
            continue
        if not isinstance(before, dict):
            continue
        was = _disagreements(before)
        if not was:
            continue
        name = Path(rel).name
        if status == "D":
            found.append(f"{name}: deleted while it recorded {was} disagreement(s), so they are no longer published")
            continue
        try:
            after = json.loads((ROOT / rel).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        now = _disagreements(after)
        if now >= was:
            continue
        moved = []
        if _criterion(before) != _criterion(after):
            moved.append("its recorded criterion")
        number = re.match(r"check-(\d+)", name)
        for module in (sorted(CHECKS.glob(f"check_{number.group(1)}_*.py")) if number else []):
            old = _tolerances(_git("show", f"{base}:{module.relative_to(ROOT).as_posix()}"))
            new = _tolerances(module.read_text(encoding="utf-8"))
            moved += [f"{module.name}'s {k} ({old[k]} -> {new[k]})" for k in sorted(old) if k in new and old[k] != new[k]]
        if moved:
            found.append(f"{name}: {was - now} disagreement(s) became agreement in the same change that moved "
                         f"{'; '.join(moved)}")
    result.rule("disagreements-stand", "a disagreement is never tuned away, nor its result deleted", found)
    # WHERE THIS RULE IS BLIND, SAID EVERY RUN. A result with no criterion field, written by a module with no
    # top-level constant named as a tolerance, keeps its tolerance somewhere this rule cannot see -- an inline
    # literal -- so tuning it would pass. Deleting it is still caught. Worth reading first among these: any that
    # records a disagreement now. NAMED AS A TOLERANCE (Gemini, PR #19): any numeric constant had counted, so
    # check 73's CLOSE_M, a radius it reports by, and check 76's HXB2 gene coordinates hid two results that keep
    # their tolerances inline. The comparison above still reads every constant; only this note asks for the name.
    blind = []
    for path in sorted((CONTENT / "results").glob("check-*.json")):
        number = re.match(r"check-(\d+)", path.name)
        try:
            recorded = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        modules = sorted(CHECKS.glob(f"check_{number.group(1)}_*.py")) if number else []
        named = [k for m in modules for k in _tolerances(m.read_text(encoding="utf-8")) if TOLERANCE_NAME.search(k)]
        if not _criterion(recorded) and not named:
            blind.append(path.name + (" (records a disagreement now)" if _disagreements(recorded) else ""))
    if blind:
        result.notes.append(f"{len(blind)} result(s) keep their tolerance where the tuning rule cannot see it -- no "
                            f"criterion field, and no constant in the module named as a tolerance: {', '.join(blind)}. Giving "
                            f"each a criterion field, or its tolerance a constant named as one (TOL, REL, ABS, EPS, MARGIN, THRESHOLD), closes it.")


def main() -> int:
    listing = "--list" in sys.argv
    result = Result()
    for rule in (python_only, no_fieldwork_code, shared_modules, fixtures_declare_sections, fixtures_verified,
                 criterion_before_comparison, disagreements_stand, absent_is_not_broken):
        rule(result)

    print("The lab's charter, checked\n" + "=" * 26)
    print(f"{len(check_modules())} check modules, {len(list(CONTENT.glob('*.ipynb')))} notebooks\n")
    for key, bullet, live, listed, gaps, label in result.rules:
        mark = "FAIL" if live else ("ok  " if not listed else "ok* ")
        print(f"  {mark}  {bullet}")
        for item in live:
            print(f"          VIOLATION  {item}")
        for item in listed:
            name = item.split(":")[0].strip()
            print(f"          {label:<9}  {item}")
            print(f"                     {gaps[name]}")
    for note in result.notes:
        print(f"\n  note      {note}")
    gaps = sum(len(listed) for _, _, _, listed, *_ in result.rules)
    print(f"\n  ok* means the rule holds but for {gaps} listed item(s), each dated and reasoned above."
          if gaps else "\n  No listed items.")
    print("  Still in review, because no reading of the tree decides them: whether a check recomputes from")
    print("  declaredParameters and input ONLY (its fixture's door is checked above, its intent is not), and whether")
    print("  a criterion was reworded to accommodate a result without a number moving.")

    if result.failed and not listing:
        print("\nThe charter is broken. A rule above is not a suggestion: it is why running the lab means anything.")
        return 1
    print("\nThe charter holds." if not result.failed else "\n(--list: violations reported, not failed on.)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
