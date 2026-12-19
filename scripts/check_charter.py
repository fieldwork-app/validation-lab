#!/usr/bin/env python3
"""The lab's charter, checked rather than written down.

Run from the repository root:

    python scripts/check_charter.py          # report and fail on a violation
    python scripts/check_charter.py --list   # report, never fail (for reading)

README's "The rules that make it worth running" has held the lab's charter since it was written. Every rule in it was
prose, and prose does not fail a build. On 2026-12-19 nine checks were found to have been calling R for weeks --
against a rule the README states in its third line and `check_65_metafor.py` stated outright -- and nothing had
noticed, because nothing was looking. Fieldwork enforces its own rules with about ten validators; this repository had
one check, `run_notebooks.py`, and it verifies only that notebooks execute and that `agrees` matches what was
recorded. This script is the missing half.

It does not check every rule. Three of the eight cannot be settled by reading the tree -- whether a check recomputes
from `declaredParameters` and `input` *only*, whether the two sides share a numerical module in substance, and
whether a disagreement was published rather than tuned away, all turn on what a human reads. Those stay in review.
What is here is what a machine can decide, and each rule says which README bullet it is.

**Known gaps are listed, dated and named, never allowed quietly.** A gap on the list is reported on every run and does
not fail the build; anything *not* on the list fails. So an existing shortfall stays visible and a new one stops the
build, which is the whole point -- the failure mode being fixed is a violation that looked exactly like conformance.
Clearing a gap means deleting its entry, not editing the rule.
"""
from __future__ import annotations

import ast
import json
import re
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
          "subprocess.Popen", "subprocess.getoutput", "os.system", "os.popen", "os.execv", "os.execvp",
          "os.spawnv", "os.spawnvp", "shutil.which"}
LANGUAGE_RUNTIMES = {"rscript", "r", "node", "nodejs", "deno", "bun", "julia", "perl", "ruby", "php", "scala",
                     "stata", "matlab", "octave", "sas", "java", "dotnet", "osascript"}
FOREIGN_SUFFIXES = {".r", ".R", ".js", ".mjs", ".ts", ".rb", ".pl", ".jl", ".do", ".sas", ".m"}


class Result:
    def __init__(self) -> None:
        self.rules: list[tuple[str, str, list[str], list[str]]] = []
        self.notes: list[str] = []

    def rule(self, key: str, bullet: str, violations: list[str]) -> None:
        """Record a rule's outcome, splitting its findings into live violations and listed gaps."""
        gaps = KNOWN_GAPS.get(key, {})
        live = [v for v in violations if v.split(":")[0].strip() not in gaps]
        listed = [v for v in violations if v.split(":")[0].strip() in gaps]
        self.rules.append((key, bullet, live, listed))

    @property
    def failed(self) -> bool:
        return any(live for _, _, live, _ in self.rules)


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
    for path in check_modules():
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError as error:
            found.append(f"{path.name}: will not parse ({error})")
            continue
        # ARGV[0] OF A SPAWNING CALL, AND NOTHING ELSE. Walking every string inside every call flagged
        # open(path, "r") and a graph's "node" key: thirteen false alarms across four checks. What spawns a program
        # is a known, short list of functions, and what it spawns is the first thing handed to it.
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not node.args:
                continue
            func = node.func
            name = (f"{getattr(func.value, 'id', '')}.{func.attr}" if isinstance(func, ast.Attribute)
                    else getattr(func, "id", ""))
            if name not in SPAWNS:
                continue
            argv0 = node.args[0]
            if isinstance(argv0, (ast.List, ast.Tuple)) and argv0.elts:
                argv0 = argv0.elts[0]
            if isinstance(argv0, ast.Constant) and isinstance(argv0.value, str):
                word = argv0.value.strip().split("/")[-1].split("\\")[-1].lower()
                if word.removesuffix(".exe") in LANGUAGE_RUNTIMES:
                    found.append(f"{path.name}: {name} spawns {argv0.value!r}, another language's runtime")
            elif not isinstance(argv0, ast.Constant):
                found.append(f"{path.name}: {name} spawns a program this script cannot read from the source; "
                             f"say in a comment what it is and why Python cannot do it")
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


def main() -> int:
    listing = "--list" in sys.argv
    result = Result()
    for rule in (python_only, no_fieldwork_code, fixtures_verified, criterion_before_comparison,
                 absent_is_not_broken):
        rule(result)

    print("The lab's charter, checked\n" + "=" * 26)
    print(f"{len(check_modules())} check modules, {len(list(CONTENT.glob('*.ipynb')))} notebooks\n")
    for key, bullet, live, listed in result.rules:
        mark = "FAIL" if live else ("ok  " if not listed else "ok* ")
        print(f"  {mark}  {bullet}")
        for item in live:
            print(f"          VIOLATION  {item}")
        for item in listed:
            name = item.split(":")[0].strip()
            print(f"          known gap  {item}")
            print(f"                     {KNOWN_GAPS[key][name]}")
    for note in result.notes:
        print(f"\n  note      {note}")
    gaps = sum(len(listed) for _, _, _, listed in result.rules)
    print(f"\n  ok* means the rule holds but for {gaps} listed gap(s), each dated and reasoned above."
          if gaps else "\n  No listed gaps.")
    print("  Three rules stay in review and are not checked here: that a check recomputes from declaredParameters")
    print("  and input only, that neither side shares a numerical module in substance, and that a disagreement was")
    print("  published rather than tuned away.")

    if result.failed and not listing:
        print("\nThe charter is broken. A rule above is not a suggestion: it is why running the lab means anything.")
        return 1
    print("\nThe charter holds." if not result.failed else "\n(--list: violations reported, not failed on.)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
