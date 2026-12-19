"""Every oracle this lab asks for is answerable here, or this exits non-zero.

WHY THIS EXISTS (`lab-3`, Fieldwork's biostatistics audit of 2026-12-17, scheduled as 0.235 item 1).

Seven checks ask R at run time. Where `Rscript` or a package is missing, each helper exits 3 and the check records
`not available` against that case, with the reason -- which is the right thing for a learner on a machine without R,
and was the wrong thing in CI. `pages.yml` installed no R, so those seven arms recorded `not available` and the build
went green. The lab is where "agrees" is established for Fieldwork's computations, and a regression that broke
agreement with `epiR`, `ape` or base R while agreeing with a Python formula passed unseen. The audit's words for it:
this is the finding that makes other "agrees" claims unfalsifiable.

Installing R is half the repair. This is the other half: the install can be removed, renamed or broken by an upstream
change, and without a gate that says so, the arms would go quiet again exactly as before and nothing would fail. A
check that is never run is a claim, not a check -- `scripts/run_notebooks.py` says the same of the notebooks -- and
"not available" is how a check stops being run without stopping being green.

WHAT THIS DOES NOT DO. It establishes that each oracle CAN answer, not that any check asked it. The checks' own
agreement rules do that: `run_notebooks.py` fails a notebook printing `agrees: False` whose recorded result agrees.
The two together mean an R arm that goes silent fails here and an R arm that disagrees fails there.

NOT RUN BY DEFAULT, because a learner's CPython run is the other caller of these checks and R is not asked of them:
`--require` names the oracles that must answer. `pages.yml` passes `--require r`.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

# WHICH CHECK ASKS WHAT, read off `content/checks/` on 2026-12-19 rather than off the README, which had drifted: it
# said six checks ask R and listed 65, whose metafor figures are HELD in `check_65_metafor.json` and not asked for at
# run time, while leaving out 78, which shells to `Rscript` like the rest. Seven checks ask R while a check runs.
R_PACKAGES = {
    "epiR": "58 (Mantel-Haenszel risk ratio), 70 (diagnostic accuracy), 71 (sample size)",
    "metafor": "58 (the second opinion on every stratum)",
    "jsonlite": "72 (descriptive statistics in base R, which reads its input as JSON)",
    "ape": "76 (genetic distance), 77 (phylogenetic tree)",
    "bibliometrix": "78 (each author's works, and AuthorsFrac)",
}


# ABSENT AND WILL-NOT-LOAD ARE DIFFERENT FACTS, and the first version of this reported both as "not installed"
# (found by this gate's second run, 2026-12-19: `bibliometrix` installed, printed DONE, and would not load; the gate
# said it was not installed, which was false and left a maintainer nothing to act on). `requireNamespace(quietly =
# TRUE)` swallows the reason, and the reason is the whole of what is needed here -- a binary package that unpacked
# cleanly usually fails to load for want of a system shared library, and R's error names the file. So each package is
# LOADED, with the error caught and reported, one tab-separated line a package.
R_PROBE = "\n".join([
    'for (name in commandArgs(TRUE)) {',
    '  answer <- tryCatch(',
    '    paste0("version\\t", as.character(utils::packageVersion(name)), {loadNamespace(name); ""}),',
    '    error = function(e) paste0("error\\t", gsub("[\\r\\n\\t]+", " ", conditionMessage(e))))',
    '  cat(name, "\\t", answer, "\\n", sep = "")',
    '}',
])


def r_missing() -> list[str]:
    """What stops R answering here: no `Rscript`, a package that is absent, or one that is present and will not load.
    Each package is loaded, not merely looked for, because loading is what every helper does."""
    if not shutil.which("Rscript"):
        return ["Rscript is not on PATH"]
    try:
# NO `--args`: `Rscript -e <expr> --args a b` puts the literal "--args" into `commandArgs(TRUE)` itself,
        # which this read as a package name and then failed on. The names follow the expression directly.
        # IN ENGLISH, as every helper already asks (`LANGUAGE=en` in each check's `r_opinion`). Without it R answers
        # in the machine's locale -- "aucun package nomme ... n'est trouve" on the machine this was written on -- and
        # the reason a build failed should not depend on who ran it.
        out = subprocess.run(["Rscript", "-e", R_PROBE, *R_PACKAGES], env={**os.environ, "LANGUAGE": "en"},
                             capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return ["Rscript did not answer within 300 s"]
    if out.returncode != 0:
        return [f"Rscript exited {out.returncode}: {(out.stderr or '').strip()[-300:]}"]
    missing, answered = [], set()
    for line in out.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) != 3:
            continue
        name, kind, detail = parts
        answered.add(name)
        if kind == "version":
            print(f"  ok    {name:<14} {detail}  for checks {R_PACKAGES[name]}")
        else:
            missing.append(f"{name} will not load, so checks {R_PACKAGES[name]} would record \"not available\". "
                           f"R says: {detail[:300]}")
    for name in R_PACKAGES:
        if name not in answered:
            missing.append(f"{name} was not reported on at all, so checks {R_PACKAGES[name]} cannot be trusted here")
    return missing


ORACLES = {"r": r_missing}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require", nargs="+", default=[], choices=sorted(ORACLES),
                        help="oracles that must be able to answer here; anything else is reported and not required")
    arguments = parser.parse_args()
    if not arguments.require:
        print("Nothing required, so nothing checked. Pass --require r to gate on R.")
        return 0
    failed = []
    for name in arguments.require:
        print(f"{name}:")
        missing = ORACLES[name]()
        for reason in missing:
            print(f"  FAIL  {reason}")
        failed.extend(missing)
    if failed:
        print(f"\n{len(failed)} oracle{'' if len(failed) == 1 else 's'} cannot answer here. Every check that asks one "
              f"would record \"not available\" and pass, which is the condition `lab-3` exists to stop.", file=sys.stderr)
        return 1
    print("\nEvery required oracle can answer here.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
