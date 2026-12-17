"""Check 78: a work counted whole or shared out, against pandas.

Fieldwork's **Appraised works table** makes two tables in which a work is shared out rather than counted whole:

- the **authors** mart, one row an authorship, each carrying `1/k` where `k` is the number of authorships the work
  lists -- a work with four authors gives each 0.25;
- the **countries** mart, one row a work and a distinct country of an author's institution, each carrying `1/c` where
  `c` is the number of distinct countries the work names.

Counting the rows is the **full** count; adding the shares is the **fractional** count. The two answer different
questions and a published bibliometric study usually reports the second, so the arithmetic is worth a second
implementation. Perianes-Rodriguez, Waltman and van Eck (2016) call the country form the straight fractional count of
the work: a work naming three countries gives each a third, however many of its authors are in each.

Check 61 already compares the **network's** fractional link weights, Newman's `1/(n-1)`, against networkx. This check
is the other half of experiment 241's debt: the **entity shares** that go into a table rather than a network.

**Independent.** The shares are recomputed here with pandas, from the fixture's authorships alone -- one row a work,
its author as named, and the countries of that author's institutions -- by the rules Fieldwork states, read as the
specification and not as its code. Fieldwork's own shares are in the fixture only as digests and as totals; no
intermediate value of its is read.

**The digests.** For each mart the fixture gives the number of lines and the SHA-256 of the lines sorted and joined by
newlines. A line is the row's keys and its share to nine decimals, separated by tabs: for the authors mart the work,
the author's position and the author; for the countries mart the work and the country. The lines are written here from
pandas' frames and digested the same way. Nine decimals hold two orders of adding the same fractions to one line.

**Every country in full.** The fixture also gives each country's output counted both ways, which is what a published
study reports, and those are compared one by one rather than digested: 195 countries, their full counts exactly and
their fractional totals to 1e-9.

Criteria, fixed before running:

1. **The authors mart**: the number of rows equal, and the digest of the share lines equal.
2. **The countries mart**: the number of rows equal, and the digest of the share lines equal.
3. **Every country**: its full count exactly and its fractional total to 1e-9.
4. **The invariant both marts claim**: the shares add back to the number of works that name at least one author, and
   to the number that name at least one country. Checked here against counts taken from the input, not from
   Fieldwork's sentence.

What this cannot establish: that the source named the authors or the countries correctly, which is the source's
question and not the arithmetic's; which line differs, where a digest does not match; that `1/k` is the right way to
share a work out, which is a choice the design declares and this check only holds it to; and that bibliometrix or
VOSviewer would compute the same, which is not run here.

Design record: fieldwork/docs/experiments/261-bibliometric-study-design.md
"""
from __future__ import annotations

import hashlib
import pathlib
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone

import pandas as pd

from .fixtures import load_fixture

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE = HERE.parent / "fixtures" / "appraised-works-shares-001.json"
RESULT = HERE.parent / "results" / "check-78-fractional-shares.json"
TOLERANCE = 1e-9


def utf16(text: str) -> bytes:
    """Text order as JavaScript's sort gives it: by UTF-16 code units."""
    return text.encode("utf-16-be")


def digest(lines: list[str]) -> dict:
    """The number of lines and the SHA-256 of them sorted as text and joined by newlines, as the fixture states it."""
    joined = "\n".join(sorted(lines, key=utf16))
    return {"lines": len(lines), "sha256": hashlib.sha256(joined.encode("utf-8")).hexdigest()}


def authorships(compact: dict) -> pd.DataFrame:
    """The fixture's compact rows as a frame: each text once, three indices a row."""
    strings = compact["strings"]
    rows = [line.split(" ") for line in compact["rows"].split("\n") if line]
    frame = pd.DataFrame(rows, columns=compact["columns"])
    for column in compact["columns"]:
        frame[column] = frame[column].astype(int).map(lambda i: strings[i])
    return frame


def author_shares(frame: pd.DataFrame) -> pd.DataFrame:
    """One row an authorship, in the order the source lists them, each carrying 1/k for a work listing k."""
    out = frame.copy()
    # The position is the row's place among its work's authorships, counted from 1, which is the order the fixture's
    # rows are in: the source's order, kept.
    out["author_position"] = out.groupby("work", sort=False).cumcount() + 1
    out["share"] = 1.0 / out.groupby("work", sort=False)["author"].transform("size")
    return out[["work", "author_position", "author", "share"]]


def country_shares(frame: pd.DataFrame) -> pd.DataFrame:
    """One row a work and a distinct country it names, each carrying 1/c for a work naming c."""
    pairs = []
    for work, group in frame.groupby("work", sort=False):
        seen = []
        for value in group["countries"]:
            for country in (value.split(";") if value else []):
                if country and country not in seen:
                    seen.append(country)
        for country in seen:
            pairs.append({"work": work, "country": country, "share": 1.0 / len(seen)})
    return pd.DataFrame(pairs, columns=["work", "country", "share"])


def share_lines(frame: pd.DataFrame, keys: list[str]) -> list[str]:
    return ["\t".join([*(str(row[k]) for k in keys), f"{row['share']:.9f}"]) for _, row in frame.iterrows()]


def bibliometrix_shares(frame: pd.DataFrame) -> dict:
    """Each author's works and fractional total by bibliometrix, where R and the package are installed.

    biblioAnalysis computes both tallies from the AU column alone: `Authors` is each author's number of works and
    `AuthorsFrac` the same works shared out, 1/k for a work listing k. One work a line is written to it, its authors
    joined by ";" in the source's order -- no author name in this corpus holds a ";" or a tab, which is checked here
    before the hand-off rather than assumed.
    """
    rscript = shutil.which("Rscript")
    if not rscript:
        return {"status": "not available", "reason": "Rscript is not installed"}
    broken = [a for a in frame["author"].unique() if ";" in a or "\t" in a or "\n" in a]
    if broken:
        return {"status": "not available", "reason": f"{len(broken)} author names hold the separator, so the hand-off would mis-split them"}
    works = frame.groupby("work", sort=False)["author"].apply(lambda names: ";".join(names))
    out = subprocess.run([rscript, str(HERE / "bibliometrix_author_shares.R")], input="\n".join(works),
                         capture_output=True, text=True)
    if out.returncode != 0:
        return {"status": "not available", "reason": (out.stderr or "").strip()[-400:] or "Rscript failed"}
    shares = {}
    for line in out.stdout.splitlines():
        if not line.strip():
            continue
        author, whole, shared = line.rsplit("\t", 2)
        shares[author] = (int(whole), float(shared))
    version = subprocess.run([rscript, "-e", 'cat(as.character(packageVersion("bibliometrix")))'],
                             capture_output=True, text=True).stdout.strip()
    return {"status": "ran", "version": version, "shares": shares}


def close(a: float, b: float) -> bool:
    return abs(float(a) - float(b)) <= TOLERANCE


def run(fixture_path: pathlib.Path = FIXTURE) -> dict:
    fixture, digest_ = load_fixture(fixture_path)
    frame = authorships(fixture["input"]["authorships"])
    said = fixture["output"]
    divergences: list[dict] = []

    authors = author_shares(frame)
    author_digest = digest(share_lines(authors, ["work", "author_position", "author"]))
    if said["authors"]["rowCount"] != len(authors) or author_digest != said["authors"]["rows"]:
        divergences.append({"what": "the authors mart's rows", "fieldwork": said["authors"]["rows"] | {"rowCount": said["authors"]["rowCount"]},
                            "pandas": author_digest | {"rowCount": len(authors)}})

    countries = country_shares(frame)
    country_digest = digest(share_lines(countries, ["work", "country"]))
    if said["countries"]["rowCount"] != len(countries) or country_digest != said["countries"]["rows"]:
        divergences.append({"what": "the countries mart's rows", "fieldwork": said["countries"]["rows"] | {"rowCount": said["countries"]["rowCount"]},
                            "pandas": country_digest | {"rowCount": len(countries)}})

    # EVERY COUNTRY, BOTH WAYS: the full count exactly, the fractional total to 1e-9.
    totals = countries.groupby("country")["share"].agg(["size", "sum"])
    recomputed = {c: (int(r["size"]), float(r["sum"])) for c, r in totals.iterrows()}
    for row in said["countries"]["byCountry"]:
        mine = recomputed.pop(row["country"], None)
        if mine is None or mine[0] != row["works_full"] or not close(mine[1], row["works_fractional"]):
            divergences.append({"what": f"the country {row['country']}", "fieldwork": [row["works_full"], row["works_fractional"]],
                                "pandas": list(mine) if mine else None})
    for country, mine in recomputed.items():
        divergences.append({"what": f"the country {country}, which Fieldwork's table does not hold", "fieldwork": None, "pandas": list(mine)})

    # EVERY AUTHOR'S OUTPUT, BOTH WAYS, against the fixture's own digest over all 130,010 of them and its
    # twenty-five largest fractional totals in full. Fieldwork's table is what both implementations are compared
    # with here, so neither rests on the other.
    by_author = authors.groupby("author")["share"].agg(["size", "sum"])
    mine = {a: (int(r["size"]), float(r["sum"])) for a, r in by_author.iterrows()}
    said_authors = said["authors"].get("byAuthor")
    bibliometrix = {"status": "not asked"}
    if said_authors:
        author_digest = digest([f"{a}\t{w}\t{f:.9f}" for a, (w, f) in mine.items()])
        if said_authors["authors"] != len(mine) or author_digest != said_authors["lines"]:
            divergences.append({"what": "every author's works and fractional total",
                                "fieldwork": said_authors["lines"] | {"authors": said_authors["authors"]},
                                "pandas": author_digest | {"authors": len(mine)}})
        for row in said_authors["top"]:
            ours = mine.get(row["author"])
            if ours is None or ours[0] != row["works_full"] or not close(ours[1], row["works_fractional"]):
                divergences.append({"what": f"the author {row['author']}", "fieldwork": [row["works_full"], row["works_fractional"]],
                                    "pandas": list(ours) if ours else None})
        # R'S OWN TALLY of the same two quantities, where it is installed.
        bibliometrix = bibliometrix_shares(frame)
        if bibliometrix.get("status") == "ran":
            theirs = bibliometrix.pop("shares")
            bibliometrix["authors"] = len(theirs)
            if len(theirs) != said_authors["authors"]:
                divergences.append({"what": "the number of authors bibliometrix tallies",
                                    "fieldwork": said_authors["authors"], "bibliometrix": len(theirs)})
            off = []
            for row in said_authors["top"]:
                r_said = theirs.get(row["author"])
                if r_said is None or r_said[0] != row["works_full"] or not close(r_said[1], row["works_fractional"]):
                    off.append({"what": f"the author {row['author']}, by bibliometrix",
                                "fieldwork": [row["works_full"], row["works_fractional"]], "bibliometrix": list(r_said) if r_said else None})
            # Every author, not only the twenty-five: the same digest, written from R's tally.
            r_digest = digest([f"{a}\t{w}\t{f:.9f}" for a, (w, f) in theirs.items()])
            if r_digest != said_authors["lines"]:
                off.append({"what": "every author's works and fractional total, by bibliometrix",
                            "fieldwork": said_authors["lines"], "bibliometrix": r_digest})
            bibliometrix["agrees"] = not off
            divergences.extend(off)

    # THE INVARIANT BOTH MARTS CLAIM, from the input and not from Fieldwork's sentence: the shares add back to the
    # number of works that name at least one author, and to the number that name at least one country.
    with_authors = frame["work"].nunique()
    with_countries = countries["work"].nunique()
    invariants = [
        {"what": "the author shares add back to the works naming an author",
         "works": with_authors, "shares": float(authors["share"].sum()),
         "agrees": close(authors["share"].sum(), with_authors)},
        {"what": "the country shares add back to the works naming a country",
         "works": with_countries, "shares": float(countries["share"].sum()),
         "agrees": close(countries["share"].sum(), with_countries)},
    ]
    for item in invariants:
        if not item["agrees"]:
            divergences.append({"what": item["what"], "fieldwork": item["works"], "pandas": item["shares"]})

    cases = [
        {"name": "authors mart", "rows": len(authors), "agrees": not any(d["what"].startswith("the authors mart") for d in divergences)},
        {"name": "countries mart", "rows": len(countries), "agrees": not any(d["what"].startswith("the countries mart") for d in divergences)},
        {"name": "every country, counted whole and shared out", "rows": len(said["countries"]["byCountry"]),
         "agrees": not any(d["what"].startswith("the country ") for d in divergences)},
        {"name": "every author, counted whole and shared out", "rows": len(mine),
         "agrees": not any(d["what"].startswith("the author ") or d["what"].startswith("every author") for d in divergences)},
    ]
    return {
        "check": "78-fractional-shares",
        "ranAt": datetime.now(timezone.utc).isoformat(),
        "environment": {"runtime": f"{platform.python_implementation()} {platform.python_version()} on {platform.system()} {platform.machine()}",
                        "isPyodide": sys.platform == "emscripten", "pandas": pd.__version__},
        "fixture": {"id": fixture["fixtureId"], "sha256": digest_, "application": fixture["application"], "operation": fixture["operation"]},
        "criterion": {"marts": "the number of rows equal and the digest of the share lines equal, a share to nine decimals",
                      "countries": "every country's full count exactly and its fractional total to 1e-9",
                      "invariant": "the shares add back to the number of works naming at least one author, and at least one country"},
        "cases": cases,
        "bibliometrix": bibliometrix,
        "invariants": invariants,
        "agrees": not divergences,
        "divergences": divergences,
        "notEstablished": [
            "That the source named the authors or the countries correctly: the source's question, not the arithmetic's.",
            "Which line differs, where a digest does not match: a digest says whether all agree.",
            "That 1/k is the right way to share a work out: the design declares that, and this check only holds it to it.",
            "That VOSviewer would compute the same: it is not run here. bibliometrix is, where R and the package are "
            "installed, and the result's environment says which answered.",
            "Who is who. Two authors sharing a name are one key in all three tallies, and an organisation named as an "
            "author is a key like any other.",
            "The institutions, which have no mart of their own yet.",
            "That an authorship's position is Fieldwork's: it is the row's place in the source's own order, which both "
            "sides read from the same list. A reordering of the source would move both the same way.",
        ],
    }


if __name__ == "__main__":
    import json

    report = run()
    RESULT.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("AGREES" if report["agrees"] else "DIVERGES")
    for c in report["cases"]:
        print(f"  {c['name']}: {c['rows']:,} rows,", "agrees" if c["agrees"] else "DIVERGES")
    for i in report["invariants"]:
        print(f"  {i['what']}: {i['shares']:,.9f} against {i['works']:,}", "agrees" if i["agrees"] else "DIVERGES")
    for d in report["divergences"][:10]:
        print("  DIVERGES", d)
    print(f"Wrote {RESULT.relative_to(HERE.parent.parent)}")
