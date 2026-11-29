"""Assemble the consolidated manuscript from the section working copies (and split it again if needed).

    python 07_Documentation/paper_assets/07_paper_generation/generate_paper.py            # assemble + verify
    python .../generate_paper.py --check-only                                             # verify only
    python .../generate_paper.py --split                                                  # (re)create section files
    python .../generate_paper.py --figure-prefix ../02_figures/final/                     # also write a build copy
                                                                                          # with figure links resolved

Order of sections (fixed): see SECTIONS. Splitting happens at exact heading lines, so the concatenation of the
section files is byte-identical to the complete manuscript. The script never edits wording, numbers, citations or
captions; ``--figure-prefix`` only rewrites the image paths ``figures/<name>.png`` in a SEPARATE build file.
Standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAN = ROOT / "01_manuscript"
FULL = MAN / "cot_obfuscate_paper.md"
BUILD = ROOT / "07_paper_generation" / "build"
# (file, first heading line that STARTS the section; None = start of document)
SECTIONS = [("abstract.md", None),                                   # title, front matter, abstract
            ("introduction.md", "## 1. Introduction"),
            ("related_work.md", "## 2. Related work"),
            ("research_questions.md", "## 3. Research questions"),
            ("methodology.md", "## 4. Dataset and threat model"),     # §4 data/threat model, §5 architecture, §6 methods
            ("results.md", "## 7. Results and discussion"),          # §7.1-7.5
            ("discussion.md", "### 7.6 Privacy versus overhead"),    # §7.6, §7.7, §8 hypothesis outcomes
            ("limitations.md", "## 9. Limitations and threats to validity"),
            ("conclusion.md", "## 10. Conclusion and future work")]  # §10, reproducibility note, references


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def split() -> None:
    text = FULL.read_bytes().decode("utf-8")
    lines = text.splitlines(keepends=True)
    starts = []
    for name, head in SECTIONS:
        if head is None:
            starts.append(0)
            continue
        idx = [i for i, ln in enumerate(lines) if ln.rstrip("\r\n") == head]
        if len(idx) != 1:
            sys.exit(f"heading {head!r} found {len(idx)} times - manuscript structure changed; update SECTIONS")
        starts.append(idx[0])
    if starts != sorted(starts):
        sys.exit("section order in the manuscript differs from SECTIONS")
    bounds = starts + [len(lines)]
    for (name, _), a, b in zip(SECTIONS, bounds, bounds[1:]):
        (MAN / name).write_bytes("".join(lines[a:b]).encode("utf-8"))
    print(f"split {FULL.name} into {len(SECTIONS)} section files")


def assemble() -> bytes:
    missing = [n for n, _ in SECTIONS if not (MAN / n).exists()]
    if missing:
        sys.exit(f"missing section files: {missing}")
    return b"".join((MAN / n).read_bytes() for n, _ in SECTIONS)


def check(doc: bytes) -> dict:
    t = doc.decode("utf-8")
    figs = re.findall(r"!\[[^\]]*\]\(figures/([^)]+)\)", t)
    tables = re.findall(r"^\*\*Table (\d+)\.\*\*", t, flags=re.M)
    cites = sorted({int(n) for grp in re.findall(r"\[(\d+(?:,\s*\d+)*)\]", t) for n in re.split(r",\s*", grp)})
    missing_figs = [f for f in figs if not (ROOT / "02_figures/final" / f).exists()]
    return {"figures": figs, "missing_figure_files": missing_figs, "tables": tables, "citation_numbers": cites}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--figure-prefix", default=None)
    a = ap.parse_args(argv)
    if a.split:
        split()
    doc = assemble()
    full = FULL.read_bytes()
    same = doc == full
    info = check(doc)
    print(f"sections concatenated: {len(SECTIONS)}; identical to {FULL.name}: {same}")
    print(f"sha256 assembled {sha(doc)[:16]}  manuscript {sha(full)[:16]}")
    print(f"figures referenced: {len(info['figures'])}; missing files: {info['missing_figure_files'] or 'none'}")
    print(f"tables: {', '.join(info['tables'])}; citation numbers used: {info['citation_numbers']}")
    if not same:
        print("WARNING: section files differ from the complete manuscript - reconcile before submission "
              "(edit sections, then copy the assembled build over the manuscript deliberately).")
    if a.check_only:
        return 0 if same else 1
    BUILD.mkdir(exist_ok=True)
    (BUILD / "cot_obfuscate_paper_assembled.md").write_bytes(doc)
    if a.figure_prefix:
        t = doc.decode("utf-8")
        t = re.sub(r"(!\[[^\]]*\]\()figures/", lambda m: m.group(1) + a.figure_prefix, t)
        (BUILD / "cot_obfuscate_paper_with_figure_paths.md").write_bytes(t.encode("utf-8"))
    print(f"written to {BUILD.relative_to(ROOT)}")
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
