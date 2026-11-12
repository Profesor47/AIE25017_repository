"""Plagiarism-style overlap check: share of a document's word n-grams that also occur in the source papers.

    python tools/overlap_check.py paper/main.pdf [--n 8] [--sources papers]

Text before the references is compared, lower-cased, words only. Reports the overall overlap and every
matching passage (merged runs of shared n-grams), so they can be rewritten or quoted and cited.
"""
import argparse
import glob
import os
import re

import fitz


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def doc_text(path, cut_refs=True):
    t = "\n".join(p.get_text() for p in fitz.open(path))
    if cut_refs:
        m = list(re.finditer(r"\n\s*(REFERENCES|References)\s*\n", t))
        if m:
            t = t[:m[-1].start()]
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("doc")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--sources", default="papers")
    a = ap.parse_args()
    w = words(doc_text(a.doc))
    grams = [" ".join(w[i:i + a.n]) for i in range(len(w) - a.n + 1)]
    src = {}
    for f in sorted(glob.glob(os.path.join(a.sources, "*.pdf"))):
        sw = words(doc_text(f, cut_refs=False))
        src[os.path.basename(f)] = {" ".join(sw[i:i + a.n]) for i in range(len(sw) - a.n + 1)}
    hit = [None] * len(grams)
    for i, g in enumerate(grams):
        for name, s in src.items():
            if g in s:
                hit[i] = name
                break
    covered = set()
    for i, h in enumerate(hit):
        if h:
            covered.update(range(i, i + a.n))
    print(f"{a.doc}: {len(w)} words; words inside a shared {a.n}-gram: {len(covered)} "
          f"({100 * len(covered) / max(len(w), 1):.2f}%) against {len(src)} source papers")
    i = 0
    while i < len(hit):
        if hit[i]:
            j = i
            while j + 1 < len(hit) and hit[j + 1]:
                j += 1
            print(f"  [{hit[i]}] {' '.join(w[i:j + a.n])}")
            i = j + 1
        else:
            i += 1


if __name__ == "__main__":
    main()
