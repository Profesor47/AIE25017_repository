"""Score the Drumstick Sync Test (listening study, 2AFC).

Input: a text file with the result codes listeners sent back (any surrounding chat text is fine; every
"DST1:...:<checksum>" in it is read). Codes with a bad checksum are reported and skipped; a participant id
seen twice keeps its first code. Exclusion (fixed before data): a listener who picks the 300 ms late
copy over the real audio in either attention check, on the timing question, is excluded.

Per comparison (full vs vf, full vs mmaudio) and question (timing, realism): share of choices for our
final model, its 95 % CI from a two-way bootstrap (resampling listeners and clips), and a one-sample
t-test of the per-listener share against 0.5 (two-sided; one-sided p for the timing hypothesis).
C14 pass test (rule fixed 5 Nov 2026, before participant data): timing vs vf only; the rest is report only.

    python tools/analyze_listening.py results/listening/codes.txt
"""
import argparse
import json
import os
import re
from collections import defaultdict

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = re.compile(r"DST1:([0-9a-z_.\-]+):([0-9a-z]+)")
HP = {"h": "headphones", "s": "device speakers", "x": "external speakers"}
EXP = {"0": "none", "1": "some", "2": "a lot"}


def fnv(s):
    h = 0x811C9DC5
    for ch in s:
        h ^= ord(ch)
        h = (h * 0x01000193) & 0xFFFFFFFF
    return np.base_repr(h, 36).lower()


def parse(text):
    good, bad = [], []
    for body, chk in CODE.findall(text):
        if fnv(body) != chk:
            bad.append(body[:20])
            continue
        head, _, rest = body.partition("_")
        v, pid, hp, ex, minutes = body.split("_")[:5]
        trials = body.split("_", 5)[5].split("-")
        rows = []
        for t in trials:
            tid, s, r, sw, pa, pb, sec = t.split(".")
            rows.append({"id": "t" + tid, "sync": int(s), "real": int(r), "swap": int(sw),
                         "plays": (int(pa), int(pb)), "sec": int(sec)})
        good.append({"pid": pid, "hp": hp, "ex": ex, "minutes": int(minutes), "trials": rows})
    return good, bad


def boot_share(x, n=5000, seed=0):
    """x: (listeners, clips) matrix of 1 = chose ours, nan = missing; two-way bootstrap of the mean."""
    rng = np.random.default_rng(seed)
    L, C = x.shape
    out = np.empty(n)
    for b in range(n):
        out[b] = np.nanmean(x[rng.integers(0, L, L)][:, rng.integers(0, C, C)])
    return np.percentile(out, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("codes")
    ap.add_argument("--key", default=os.path.join(ROOT, "results/listening/key.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results/listening"))
    a = ap.parse_args()
    key = json.load(open(a.key))["trials"]
    parts, bad = parse(open(a.codes, encoding="utf-8").read())
    seen, uniq = set(), []
    for p in parts:
        if p["pid"] not in seen:
            seen.add(p["pid"])
            uniq.append(p)
    cond = lambda tid, idx: key[tid]["files"][sorted(key[tid]["files"])[idx]]["cond"]  # noqa: E731

    kept, excluded = [], []
    for p in uniq:
        ok = all(cond(t["id"], t["sync"]) == "real" for t in p["trials"] if key[t["id"]]["comparison"] == "catch")
        (kept if ok else excluded).append(p)

    lines = [f"# Drumstick Sync Test results\n",
             f"Codes read: {len(parts)} valid, {len(bad)} with a bad checksum, {len(parts) - len(uniq)} duplicates. "
             f"Listeners: {len(uniq)}, excluded by the attention check: {len(excluded)}, analysed: {len(kept)}.\n"]
    if kept:
        lines.append("Listening setup: " + ", ".join(f"{HP.get(k, k)} {v}" for k, v in
                     sorted(defaultdict(int, {k: sum(p['hp'] == k for p in kept) for k in HP}).items()) if v) +
                     "; audio experience: " + ", ".join(f"{EXP[k]} {sum(p['ex'] == k for p in kept)}" for k in EXP) +
                     f"; median time {np.median([p['minutes'] for p in kept]):.0f} min.\n")
    res = {"n_listeners": len(kept), "excluded": len(excluded)}
    lines += ["| comparison | question | role | listeners | choices | share choosing ours | 95% CI (listeners x clips) | t-test p (two-sided) | one-sided p (ours better) |",
              "|---|---|---|---|---|---|---|---|---|"]
    for comp in ("vf", "mmaudio"):
        clips = sorted(t for t, v in key.items() if v["comparison"] == comp)
        for q, qname in (("sync", "timing"), ("real", "realism")):
            x = np.full((len(kept), len(clips)), np.nan)
            for i, p in enumerate(kept):
                for t in p["trials"]:
                    if t["id"] in clips:
                        x[i, clips.index(t["id"])] = float(cond(t["id"], t[q]) == "full")
            if not len(kept):
                continue
            per = np.nanmean(x, 1)
            share = float(np.nanmean(x))
            lo, hi = boot_share(x) if len(kept) > 1 else (np.nan, np.nan)
            tt = stats.ttest_1samp(per, 0.5) if len(kept) > 1 else None
            p2 = float(tt.pvalue) if tt is not None else float("nan")
            p1 = (p2 / 2 if share > 0.5 else 1 - p2 / 2) if tt is not None else float("nan")
            role = "C14 pass test" if (comp, q) == ("vf", "sync") else "report only"
            res[f"{comp}/{qname}"] = {"role": role, "share": share, "ci": [float(lo), float(hi)], "p_two_sided": p2, "p_one_sided": p1,
                                      "choices": int(np.isfinite(x).sum())}
            lines.append(f"| ours vs {comp} | {qname} | {role} | {len(kept)} | {int(np.isfinite(x).sum())} | {share:.3f} | "
                         f"[{lo:.3f}, {hi:.3f}] | {p2:.4f} | {p1:.4f} |")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(a.out, "report.json"), "w") as f:
        json.dump({**res, "participants": kept, "excluded_participants": excluded, "bad_checksums": bad}, f, indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
