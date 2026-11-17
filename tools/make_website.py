"""Build the project website (website/index.html + media/img/paper) from the project results.

    python tools/make_website.py           # assembles website/ from tools/website_template.html

website/index.html is a complete static page. The site is deployed to Vercel (https://aie25017-website.vercel.app)
and copied to the repository's gh-pages branch for GitHub Pages (see docs/WORKFLOW.md).
"""
from __future__ import annotations

import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import fitz  # noqa: E402
import numpy as np  # noqa: E402
from pygments import highlight  # noqa: E402
from pygments.formatters import HtmlFormatter  # noqa: E402
from pygments.lexers import PythonLexer  # noqa: E402

from foleyscore import metrics as M  # noqa: E402

OUT = os.path.join(ROOT, "website")
CMP = os.path.join(ROOT, "notebooks", "comparison_demo")
SITE_URL = "https://aie25017-website.vercel.app/"
RESET = (":root{color-scheme:light;padding-top:env(safe-area-inset-top);padding-bottom:env(safe-area-inset-bottom)}"
         "body{margin:0;font:14px system-ui}img{max-width:100%}[hidden]{display:none!important}")
DESCRIPTION = ("ImpactFormer predicts explicit sound events (onset, peak, decay) and loudness envelopes from silent video "
               "for well-timed video-to-Foley generation.")


def standalone(page: str) -> str:
    """Template = head part (title, fonts, style) + body markup. Wrap it in a complete HTML document."""
    head, body = page.split("</style>", 1)
    return ("<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
            "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1,viewport-fit=cover\">\n"
            f"<meta name=\"description\" content=\"{DESCRIPTION}\">\n"
            f"<link rel=\"canonical\" href=\"{SITE_URL}\">\n"
            f"<style>{RESET}</style>\n{head}</style>\n</head>\n<body>\n{body.lstrip()}\n</body>\n</html>\n")


# Listening demo: four test clips on which every system finds most of the labelled hits and ImpactFormer scores
# highest (F1 within 50 ms, generated audio). Chosen to compare systems at their best; the all-clip averages are
# shown beside them on the page. Selection rule: ImpactFormer best, Video-Foley and ReWaS-style F1 >= 0.5,
# MMAudio >= 0.3, lead <= 0.25; then distinct materials.
WEB_CLIPS = ["2015-09-24-15-43-24-742_2", "2015-03-29-01-26-17_1", "2015-09-12-04-15-35-174_6", "2015-03-28-17-51-30_0"]


def build_demo_clips():
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import soundfile as sf
    import analyze_runs as A
    import guide_demo as G
    import make_comparison_demo as CD
    from foleyscore import targets as T
    dt = A.load_preds(os.path.join(ROOT, "results/job2b/results_small/runs/v2_envformer_full_s0/preds_test.npz"))
    gtmap = {str(i): g for i, g in zip(dt["ids"], dt["gt_list"])}
    matmap = {str(i): m for i, m in zip(dt["ids"], dt["mats"])}
    systems = [s for s in CD.SYSTEMS if s[2]]

    def onsets(wav):
        on = np.asarray(T.detect_onsets(wav.astype(np.float32)), float)
        return on[on < 10]

    # pool statistics: clips with >= 6 labelled hits, and how often ImpactFormer scores highest
    pool, best = 0, 0
    for f in sorted(os.listdir(os.path.join(ROOT, systems[0][2]))):
        cid = f[:-4]
        g = gtmap.get(cid)
        if g is None or len(g) < 6:
            continue
        sc = {k: CD.f1(onsets(sf.read(os.path.join(ROOT, d, cid + ".wav"))[0]), g) for k, _, d, _ in systems}
        pool += 1
        best += sc["ours"] > max(v for k, v in sc.items() if k != "ours")
    clips = []
    for n, cid in enumerate(WEB_CLIPS):
        rec, k = cid.rsplit("_", 1)
        src = os.path.join(G.VIDEO_DIR, rec + "_denoised.mp4")
        CD.ff("-ss", f"{int(k) * 10:.3f}", "-t", "10", "-i", src, "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
              "-pix_fmt", "yuv420p", "-movflags", "+faststart", os.path.join(OUT, "media", f"c{n}_video.mp4"))
        gt = gtmap[cid]
        on, scores = {}, {}
        for key, _, d, _ in CD.SYSTEMS:
            outa = os.path.join(OUT, "media", f"c{n}_{key}.mp4")
            if d is None:
                CD.ff("-ss", f"{int(k) * 10:.3f}", "-t", "10", "-i", src, "-vn", "-ac", "1", "-ar", "44100", "-c:a", "aac",
                      "-b:a", "128k", "-movflags", "+faststart", outa)
                wav = G.read_audio(cid)
            else:
                wp = os.path.join(ROOT, d, cid + ".wav")
                CD.ff("-i", wp, "-t", "10", "-ac", "1", "-ar", "44100", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", outa)
                wav = sf.read(wp)[0]
            on[key] = onsets(wav)
            scores[key] = CD.f1(on[key], gt)
        mats = sorted({m for m in matmap[cid] if m != "None"})
        clips.append({"n": n, "cid": cid, "mats": mats, "gt": [round(float(x), 4) for x in gt],
                      "onsets": {kk: [round(float(x), 4) for x in v] for kk, v in on.items()},
                      "scores": {kk: round(float(v), 3) for kk, v in scores.items()}})
        print(cid, {kk: round(v, 2) for kk, v in scores.items()})
    print(f"pool {pool} clips, ImpactFormer highest on {best}")
    return {"clips": clips, "n_pool": pool, "n_best": best}


def matched(pred, gt, tol=0.05):
    m = M.match_onsets(np.asarray(pred, float), np.asarray(gt, float), tol)
    ok = np.zeros(len(pred), bool)
    if len(m):
        ok[m[:, 0]] = True
    return [bool(x) for x in ok]


def snippet(path, start_marker, end_marker):
    src = open(os.path.join(ROOT, path), encoding="utf-8").read()
    a = src.index(start_marker)
    b = src.index(end_marker, a)
    return src[a:b].rstrip() + "\n"


def main():
    keep = {".vercel", ".env.local", ".gitignore"}            # Vercel link files: not part of the site, never deleted
    if os.path.isdir(OUT):
        for f in os.listdir(OUT):
            if f in keep:
                continue
            q = os.path.join(OUT, f)
            shutil.rmtree(q) if os.path.isdir(q) else os.remove(q)
    for d in ("media", "img"):
        os.makedirs(os.path.join(OUT, d))
    # media: the listening-demo clips (cut from the source video and each system's generated audio) and edit videos
    clips_meta = build_demo_clips()
    for v in ("base", "remove", "shift", "decay"):
        shutil.copy2(os.path.join(ROOT, "notebooks/guide_demo/media", f"edit_{v}.mp4"), os.path.join(OUT, "media", f"edit_{v}.mp4"))
    # figures
    for f in ["fig_tolerance_thesis", "fig_decay", "fig_example", "fig_kshot", "fig_audit", "fig_frame_offsets",
              "fig_loophole"]:
        shutil.copy2(os.path.join(ROOT, "paper/figs", f + ".png"), os.path.join(OUT, "img", f + ".png"))
    shutil.copy2(os.path.join(ROOT, "notebooks/guide_demo/img/final.png"), os.path.join(OUT, "img", "final.png"))
    shutil.copy2(os.path.join(ROOT, "assets/banner.png"), os.path.join(OUT, "img", "og.png"))   # link preview
    # demo data
    pz = np.load(os.path.join(ROOT, "results/job2b/results_small/runs/v2_envformer_full_s0/preds_test.npz"))
    ids = [str(i) for i in pz["ids"]]
    from foleyscore import rms as R
    clips = []
    for c in clips_meta["clips"]:
        cont = np.clip(pz["gt_cont"][ids.index(c["cid"])].astype(float), 0, None)       # real loudness, 1250 steps
        loud = np.asarray(R.mu_law(cont), float).reshape(250, 5).max(1)                   # 250 points (40 ms), keep peaks
        clips.append({"n": c["n"], "cid": c["cid"], "mats": c["mats"], "gt": c["gt"], "scores": c["scores"],
                      "loud": [round(float(v), 3) for v in loud],
                      "onsets": c["onsets"], "ok": {k: matched(v, c["gt"]) for k, v in c["onsets"].items()}})
    data = {"clips": clips, "nPool": clips_meta["n_pool"], "nBest": clips_meta["n_best"]}

    # code snippets (highlighted at build time; colours come from the page's tokens)
    fmt = HtmlFormatter(nowrap=True)
    code = {
        "renderer": highlight(snippet("foleyscore/models/envformer.py", "class EnvelopeRenderer", "# ------"), PythonLexer(), fmt),
        "votes": highlight(snippet("foleyscore/models/envformer.py", "    def aggregate_votes", "    # ------"), PythonLexer(), fmt),
        "events": highlight(snippet("foleyscore/models/envformer.py", "        if self.use_events:\n            ev = ",
                                    "        if vid_t is None:\n            z ="), PythonLexer(), fmt),
    }
    tpl = open(os.path.join(ROOT, "tools", "website_template.html"), encoding="utf-8").read()
    page = tpl.replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
    for k, v in code.items():
        page = page.replace(f"<!--__CODE_{k.upper()}__-->", v)
    open(os.path.join(OUT, "index.html"), "w", encoding="utf-8").write(standalone(page))
    open(os.path.join(OUT, ".nojekyll"), "w").close()          # GitHub Pages: serve every file as it is
    files = sorted(os.path.relpath(os.path.join(d, f), OUT).replace(os.sep, "/")
                   for d, _, fs in os.walk(OUT) if ".vercel" not in d for f in fs if f not in ("index.html", ".nojekyll", ".env.local", ".gitignore"))
    size = sum(os.path.getsize(os.path.join(OUT, f)) for f in files) + os.path.getsize(os.path.join(OUT, "index.html"))
    print(f"wrote {OUT}: {len(files)} assets, {size / 1e6:.1f} MB total, index.html {os.path.getsize(os.path.join(OUT, 'index.html')) / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
