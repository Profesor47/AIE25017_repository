"""Build the project website (website/index.html + media/img/paper) from the project results.

    python tools/make_comparison_demo.py   # clips, soundtracks and clips.json (run first)
    python tools/make_website.py           # assembles website/ from tools/website_template.html

website/index.html is a complete static page: the site is served by GitHub Pages from the repository's
gh-pages branch, which holds the contents of website/ (see docs/WORKFLOW.md).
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
SITE_URL = "https://profesor47.github.io/EnvFormer/"
RESET = (":root{color-scheme:light;padding-top:env(safe-area-inset-top);padding-bottom:env(safe-area-inset-bottom)}"
         "body{margin:0;font:14px system-ui}img{max-width:100%}[hidden]{display:none!important}")
DESCRIPTION = ("EnvFormer predicts explicit sound events (onset, peak, decay) and loudness envelopes from silent video "
               "for well-timed video-to-Foley generation.")


def standalone(page: str) -> str:
    """Template = head part (title, fonts, style) + body markup. Wrap it in a complete HTML document."""
    head, body = page.split("</style>", 1)
    return ("<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
            "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1,viewport-fit=cover\">\n"
            f"<meta name=\"description\" content=\"{DESCRIPTION}\">\n"
            f"<link rel=\"canonical\" href=\"{SITE_URL}\">\n"
            f"<style>{RESET}</style>\n{head}</style>\n</head>\n<body>\n{body.lstrip()}\n</body>\n</html>\n")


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
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    for d in ("media", "img", "paper"):
        os.makedirs(os.path.join(OUT, d))
    # media: comparison clips and edit videos
    for f in os.listdir(os.path.join(CMP, "media")):          # .m4a soundtracks are MP4 audio: ship them as .mp4 (served type)
        shutil.copy2(os.path.join(CMP, "media", f), os.path.join(OUT, "media", f.replace(".m4a", ".mp4")))
    for v in ("base", "remove", "shift", "decay"):
        shutil.copy2(os.path.join(ROOT, "notebooks/guide_demo/media", f"edit_{v}.mp4"), os.path.join(OUT, "media", f"edit_{v}.mp4"))
    # figures
    for f in ["fig_tolerance_thesis", "fig_decay", "fig_example", "fig_kshot", "fig_audit", "fig_frame_offsets",
              "fig_loophole", "fig_edit"]:
        shutil.copy2(os.path.join(ROOT, "paper/figs", f + ".png"), os.path.join(OUT, "img", f + ".png"))
    shutil.copy2(os.path.join(ROOT, "notebooks/guide_demo/img/final.png"), os.path.join(OUT, "img", "final.png"))
    # paper pages as images (the viewer cannot open PDFs inside the page)
    pdf = os.path.join(ROOT, "paper_revised", "main.pdf")
    doc = fitz.open(pdf if os.path.exists(pdf) else os.path.join(ROOT, "paper", "main.pdf"))
    for i, page in enumerate(doc):
        page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0)).pil_save(os.path.join(OUT, "paper", f"p{i + 1}.jpg"), quality=82)
    n_pages = len(doc)

    # demo data
    cj = json.load(open(os.path.join(CMP, "clips.json")))
    pz = np.load(os.path.join(ROOT, "results/job2b/results_small/runs/v2_envformer_full_s0/preds_test.npz"))
    ids = [str(i) for i in pz["ids"]]
    from foleyscore import rms as R
    clips = []
    for c in cj["clips"]:
        cont = np.clip(pz["gt_cont"][ids.index(c["cid"])].astype(float), 0, None)       # real loudness, 1250 steps
        loud = np.asarray(R.mu_law(cont), float).reshape(250, 5).max(1)                   # 250 points (40 ms), keep peaks
        clips.append({"n": c["n"], "cid": c["cid"], "mats": c["mats"], "gt": c["gt"], "scores": c["scores"],
                      "loud": [round(float(v), 3) for v in loud],
                      "onsets": c["onsets"], "ok": {k: matched(v, c["gt"]) for k, v in c["onsets"].items()}})
    data = {"clips": clips, "nPool": cj["n_pool"], "paperPages": n_pages}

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
                   for d, _, fs in os.walk(OUT) for f in fs if f not in ("index.html", ".nojekyll"))
    size = sum(os.path.getsize(os.path.join(OUT, f)) for f in files) + os.path.getsize(os.path.join(OUT, "index.html"))
    print(f"wrote {OUT}: {len(files)} assets, {size / 1e6:.1f} MB total, index.html {os.path.getsize(os.path.join(OUT, 'index.html')) / 1e3:.0f} KB")


if __name__ == "__main__":
    main()
