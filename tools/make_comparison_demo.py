"""Comparison demo for the guide: notebooks/comparison_demo/index.html (+ media/). Open index.html in Chrome or Edge.

For a few test clips, one silent video and one soundtrack per system; the page switches soundtracks live while the video
plays, and a timeline shows where each system's hits land against the human hit labels.

Clip choice (fixed rule, not hand-picked): among the 240 generated test clips with at least 6 labelled hits, the clips at
the 20th, 40th, 50th, 60th and 80th percentile of our audio's F1@50 ms.

    python tools/make_comparison_demo.py
"""
from __future__ import annotations

import html
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

import analyze_runs as A  # noqa: E402
import guide_demo as G  # noqa: E402
from foleyscore import metrics as M  # noqa: E402
from foleyscore import targets as T  # noqa: E402

OUT = os.path.join(ROOT, "notebooks", "comparison_demo")
MEDIA = os.path.join(OUT, "media")
TOL = 0.05
# key, label, folder (None = real recording), colour
SYSTEMS = [("real", "Real recording", None, "#6b6a66"),
           ("ours", "ImpactFormer (ours)", "results/job6/results_gen6a/gen/full", "#2a78d6"),
           ("vf", "Video-Foley", "results/job5/gen/vf", "#eb6834"),
           ("rewas", "ReWaS-style", "results/job6/results_gen6a/gen/rewas", "#1baf7a"),
           ("mm", "MMAudio", "results/job6/results_mm/gen/mmaudio", "#6250d6")]
E = html.escape


def ff(*args):
    subprocess.run([G.ffmpeg(), "-v", "error", "-y", *args], check=True)


def f1(pred, gt, tol=TOL):
    tp = len(M.match_onsets(pred, gt, tol))
    return 2 * tp / max(len(pred) + len(gt), 1)


def matched_flags(pred, gt, tol=TOL):
    m = M.match_onsets(pred, gt, tol)
    ok = np.zeros(len(pred), bool)
    if len(m):
        ok[m[:, 0]] = True
    return ok


def timeline_svg(cid, gt, onsets):
    """One row per system: ticks at detected hits (solid = within 50 ms of a labelled hit, faint = extra hit)."""
    L, W, rh = 190, 1000, 34
    rows = [("Human hit labels", gt, None, "#141413")] + [(lab, onsets[k], matched_flags(onsets[k], gt), col)
                                                        for k, lab, _, col in SYSTEMS if k != "real"]
    H = rh * len(rows) + 26
    s = [f'<svg class="tl" viewBox="0 0 {L + W + 10} {H}" role="img" aria-label="hit timeline for {E(cid)}">']
    for sec in range(11):
        x = L + sec * W / 10
        s.append(f'<line x1="{x}" y1="0" x2="{x}" y2="{H - 22}" class="grid"/>'
                 f'<text x="{x}" y="{H - 6}" class="ax">{sec}s</text>')
    for i, (lab, t, ok, col) in enumerate(rows):
        y0 = i * rh + 4
        s.append(f'<text x="{L - 10}" y="{y0 + rh / 2 + 1}" class="lab">{E(lab)}</text>')
        s.append(f'<rect x="{L}" y="{y0}" width="{W}" height="{rh - 8}" class="lane"/>')
        for j, tt in enumerate(t):
            if not 0 <= tt <= 10:
                continue
            x = L + tt * W / 10
            if ok is None or ok[j]:
                s.append(f'<rect x="{x - 1.5}" y="{y0 + 2}" width="3" height="{rh - 12}" rx="1" fill="{col}"/>')
            else:
                s.append(f'<rect x="{x - 1}" y="{y0 + 8}" width="2" height="{rh - 24}" fill="{col}" opacity="0.35"/>')
    s.append(f'<line class="playhead" x1="{L}" y1="0" x2="{L}" y2="{H - 22}"/></svg>')
    return "".join(s)


def main():
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(MEDIA)
    run = os.path.join(ROOT, "results/job2b/results_small/runs/v2_envformer_full_s0")
    dt = A.load_preds(os.path.join(run, "preds_test.npz"))
    gtmap = {str(i): g for i, g in zip(dt["ids"], dt["gt_list"])}
    matmap = {str(i): m for i, m in zip(dt["ids"], dt["mats"])}
    ours_dir = os.path.join(ROOT, SYSTEMS[1][2])
    cand = []
    for f in sorted(os.listdir(ours_dir)):
        cid = f[:-4]
        g = gtmap.get(cid)
        if g is None or len(g) < 6:
            continue
        on = np.asarray(T.detect_onsets(sf.read(os.path.join(ours_dir, f))[0].astype(np.float32)), float)
        cand.append((f1(on, g), cid))
    cand.sort()
    picks = []
    for q in (0.2, 0.4, 0.5, 0.6, 0.8):
        cid = cand[int(round(q * (len(cand) - 1)))][1]
        if cid not in picks:
            picks.append(cid)
    print("clips:", picks, "from", len(cand))

    clips = []
    for n, cid in enumerate(picks):
        rec, k = cid.rsplit("_", 1)
        src = os.path.join(G.VIDEO_DIR, rec + "_denoised.mp4")
        ff("-ss", f"{int(k) * 10:.3f}", "-t", "10", "-i", src, "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", os.path.join(MEDIA, f"c{n}_video.mp4"))
        gt = gtmap[cid]
        onsets, scores = {}, {}
        for key, lab, d, col in SYSTEMS:
            outa = os.path.join(MEDIA, f"c{n}_{key}.m4a")
            if d is None:
                ff("-ss", f"{int(k) * 10:.3f}", "-t", "10", "-i", src, "-vn", "-ac", "1", "-ar", "44100", "-c:a", "aac",
                   "-b:a", "128k", outa)
                wav = G.read_audio(cid)
            else:
                wp = os.path.join(ROOT, d, cid + ".wav")
                ff("-i", wp, "-t", "10", "-ac", "1", "-ar", "44100", "-c:a", "aac", "-b:a", "128k", outa)
                wav = sf.read(wp)[0].astype(np.float32)
            on = np.asarray(T.detect_onsets(wav), float)
            onsets[key] = on[on < 10]
            scores[key] = f1(onsets[key], gt)
        mats = sorted({m for m in matmap[cid] if m != "None"})
        clips.append({"n": n, "cid": cid, "gt": gt, "onsets": onsets, "scores": scores, "mats": mats})
        print(cid, {k: round(v, 2) for k, v in scores.items()})
    import json
    json.dump({"n_pool": len(cand), "clips": [{"n": c["n"], "cid": c["cid"], "mats": c["mats"],
                                                "gt": [round(float(x), 4) for x in c["gt"]],
                                                "onsets": {k: [round(float(x), 4) for x in v] for k, v in c["onsets"].items()},
                                                "scores": {k: round(float(v), 3) for k, v in c["scores"].items()}}
                                               for c in clips]},
              open(os.path.join(OUT, "clips.json"), "w"), indent=1)
    write_html(clips, len(cand))


CSS = """
:root{--bg:#f7f7f5;--surface:#fff;--ink:#141413;--ink2:#52514e;--muted:#8a8984;--line:#e4e3df;--accent:#2a78d6;--soft:#e8f1fc;
--lane:#f3f2ee;--shadow:0 1px 2px rgba(0,0,0,.05),0 2px 8px rgba(0,0,0,.04)}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--surface:#1f1f1e;--ink:#f0efec;--ink2:#c3c2b7;--muted:#8a8984;--line:#33332f;
--accent:#5b9bec;--soft:#1d2a3a;--lane:#262624;--shadow:none}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 "Segoe UI",system-ui,-apple-system,Roboto,sans-serif}
.wrap{max-width:1180px;margin:0 auto;padding:34px 24px 70px}
h1{font-size:28px;line-height:1.25;margin:0 0 6px}h2{font-size:20px;margin:0}.kicker{color:var(--accent);font-weight:600;font-size:13px;
letter-spacing:.04em;text-transform:uppercase}.lead{color:var(--ink2);max-width:86ch;margin:6px 0 18px}
.how{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px;margin:18px 0 26px}
.how div{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:12px 14px;box-shadow:var(--shadow);font-size:14px}
.how b{color:var(--accent)}
table.sum{border-collapse:collapse;width:100%;background:var(--surface);border:1px solid var(--line);border-radius:12px;overflow:hidden;
font-size:14px;margin:8px 0 30px}.sum th,.sum td{padding:9px 12px;border-bottom:1px solid var(--line);text-align:right}
.sum th:first-child,.sum td:first-child{text-align:left}.sum thead th{background:var(--soft)}.sum tr.ours td{font-weight:600;background:var(--soft)}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:8px;vertical-align:middle}
.clip{background:var(--surface);border:1px solid var(--line);border-radius:14px;box-shadow:var(--shadow);padding:18px 20px;margin:0 0 26px}
.clip header{display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap;margin-bottom:12px}
.clip header span{color:var(--ink2);font-size:13.5px}
.row{display:grid;grid-template-columns:minmax(0,1.45fr) minmax(250px,1fr);gap:18px;align-items:start}
video{width:100%;border-radius:10px;background:#000;display:block;aspect-ratio:456/256}
.btns{display:grid;gap:8px}.btn{display:flex;justify-content:space-between;align-items:center;gap:10px;width:100%;padding:10px 12px;
border:1px solid var(--line);border-radius:10px;background:var(--bg);color:var(--ink);font:inherit;cursor:pointer;text-align:left}
.btn:hover{border-color:var(--accent)}.btn.on{border-color:var(--c);box-shadow:inset 4px 0 0 var(--c);background:var(--surface)}
.btn .k{color:var(--muted);font-size:12px;margin-right:8px}.btn .f{font-variant-numeric:tabular-nums;color:var(--ink2);font-size:13.5px}
.ctrl{display:flex;gap:8px;margin-top:4px}.ctrl button{flex:1;padding:9px;border-radius:10px;border:1px solid var(--line);background:var(--accent);
color:#fff;font:inherit;font-weight:600;cursor:pointer}.ctrl button.sec{background:var(--bg);color:var(--ink)}
.hint{color:var(--muted);font-size:12.5px;margin-top:6px}
svg.tl{width:100%;height:auto;margin-top:14px;display:block}svg .lane{fill:var(--lane)}svg .grid{stroke:var(--line);stroke-width:1}
svg .ax{fill:var(--muted);font-size:14px;text-anchor:middle}svg .lab{fill:var(--ink2);font-size:16px;text-anchor:end;dominant-baseline:middle}
svg .playhead{stroke:#e34948;stroke-width:2}
.legend{color:var(--ink2);font-size:13px;margin-top:6px}.note{color:var(--ink2);font-size:13.5px;max-width:90ch}
@media (max-width:820px){.row{grid-template-columns:1fr}.wrap{padding:22px 16px 60px}}
"""

JS = """
const clips=[...document.querySelectorAll('.clip')];let active=null;
clips.forEach(c=>{
  const v=c.querySelector('video'),btns=[...c.querySelectorAll('.btn')],ph=c.querySelector('.playhead');
  const L=190,W=1000;
  // one preloaded audio element per soundtrack, so switching is instant and stays in sync with the picture
  const tracks=btns.map(b=>{const a=new Audio();a.preload='auto';a.src=b.dataset.src;return a;});
  let cur=1;
  const sync=a=>{if(Math.abs(a.currentTime-v.currentTime)>0.05)a.currentTime=v.currentTime;};
  function pick(i){cur=i;btns.forEach((x,j)=>x.classList.toggle('on',j===i));
    tracks.forEach((a,j)=>{if(j!==i)a.pause();});const a=tracks[i];sync(a);if(!v.paused)a.play().catch(()=>{});}
  btns.forEach((b,i)=>b.addEventListener('click',()=>{active=c;pick(i);}));
  v.addEventListener('play',()=>{clips.forEach(o=>{if(o!==c)o.querySelector('video').pause();});active=c;
    const a=tracks[cur];sync(a);a.play().catch(()=>{});});
  v.addEventListener('pause',()=>tracks.forEach(a=>a.pause()));
  v.addEventListener('seeked',()=>sync(tracks[cur]));
  v.addEventListener('timeupdate',()=>{if(!v.paused&&Math.abs(tracks[cur].currentTime-v.currentTime)>0.08)tracks[cur].currentTime=v.currentTime;
    const x=L+Math.min(v.currentTime,10)*W/10;ph.setAttribute('x1',x);ph.setAttribute('x2',x);});
  c.querySelector('.play').addEventListener('click',()=>{active=c;if(v.paused){if(v.ended)v.currentTime=0;v.play();}else v.pause();});
  c.querySelector('.restart').addEventListener('click',()=>{active=c;v.currentTime=0;v.play();});
  c._tracks=tracks;
  pick(1);
});
document.addEventListener('keydown',e=>{if(!active)active=clips[0];const n=parseInt(e.key);const btns=[...active.querySelectorAll('.btn')];
  if(n>=1&&n<=btns.length){btns[n-1].click();e.preventDefault();}
  if(e.code==='Space'){active.querySelector('.play').click();e.preventDefault();}});
"""


def write_html(clips, n_pool):
    import pandas as pd
    def md_table(path):
        rows, on, cols = [], False, None
        for l in open(path, encoding="utf-8"):
            if l.startswith("| condition"):
                on, cols = True, [x.strip() for x in l.strip().strip("|").split("|")]
                continue
            if on:
                if not l.startswith("|"):
                    break
                if set(l.strip()) <= set("|-"):
                    continue
                rows.append([x.strip() for x in l.strip().strip("|").split("|")])
        return pd.DataFrame(rows, columns=cols).set_index("condition")
    tim = md_table(os.path.join(ROOT, "results/job6/analysis/report.md"))
    qual = md_table(os.path.join(ROOT, "results/quality/report.md"))
    srow = [("ours", "full", "ImpactFormer (ours)"), ("vf", "vf", "Video-Foley"), ("rewas", "rewas", "ReWaS-style"),
            ("mm", "mmaudio", "MMAudio")]
    col = {k: c for k, _, _, c in SYSTEMS}
    sumh = ['<table class="sum"><thead><tr><th>system (240 test clips)</th><th>hits within 25 ms (F1)</th>'
            '<th>hits within 50 ms (F1)</th><th>loudness error E-L1 ↓</th><th>audio quality FAD ↓</th></tr></thead><tbody>']
    for k, cond, lab in srow:
        cls = ' class="ours"' if k == "ours" else ""
        sumh.append(f'<tr{cls}><td><span class="dot" style="background:{col[k]}"></span>{E(lab)}</td>'
                    f'<td>{tim.loc[cond, "F1@25 (labels)"]}</td><td>{tim.loc[cond, "F1@50 (labels)"]}</td>'
                    f'<td>{tim.loc[cond, "E-L1 (evaluate_v2s)"]}</td><td>{float(qual.loc[cond, "FAD"]):.1f}</td></tr>')
    sumh.append("</tbody></table>")
    cards = []
    for c in clips:
        n = c["n"]
        btns = []
        for i, (k, lab, d, colr) in enumerate(SYSTEMS):
            score = "" if k == "real" else f'F1@50 {c["scores"][k]:.2f}'
            btns.append(f'<button class="btn" style="--c:{colr}" data-src="media/c{n}_{k}.m4a"><span><span class="k">{i + 1}</span>'
                        f'<span class="dot" style="background:{colr}"></span>{E(lab)}</span><span class="f">{score}</span></button>')
        mats = ", ".join(c["mats"]) or "—"
        cards.append(f"""<section class="clip" id="clip{n}"><header><h2>Clip {n + 1} · {E(c['cid'])}</h2>
<span>{len(c['gt'])} labelled hits · materials: {E(mats)}</span></header>
<div class="row"><div><video src="media/c{n}_video.mp4" controls muted playsinline preload="auto"></video></div>
<div class="btns">{''.join(btns)}<div class="ctrl"><button class="play">Play / pause</button><button class="restart sec">Restart</button></div>
<div class="hint">Switch soundtrack while the video plays: click a row or press 1–5. Space = play / pause. The sound comes from these buttons, not the video’s speaker icon.</div></div></div>
{timeline_svg(c['cid'], c['gt'], c['onsets'])}
</section>""")
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ImpactFormer Comparison Demo</title><style>{CSS}</style></head><body><div class="wrap">
<div class="kicker">ImpactFormer · comparison demo</div>
<h1>Same video, different soundtracks: which one hits on time?</h1>
<p class="lead">Each clip is a Greatest Hits test video the models never saw. Watch the drumstick and switch between the real recording, our
model, Video-Foley, a ReWaS-style regressor and MMAudio. ImpactFormer, Video-Foley and ReWaS-style all use <b>Video-Foley's own audio
generator with the same prompt and the same random seed</b> — only the predicted loudness curve differs. MMAudio is a state-of-the-art
end-to-end model (better sound, weaker timing).</p>
<div class="how"><div><b>1.</b> Press <b>Play</b> on a clip.</div><div><b>2.</b> Switch soundtracks while it plays (click, or keys 1–5); the
picture keeps running.</div><div><b>3.</b> Under the video, each row marks the hits found in that soundtrack: <b>solid</b> = within 50 ms of a
human-labelled hit, <b>faint</b> = extra hit. The red line follows the video.</div></div>
{''.join(sumh)}
{''.join(cards)}
<p class="note"><b>How the clips were chosen.</b> Not hand-picked: among the {n_pool} generated test clips with at least 6 labelled hits, these are
the clips at the 20th, 40th, 50th, 60th and 80th percentile of our audio's hit-timing score (F1 within 50 ms), so the set shows typical, weaker
and stronger cases. Hits in each soundtrack are found with the same automatic onset detector for every system. The table above is computed on
all 240 clips.</p>
</div><script>{JS}</script></body></html>"""
    open(os.path.join(OUT, "index.html"), "w", encoding="utf-8").write(page)
    print("wrote", os.path.join(OUT, "index.html"))


if __name__ == "__main__":
    main()
