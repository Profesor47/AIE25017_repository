"""Write kaggle/01_gh_features.ipynb and kaggle/02_train_stage1.ipynb.

The notebooks find their inputs by content (not by dataset name), so they work
whatever the Kaggle datasets are called and wherever Kaggle mounts them.
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n")}


SETUP = r'''
import glob, os, re, shutil, subprocess, sys
# Code: the Kaggle Dataset made from dist/foleyscore-code.zip (any name). Other inputs (e.g. a
# previous job's output) may hold older copies, so use the copy with the highest __version__.
def _ver(p):
    m = re.search(r'__version__\s*=\s*"([^"]+)"', open(p, encoding='utf-8').read())
    return tuple(int(x) for x in m.group(1).split('.')) if m else (0,)
pkg = sorted(glob.glob('/kaggle/input/**/foleyscore/__init__.py', recursive=True), key=_ver)
assert pkg, 'attach the foleyscore-code dataset (Add Input)'
CODE = '/kaggle/working/code'
shutil.rmtree(CODE, ignore_errors=True)
shutil.copytree(os.path.dirname(os.path.dirname(pkg[-1])), CODE)
os.chdir(CODE); sys.path.insert(0, CODE)
print('code version', '.'.join(map(str, _ver(pkg[-1]))), 'from', os.path.dirname(os.path.dirname(pkg[-1])))
'''

FIND_CLIPS = r'''
import numpy as np
def clips_version(d):
    """2 = true frame times (Job 1b, has vid_t), 1 = old fps=30 pipeline."""
    f = next((x for x in sorted(os.listdir(d)) if x.endswith('.npz') and '.tmp' not in x), None)
    if f is None:
        return 0
    with np.load(os.path.join(d, f)) as z:
        return 2 if 'vid_t' in z.files else 1

def find_clips(root='/kaggle/input', version=None):
    """Folder named 'clips' with the most .npz files (a Job 1 output), optionally of one data version."""
    best, n_best = None, 0
    for dp, _, fs in os.walk(root, followlinks=True):
        n = sum(f.endswith('.npz') for f in fs)
        if os.path.basename(dp) == 'clips' and n > n_best and (version is None or clips_version(dp) == version):
            best, n_best = dp, n
    return best
'''

NB1 = [
    md(r'''
# Job 1b · Greatest Hits → Stage-1 features with true frame times (data version 2)
**Settings (right panel):** Accelerator **GPU T4 x1**, **Internet ON** (needed for pip + model weights).
**Inputs (Add Input):** **foleyscore-code** (the new zip) and your **Greatest Hits** dataset. Do **not** attach the old **gh-feats**.

What changed from Job 1: every real video frame (29.97 fps) is kept once with its true time, instead of
ffmpeg's fps=30 resampling (which shifted frames by up to 30 ms and repeated some). Synchformer gets the
real frame nearest to each 1/25 s and its token times are saved too.

1. Run the cells one by one down to the smoke test (about 5–10 min). Check: ~973/973 recordings found; 3 clips printed with `vid_t` starting 0–33 ms and spaced 33.37 ms.
2. Then **Save Version → Save & Run All (Commit)** (about 2–3 h for 2,944 clips).
3. When it finishes: open the version → **Output** → **New Dataset** → name it **gh-feats-v2**.

The job is resumable: if it stops early, attach the partial **gh-feats-v2** as an extra input and run again.
'''),
    code(r'''
!nvidia-smi
!df -h /kaggle/working /tmp
'''),
    code(SETUP),
    code(r'''
# Synchformer code from MMAudio, without touching Kaggle's torch install
!pip install -q --no-deps git+https://github.com/hkchengrex/MMAudio.git
!pip install -q omegaconf einops
import torch, timm; print(torch.__version__, timm.__version__, torch.cuda.is_available())

from foleyscore.data import greatest_hits as GH
VIDEO_DIR = GH.find_video_dir('/kaggle/input')   # most *_denoised.mp4; prefers the 256-px copy
need = {GH.recording_of(c) for s in ['train', 'test'] for c, _ in GH.read_split(GH.DEFAULT_LIST_DIR, s)}
have_v = {f.split('_')[0] for f in os.listdir(VIDEO_DIR) if f.endswith('_denoised.mp4')}
have_t = {f.split('_')[0] for f in os.listdir(VIDEO_DIR) if f.endswith('_times.txt')}
print(f'needed recordings: {len(need)} | videos found {len(need & have_v)} | hit labels found {len(need & have_t)}')
'''),
    code(r'''
# Smoke test: 3 test clips into a scratch folder (also times the per-clip cost)
import time; t0 = time.time()
!python kaggle/gh_prepare.py --video_dir {VIDEO_DIR} --out /tmp/debug --splits test --limit 3 --streams fdiff dino sync --timing native
print(f'{time.time() - t0:.0f} s for 3 clips incl. model downloads')
import numpy as np
for f in sorted(glob.glob('/tmp/debug/clips/*.npz')):
    z = np.load(f)
    print(os.path.basename(f), {k: z[k].shape for k in ['fdiff', 'dino', 'sync', 'rms_cls', 'ev_y', 'vid_t', 'sync_t']},
          '| human hits', len(z['gt_onsets']), '| auto events', int(z['ev_y'].sum()), '|', str(z['text_prompt'])[:60])
    print('   vid_t first', np.round(z['vid_t'][:3], 4), 'spacing ms', round(float(np.diff(z['vid_t'][:int(z['n_vid'])]).mean()) * 1000, 2),
          '| sync_t first', np.round(z['sync_t'][:2], 4))
'''),
    code(FIND_CLIPS + r'''
# Resume support: reuse clips from a previous partial Job 1b run if attached (version 2 only)
prev = find_clips(version=2)
os.makedirs('/kaggle/working/gh_feats/clips', exist_ok=True)
if prev:
    print('resuming from', prev)
    !cp -n {prev}/*.npz /kaggle/working/gh_feats/clips/ 2>/dev/null; echo copied
'''),
    code(r'''
# Full job: all 2,944 clips (train + test), ~0.3 MB each
!python kaggle/gh_prepare.py --video_dir {VIDEO_DIR} --out /kaggle/working/gh_feats --streams fdiff dino sync --timing native --time_budget_h 11
'''),
    code(r'''
files = sorted(glob.glob('/kaggle/working/gh_feats/clips/*.npz'))
print(len(files), 'of 2944 clips;', round(sum(os.path.getsize(f) for f in files) / 1e9, 2), 'GB')
shutil.rmtree('/kaggle/working/code', ignore_errors=True)   # keep the output dataset clean
'''),
]

NB2 = [
    md(r'''
# Job 2b · Train all Stage-1 models with seeds (true frame times)
**Settings:** Accelerator **GPU T4 x2** (two runs at once; ~7.5 h). With **GPU T4 x1** set `PART = 'A'`, then run again with `PART = 'B'` (~7–8 h each). Internet OFF is fine.
**Inputs:** **foleyscore-code** (new zip), **gh-feats-v2** (Job 1b) and the old **gh-feats** (Job 1, for the old-vs-new timing comparison).

Each run writes `runs/<name>/results.json` and `preds_val.npz` / `preds_test.npz` (all predictions, for offline analysis).
At the end, download only **`results_small.zip`** (a few hundred MB at most; no model weights) and unzip it into `results/job2b`.
If a session stops early: attach this notebook's output as an extra input and run again; finished runs are copied, not repeated.

**Job 2c (4 Nov):** `PART = 'C'` runs 5 short extra runs (ReWaS with checkpoint chosen on active steps, 3 seeds; frame-vote model seeds 1 and 2). T4 x2, about 2 h. Download `results_small.zip`, rename it `results_small_C.zip`, unzip into `results/job2b`.

**Job 2d (5 Nov):** `PART = 'D'` runs 3 ReWaS runs (about 30 min each) with the checkpoint chosen on active-step ±3 dB accuracy. In Job 2c, active-step E-L1 picked a flat epoch-5 model in 2 of 3 seeds. T4 x2, about 1 h. Download `results_small.zip`, rename it `results_small_D.zip`, unzip into `results/job2b`.
'''),
    code(SETUP),
    code(FIND_CLIPS + r'''
DATA_V2, DATA_V1 = find_clips(version=2), find_clips(version=1)
assert DATA_V2, 'attach gh-feats-v2 (output of Job 1b)'
print('v2 (true frame times):', DATA_V2, len(os.listdir(DATA_V2)), 'files')
print('v1 (old fps=30)      :', DATA_V1, len(os.listdir(DATA_V1)) if DATA_V1 else 'NOT ATTACHED - v1 runs will be skipped')
!python -m pytest tests/test_stage1.py -q -p no:warnings -k "not training_smoke"
import torch; print(torch.cuda.device_count(), 'GPU(s)')
'''),
    code(r'''
PART = 'D'            # 'A', 'B' (Job 2b), 'C' (Job 2c) done; 'D' = ReWaS selected on active ±3 dB (~1 h on T4 x2)
E, D, F, RW, V = ('configs/stage1_envformer.yaml', 'configs/stage1_envformer_dense.yaml',
                  'configs/stage1_envformer.yaml', 'configs/stage1_rewas.yaml', 'configs/stage1_video2rms.yaml')
NOVOTE, FRAME = ['model.args.use_votes=false'], ['model.args.use_votes=false', 'model.args.use_offset=false']
RS = ['data.resync=true']   # training sound targets re-synced per recording (timing audit), test untouched
# (name, config, data version, overrides, estimated minutes, part)
RUNS = [('v2_envformer_full_s0', E, 2, ['train.seed=0'], 33, 'A')]                           # + frame votes (ablation, 1 seed)
for s_ in (0, 1, 2):
    RUNS += [(f'v2_envformer_novote_s{s_}', E, 2, NOVOTE + [f'train.seed={s_}'], 33, 'A'),   # main model
             (f'v2_envformer_frame_s{s_}', E, 2, FRAME + [f'train.seed={s_}'], 32, 'A'),     # frame-level events (no sub-frame offset)
             (f'v2_envformer_resync_s{s_}', E, 2, NOVOTE + RS + [f'train.seed={s_}'], 33, 'A'),       # + re-synced training
             (f'v2_envformer_resyncframe_s{s_}', E, 2, FRAME + RS + [f'train.seed={s_}'], 32, 'A'),  # frame-level, re-synced
             (f'v2_envformer_dense_s{s_}', D, 2, [f'train.seed={s_}'], 30, 'B'),             # no event branch
             (f'v2_rewas_s{s_}', RW, 2, [f'train.seed={s_}'], 15, 'B'),                      # ReWaS-style baseline
             (f'v1_envformer_novote_s{s_}', E, 1, NOVOTE + [f'train.seed={s_}'], 33, 'B')]   # old frame times
RUNS += [('v2_v2rms_s123', V, 2, [], 220, 'B')]                                               # Video2RMS architecture
ACT = ['train.select_drop=target']   # pick the checkpoint on active steps (a near-silent model cannot game it)
RUNS += [(f'v2_rewasact_s{s_}', RW, 2, ACT + [f'train.seed={s_}'], 15, 'C') for s_ in (0, 1, 2)]   # ReWaS, fair selection
RUNS += [(f'v2_envformer_full_s{s_}', E, 2, [f'train.seed={s_}'], 33, 'C') for s_ in (1, 2)]       # votes: 3 seeds
# active-step E-L1 barely separates a flat early model from a trained one; accuracy does
ACC = ACT + ['train.select=acc_3db']
RUNS += [(f'v2_rewasacc_s{s_}', RW, 2, ACC + [f'train.seed={s_}'], 30, 'D') for s_ in (0, 1, 2)]   # ReWaS, selected on active ±3 dB
RUNS = [r for r in RUNS if PART == 'ALL' or r[5] == PART]
RUNS = [r for r in RUNS if (DATA_V2 if r[2] == 2 else DATA_V1)]
print(len(RUNS), 'runs,', sum(r[4] for r in RUNS), 'GPU-minutes')
'''),
    code(r'''
import json, queue, threading, time
OUT = '/kaggle/working/runs'
os.makedirs(OUT, exist_ok=True)
# copy runs finished in an earlier session (this notebook's output attached as input)
for f in glob.glob('/kaggle/input/**/runs/*/results.json', recursive=True):
    name = os.path.basename(os.path.dirname(f))
    if any(r[0] == name for r in RUNS) and not os.path.exists(f'{OUT}/{name}/results.json'):
        shutil.copytree(os.path.dirname(f), f'{OUT}/{name}', dirs_exist_ok=True); print('reused', name)

todo = sorted([r for r in RUNS if not os.path.exists(f'{OUT}/{r[0]}/results.json')], key=lambda r: -r[4])
q = queue.Queue()
for r in todo:
    q.put(r)
def worker(gpu):
    while True:
        try:
            name, cfg, ver, ov, est, _ = q.get_nowait()
        except queue.Empty:
            return
        data = DATA_V2 if ver == 2 else DATA_V1
        os.makedirs(f'{OUT}/{name}', exist_ok=True)
        cmd = ['python', '-m', 'foleyscore.train_stage1', '--config', cfg, '--data_root', data,
               '--out', f'{OUT}/{name}', *ov]
        t0 = time.time()
        with open(f'{OUT}/{name}/train.log', 'w') as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu)}).returncode
        print(f'[gpu {gpu}] {name}: {"ok" if rc == 0 else "FAILED rc=" + str(rc)} in {(time.time() - t0) / 60:.0f} min', flush=True)
n_gpu = max(1, torch.cuda.device_count())
threads = [threading.Thread(target=worker, args=(g,)) for g in range(n_gpu)]
[t.start() for t in threads]; [t.join() for t in threads]
'''),
    code(r'''
import pandas as pd, zipfile
rows = []
for f in sorted(glob.glob(f'{OUT}/*/results.json')):
    r = json.load(open(f)); name = os.path.basename(os.path.dirname(f))
    row = {'run': name, 'best_epoch': r.get('best_epoch'),
           **{f'off_{k}': v for k, v in r['test_argmax'].items() if k != 'n_clips'},
           **{f'active_{k}': v for k, v in r.get('test_argmax_active', {}).items() if k != 'n_clips'},
           **{f'curve_{k}': v for k, v in r['test_onsets_curve'].items() if k.startswith(('onset_f1', 'onset_med'))}}
    if 'test_onsets_event' in r:
        row.update({f'event_{k}': v for k, v in r['test_onsets_event'].items() if k.startswith(('onset_f1', 'onset_med'))})
    rows.append(row)
pd.set_option('display.max_columns', None)
df = pd.DataFrame(rows); df.to_csv('/kaggle/working/summary.csv', index=False)
for f in glob.glob(f'{OUT}/*/train.log'):
    if 'Traceback' in open(f).read():
        print('ERROR in', f); print(open(f).read()[-2000:])
with zipfile.ZipFile('/kaggle/working/results_small.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    z.write('/kaggle/working/summary.csv', 'summary.csv')
    for f in glob.glob(f'{OUT}/*/*'):
        if not f.endswith('.pt'):
            z.write(f, os.path.relpath(f, '/kaggle/working'))
print('results_small.zip', round(os.path.getsize('/kaggle/working/results_small.zip') / 1e6, 1), 'MB')
shutil.rmtree('/kaggle/working/code', ignore_errors=True)   # keep the output dataset clean
df
'''),
]


NB3 = [
    md(r'''
# Job 3 · Diagnostics for the Stage-1 results (no training)
**Settings:** GPU T4 (CPU also works, slower), Internet OFF is fine.
**Inputs (Add Input):**
1. **foleyscore-code** (the new zip, with `kaggle/diagnose.py`)
2. **gh-feats** (Job 1 output)
3. **Job 2's output**: Add Input → *Your Work* → your Job 2 notebook (or the **stage1-runs** dataset if you saved it). It must contain `runs/<name>/best.pt`.
4. Your **Greatest Hits** dataset (videos + `_times.txt`), the same one Job 1 used.

What it checks: (1) how far each video frame's real time is from the time we assumed (29.97 vs 30 fps),
(2) loudness scores under several scoring rules, (3) where the timing errors come from and how much exact
frame times would help, (4) decay time per material. Takes about 10–30 min.
Then download `/kaggle/working/diag` (report.md, report.json, offsets.npz, figures).
'''),
    code(SETUP),
    code(r'''
import glob
print('checkpoints:', sorted(glob.glob('/kaggle/input/**/runs/*/best.pt', recursive=True)))
print('clips folders:', [d for d in glob.glob('/kaggle/input/**/clips', recursive=True)][:3])
from foleyscore.data import greatest_hits as GH
print('videos:', GH.find_video_dir('/kaggle/input'))
'''),
    code(r'''
# Quick test on 20 val + 20 test clips first (about 1 min)
!python kaggle/diagnose.py --limit 20 --out /tmp/diag_test 2>&1 | tail -25
'''),
    code(r'''
# Full run: all 211 val + 732 test clips
!python kaggle/diagnose.py --out /kaggle/working/diag
'''),
    code(r'''
from IPython.display import Markdown, Image, display
display(Markdown(open('/kaggle/working/diag/report.md', encoding='utf-8').read()))
for f in sorted(glob.glob('/kaggle/working/diag/*.png')):
    display(Image(f))
shutil.rmtree('/kaggle/working/code', ignore_errors=True)   # keep the output small
'''),
]


NB4 = [
    md(r'''
# Job 4 · Video-Foley's released checkpoint, through Video-Foley's own pipeline
**Settings:** Accelerator **GPU T4 x2**, **Internet ON** (RAFT + BN-Inception weights, `yacs`).
**Inputs:** **foleyscore-code** (new zip), **Greatest Hits**, **video-foley-assets** (the folder with
`checkpoint_000500_Video2RMS.pt` and `opts.yml`) and **gh-feats-v2** (Job 1b, for the human labels).
Independent of Job 2b, so it can run at the same time from another session.

For each test clip (and our validation clips, used only to calibrate timing) it repeats Video-Foley's own
steps: their ffmpeg cut commands → RAFT optical flow → BN-Inception RGB + flow features → their Video2RMS.
Then it scores the checkpoint with **their evaluate.py** and with **our analysis** (same labels as our models).

1. Run down to the smoke test (~10 min). Check: 2 clips done, `tsn` shape (300, 2048), no FAILED lines.
2. **Save Version → Save & Run All** (~4–5 h on two GPUs; resumable: attach this notebook's output and run again).
3. Download **`results_vf.zip`** and unzip it into `results/job2b` (it adds `runs/vf_released`).
'''),
    code(SETUP),
    code(r'''
!pip install -q yacs torcheval
import torch; print(torch.__version__, torch.cuda.device_count(), 'GPU(s)')
from foleyscore.data import greatest_hits as GH
VIDEO_DIR = GH.find_video_dir('/kaggle/input')
ck = glob.glob('/kaggle/input/**/checkpoint_000500_Video2RMS.pt', recursive=True)
assert ck, 'attach video-foley-assets (checkpoint_000500_Video2RMS.pt)'
CKPT = os.path.dirname(ck[0]); assert os.path.exists(f'{CKPT}/opts.yml'), 'opts.yml must sit next to the checkpoint'
'''),
    code(FIND_CLIPS + r'''
FEATS = find_clips(version=2); assert FEATS, 'attach gh-feats-v2 (Job 1b output)'
OUT, WORK = '/kaggle/working/vf_feats', '/kaggle/working/vf_work'
os.makedirs(OUT, exist_ok=True)
# resume: reuse a previous Job 4 output if attached
for prev in glob.glob('/kaggle/input/**/vf_feats', recursive=True):
    print('resuming from', prev)
    !cp -rn {prev}/. {OUT}/
    pw = os.path.join(os.path.dirname(prev), 'vf_work', 'vf_layout')
    if os.path.isdir(pw):
        !mkdir -p {WORK} && cp -rn {pw} {WORK}/
print(VIDEO_DIR, CKPT, FEATS, len(os.listdir(OUT)), 'clips already done')
'''),
    code(r'''
# Smoke test: 2 clips on GPU 0
!python kaggle/vf_reference.py extract --gh_root {VIDEO_DIR} --feats_v2 {FEATS} --work /tmp/vf_smoke --out /tmp/vf_smoke_out --limit 2
for f in glob.glob('/tmp/vf_smoke_out/*.npz'):
    z = np.load(f); print(os.path.basename(f), z['tsn'].shape, 'frames', int(z['vf_n_frames']), 'hits', len(z['gt_onsets']))
'''),
    code(r'''
# Full extraction: one process per GPU, each takes every other clip
n = max(torch.cuda.device_count(), 1)
procs = []
for g in range(n):
    log = open(f'/kaggle/working/vf_extract_{g}.log', 'w')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
    procs.append(subprocess.Popen([sys.executable, 'kaggle/vf_reference.py', 'extract', '--gh_root', VIDEO_DIR,
                                   '--feats_v2', FEATS, '--work', WORK, '--out', OUT, '--shard', f'{g}/{n}'],
                                  stdout=log, stderr=subprocess.STDOUT, env=env))
import time
while any(p.poll() is None for p in procs):
    time.sleep(300)
    print(time.strftime('%H:%M'), len(os.listdir(OUT)), 'clips done', flush=True)
print('exit codes', [p.returncode for p in procs])
!grep -h "FAILED\|Error" /kaggle/working/vf_extract_*.log | head -20
'''),
    code(r'''
# Score: their evaluate.py + our predictions file for tools/analyze_runs.py
!python kaggle/vf_reference.py score --ckpt_dir {CKPT} --work {WORK} --out {OUT} --runs /kaggle/working/runs
!cd /kaggle/working && zip -qr results_vf.zip runs/vf_released vf_extract_*.log && ls -la results_vf.zip
shutil.rmtree('/kaggle/working/code', ignore_errors=True)
'''),
]


NB5 = [
    md(r'''
# Job 5 · Audio from Video-Foley's own generator (RMS-ControlNet), driven by different loudness curves
**Settings:** Accelerator **GPU T4 x2**, **Internet ON** (one small tokenizer download).
**Inputs:** **foleyscore-code** (zip version 2026.11.04.3 or newer) and **video-foley-assets**
(must contain `ControlNetstep300000.pth`, 4 GB). Nothing else: the loudness curves, prompts and seeds
are inside the code zip (`kaggle/job5_items.npz`).

880 generations, Video-Foley's settings (DDIM 200 steps, guidance 3.5, their text prompts):
240 test clips × {ground-truth curve, our ImpactFormer curve, Video-Foley's released Video2RMS curve},
same prompt and seed per clip, plus 40 clips × {base, remove one hit, move it 150 ms, 4× longer decay}.

1. Run down to the smoke test (~10 min). Check: `generator loaded; 0 weights not in the checkpoint`,
   one wav written, and the **s/item** number (expected 20–40 s on a T4).
2. **Save Version → Save & Run All** (~3–5 h on two GPUs; resumable: attach this notebook's output and run again).
3. Download **`results_gen.zip`** and unzip it into `results/job5`.
'''),
    code(SETUP),
    code(r'''
!pip install -q pytorch_lightning torchlibrosa ftfy braceexpand webdataset wget
import torch; print(torch.__version__, torch.cuda.device_count(), 'GPU(s)')
ck = glob.glob('/kaggle/input/**/ControlNetstep300000.pth', recursive=True)
assert ck, 'attach video-foley-assets with ControlNetstep300000.pth'
CKPT = ck[0]
OUT = '/kaggle/working/gen'
os.makedirs(OUT, exist_ok=True)
# resume: reuse wavs from a previous Job 5 output if attached
for prev in glob.glob('/kaggle/input/**/gen', recursive=True):
    if prev != OUT and glob.glob(prev + '/*/*.wav'):
        print('resuming from', prev)
        !cp -rn {prev}/. {OUT}/
print(CKPT, len(glob.glob(OUT + '/*/*.wav')), 'wavs already done')
'''),
    code(r'''
# Smoke test: 1 generation on GPU 0 (full 200 steps)
!python kaggle/vf_generate.py --ckpt {CKPT} --out /tmp/gen_smoke --limit 1 --only gt 2>&1 | grep -v "DDIM Sampler" | tail -6
import soundfile as sf
for f in glob.glob('/tmp/gen_smoke/*/*.wav'):
    w, sr = sf.read(f); print(f, round(len(w) / sr, 2), 's, peak', round(float(abs(w).max()), 3))
'''),
    code(r'''
# Full run: one process per GPU, each takes every other clip (all conditions of a clip together)
n = max(torch.cuda.device_count(), 1)
procs = []
for g in range(n):
    log = open(f'/kaggle/working/gen_{g}.log', 'w')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
    procs.append(subprocess.Popen([sys.executable, 'kaggle/vf_generate.py', '--ckpt', CKPT, '--out', OUT,
                                   '--shard', f'{g}/{n}', '--time_budget_h', '10.5'],
                                  stdout=log, stderr=subprocess.STDOUT, env=env))
import time
while any(p.poll() is None for p in procs):
    time.sleep(300)
    print(time.strftime('%H:%M'), len(glob.glob(OUT + '/*/*.wav')), 'of 880 wavs', flush=True)
print('exit codes', [p.returncode for p in procs])
!grep -h "Error\|Traceback" /kaggle/working/gen_*.log | head -20
!grep -h "s/item" /kaggle/working/gen_*.log | tail -2
'''),
    code(r'''
!cd /kaggle/working && zip -qr -0 results_gen.zip gen gen_*.log && ls -la results_gen.zip
shutil.rmtree('/kaggle/working/code', ignore_errors=True)
'''),
]


NB6A = [
    md(r'''
# Job 6a · More loudness curves through Video-Foley's generator
**Settings:** Accelerator **GPU T4 x2**, **Internet ON**.
**Inputs:** **foleyscore-code** (zip version 2026.11.05.1 or newer) and **video-foley-assets** (with
`ControlNetstep300000.pth`). Same generator, settings, clips, prompts and seeds as Job 5; the curves are in
`kaggle/job6_items.npz`:
- **full**: our final ImpactFormer (with frame votes)
- **rewas**: the ReWaS-style regressor, fairly selected (Job 2d)

480 generations, ~40 s each, so ~2.7 h on two GPUs. Independent of Job 6b, so the two can run at the same time.

1. Run down to the smoke test (~10 min). Check: `generator loaded; 0 weights not in the checkpoint`, one wav written.
2. **Save Version → Save & Run All** (resumable: attach this notebook's output and run again).
3. Download **`results_gen6a.zip`** and unzip it into `results/job6`.
'''),
    code(SETUP),
    code(r'''
!pip install -q pytorch_lightning torchlibrosa ftfy braceexpand webdataset wget
import torch; print(torch.__version__, torch.cuda.device_count(), 'GPU(s)')
ck = glob.glob('/kaggle/input/**/ControlNetstep300000.pth', recursive=True)
assert ck, 'attach video-foley-assets with ControlNetstep300000.pth'
CKPT, ITEMS, OUT = ck[0], 'kaggle/job6_items.npz', '/kaggle/working/gen'
os.makedirs(OUT, exist_ok=True)
# resume: reuse wavs of a previous Job 6a run if attached (only its own conditions)
for prev in glob.glob('/kaggle/input/**/gen', recursive=True):
    for c in ('full', 'rewas'):
        if os.path.isdir(f'{prev}/{c}'):
            print('resuming', c, 'from', prev)
            !mkdir -p {OUT}/{c} && cp -rn {prev}/{c}/. {OUT}/{c}/
print(CKPT, len(glob.glob(OUT + '/*/*.wav')), 'of 480 wavs already done')
'''),
    code(r'''
# Smoke test: 1 generation on GPU 0 (full 200 steps)
!python kaggle/vf_generate.py --items {ITEMS} --ckpt {CKPT} --out /tmp/gen_smoke --limit 1 --only full 2>&1 | grep -v "DDIM Sampler" | tail -6
import soundfile as sf
for f in glob.glob('/tmp/gen_smoke/*/*.wav'):
    w, sr = sf.read(f); print(f, round(len(w) / sr, 2), 's, peak', round(float(abs(w).max()), 3))
'''),
    code(r'''
# Full run: one process per GPU, each takes every other clip
n = max(torch.cuda.device_count(), 1)
procs = []
for g in range(n):
    log = open(f'/kaggle/working/gen6a_{g}.log', 'w')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
    procs.append(subprocess.Popen([sys.executable, 'kaggle/vf_generate.py', '--items', ITEMS, '--ckpt', CKPT,
                                   '--out', OUT, '--shard', f'{g}/{n}', '--time_budget_h', '10.5'],
                                  stdout=log, stderr=subprocess.STDOUT, env=env))
import time
while any(p.poll() is None for p in procs):
    time.sleep(300)
    print(time.strftime('%H:%M'), len(glob.glob(OUT + '/*/*.wav')), 'of 480 wavs', flush=True)
print('exit codes', [p.returncode for p in procs])
!grep -h "Error\|Traceback" /kaggle/working/gen6a_*.log | head -20
!grep -h "s/item" /kaggle/working/gen6a_*.log | tail -2
'''),
    code(r'''
!cd /kaggle/working && zip -qr -0 results_gen6a.zip gen gen6a_*.log && ls -la results_gen6a.zip
shutil.rmtree('/kaggle/working/code', ignore_errors=True)
'''),
]


NB6B = [
    md(r'''
# Job 6b · MMAudio on the same Greatest Hits test clips
**Settings:** Accelerator **GPU T4 x2**, **Internet ON** (MMAudio weights, about 10 GB, are downloaded to `/tmp`, so they are not saved with the output).
**Inputs:** **foleyscore-code** (zip version 2026.11.05.1 or newer) and **Greatest Hits** (the same 1.6 GB
256-px upload as Jobs 1b and 4).

MMAudio large_44k_v2 (CVPR 2025) makes sound straight from the silent video, with its demo settings (25 steps, CFG 4.5), 10 s, on the 240 test clips of Job 5, with the same seed per clip, under two conditions:
- **mmaudio**: video plus a clean label prompt (the same material and action words Video-Foley's generator gets)
- **mmaudio_notext**: video only

Each clip's video is cut without its audio. The output is resampled to 16 kHz and scaled to peak 0.8, the same post-processing Video-Foley's generator applies.
480 generations; expected 15–30 s each, so about 1–2 h on two GPUs. Can run at the same time as Job 6a.

1. Run down to the smoke test (~15 min including the downloads). Check: `MMAudio large_44k_v2 loaded`, one wav, and the **s/item** number.
2. **Save Version → Save & Run All** (resumable: attach this notebook's output and run again).
3. Download **`results_mm.zip`** and unzip it into `results/job6`.
'''),
    code(SETUP),
    code(r'''
!pip install -q av open_clip_torch colorlog torchdiffeq einops omegaconf timm
import torch; print(torch.__version__, torch.cuda.device_count(), 'GPU(s)')
from foleyscore.data import greatest_hits as GH
VIDEO_DIR = GH.find_video_dir('/kaggle/input')
import numpy as np
z = np.load('kaggle/job6_mmaudio.npz')
missing = [c for c in z['clip'] if not os.path.exists(os.path.join(VIDEO_DIR, str(c).rsplit('_', 1)[0] + '_denoised.mp4'))]
print(VIDEO_DIR, len(z['clip']), 'clips,', len(missing), 'videos missing'); assert not missing, missing[:5]
OUT, WEIGHTS = '/kaggle/working/gen', '/tmp/mmaudio_weights'
os.makedirs(OUT, exist_ok=True)
for prev in glob.glob('/kaggle/input/**/gen', recursive=True):
    for c in ('mmaudio', 'mmaudio_notext'):
        if os.path.isdir(f'{prev}/{c}'):
            print('resuming', c, 'from', prev)
            !mkdir -p {OUT}/{c} && cp -rn {prev}/{c}/. {OUT}/{c}/
print(len(glob.glob(OUT + '/*/*.wav')), 'of 480 wavs already done')
'''),
    code(r'''
# Smoke test on GPU 0: downloads all weights once (before the two GPU processes start), then 1 clip
!python kaggle/mmaudio_generate.py --video_dir {VIDEO_DIR} --out /tmp/mm_smoke --weights {WEIGHTS} --limit 2 2>&1 | grep -v "Warning\|warn(" | tail -8
import soundfile as sf
for f in glob.glob('/tmp/mm_smoke/*/*.wav'):
    w, sr = sf.read(f); print(f, round(len(w) / sr, 2), 's at', sr, 'Hz, peak', round(float(abs(w).max()), 3))
'''),
    code(r'''
# Full run: one process per GPU, each takes every other clip (both conditions of a clip together)
n = max(torch.cuda.device_count(), 1)
procs = []
import time
for g in range(n):
    log = open(f'/kaggle/working/gen6b_{g}.log', 'w')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
    procs.append(subprocess.Popen([sys.executable, 'kaggle/mmaudio_generate.py', '--video_dir', VIDEO_DIR, '--out', OUT,
                                   '--weights', WEIGHTS, '--shard', f'{g}/{n}', '--time_budget_h', '10.5'],
                                  stdout=log, stderr=subprocess.STDOUT, env=env))
    time.sleep(90)   # stagger the model loading (CPU memory)
while any(p.poll() is None for p in procs):
    time.sleep(300)
    print(time.strftime('%H:%M'), len(glob.glob(OUT + '/*/*.wav')), 'of 480 wavs', flush=True)
print('exit codes', [p.returncode for p in procs])
!grep -h "Error\|Traceback" /kaggle/working/gen6b_*.log | head -20
!grep -h "s/item" /kaggle/working/gen6b_*.log | tail -2
'''),
    code(r'''
!cd /kaggle/working && zip -qr -0 results_mm.zip gen gen6b_*.log && ls -la results_mm.zip
shutil.rmtree('/kaggle/working/code', ignore_errors=True)
'''),
]


def write(cells, name):
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                     "name": "python3"},
                                      "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    path = os.path.join(ROOT, "kaggle", name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print("wrote", path)


if __name__ == "__main__":
    write(NB1, "01_gh_features.ipynb")
    write(NB2, "02_train_stage1.ipynb")
    write(NB3, "03_diagnostics.ipynb")
    write(NB4, "04_vf_reference.ipynb")
    write(NB5, "05_vf_generate.ipynb")
    write(NB6A, "06a_vf_generate_more.ipynb")
    write(NB6B, "06b_mmaudio.ipynb")
