"""Build docs/FoleyScore_Project_Handbook.docx (python tools/make_handbook.py), complete edition.

Run tools/handbook_figs.py first (figures + facts.json)."""
import json
import os
import re

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "docs", "handbook_figs")
OUT = os.path.join(ROOT, "docs", "FoleyScore_Project_Handbook.docx")
F = json.load(open(os.path.join(FIG, "facts.json")))
P_ = F["params"]

BLUE = RGBColor(0x1C, 0x5C, 0xAB)
BLUE2 = RGBColor(0x25, 0x6A, 0xBF)
INK = RGBColor(0x0B, 0x0B, 0x0B)
INK2 = RGBColor(0x52, 0x51, 0x4E)
HEAD_FILL = "DBE8F9"
NOTE_FILL = "F2F6FC"
WARN_FILL = "FDF3E7"
CODE_FILL = "F4F4F2"

doc = Document()
sec = doc.sections[0]
sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
for side in ("left_margin", "right_margin"):
    setattr(sec, side, Cm(2.0))
sec.top_margin, sec.bottom_margin = Cm(2.0), Cm(1.8)
TEXT_W = 17.0  # cm

st = doc.styles
st["Normal"].font.name = "Calibri"
st["Normal"].font.size = Pt(10.5)
st["Normal"].element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
st["Normal"].paragraph_format.space_after = Pt(5)
st["Normal"].paragraph_format.line_spacing = 1.12
for name, size, color in [("Heading 1", 17, BLUE), ("Heading 2", 13, BLUE2), ("Heading 3", 11, INK)]:
    s = st[name]
    s.font.name = "Calibri"
    s.font.size = Pt(size)
    s.font.bold = True
    s.font.color.rgb = color
    s.element.rPr.rFonts.set(qn("w:asciiTheme"), "") if False else None
    rf = s.element.rPr.rFonts
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rf.set(qn(a), "Calibri")
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rf.get(qn(a)) is not None:
            del rf.attrib[qn(a)]
    s.paragraph_format.space_before = Pt({"Heading 1": 18, "Heading 2": 12, "Heading 3": 9}[name])
    s.paragraph_format.space_after = Pt(5)
    s.paragraph_format.keep_with_next = True
for name in ("List Bullet", "List Bullet 2"):
    st[name].font.size = Pt(10.5)
    st[name].paragraph_format.space_after = Pt(2.5)


# ------------------------------------------------------------------ helpers
def shade(el, fill):
    pr = el.get_or_add_tcPr() if el.tag.endswith("}tc") else el.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    pr.append(shd)


TOKEN = re.compile(r"(\*\*.+?\*\*|`.+?`|\*[^*\s][^*]*?\*)")


def runs(par, text, size=None, color=None, bold=None):
    """Add text with **bold**, *italic* and `code` markup."""
    for part in TOKEN.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            r = par.add_run(part[2:-2])
            r.bold = True
        elif part.startswith("`") and part.endswith("`"):
            r = par.add_run(part[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt((size or 10.5) - 1)
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            r = par.add_run(part[1:-1])
            r.italic = True
        else:
            r = par.add_run(part)
        if size and not part.startswith("`"):
            r.font.size = Pt(size)
        if color is not None:
            r.font.color.rgb = color
        if bold:
            r.bold = True
    return par


def H1(t):
    doc.add_heading(t, level=1)


def H2(t):
    doc.add_heading(t, level=2)


def H3(t):
    doc.add_heading(t, level=3)


def P(t, size=None, color=None, align=None, after=None):
    p = runs(doc.add_paragraph(), t, size, color)
    if align == "center":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    return p


def B(items, level=1):
    for t in items:
        if isinstance(t, (list, tuple)):
            B(t, 2)
            continue
        runs(doc.add_paragraph(style="List Bullet" if level == 1 else "List Bullet 2"), t)


def STEPS(items):
    """Numbered steps written as text (Word list numbering in python-docx does not restart)."""
    for i, t in enumerate(items, 1):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.9)
        p.paragraph_format.first_line_indent = Cm(-0.6)
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(f"{i}.  ")
        r.bold = True
        r.font.color.rgb = BLUE
        runs(p, t)


def CODE(lines, size=9):
    for i, ln in enumerate(lines):
        p = doc.add_paragraph()
        shade(p._p, CODE_FILL)
        p.paragraph_format.space_after = Pt(0 if i < len(lines) - 1 else 6)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.left_indent = Cm(0.3)
        r = p.add_run(ln if ln else " ")
        r.font.name = "Consolas"
        r.font.size = Pt(size)


def set_cell(cell, text, bold=False, size=9, fill=None, color=None):
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.line_spacing = 1.0
    lines = text.split("\n")
    for k, ln in enumerate(lines):
        if k:
            p = cell.add_paragraph()
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.line_spacing = 1.0
        runs(p, ln, size=size, color=color, bold=bold)
    if fill:
        shade(cell._tc, fill)


def TABLE(header, rows, widths, size=9, head_fill=HEAD_FILL, first_bold=False):
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    tot = sum(widths)
    widths = [w * TEXT_W / tot for w in widths]
    for j, h in enumerate(header):
        set_cell(t.rows[0].cells[j], h, bold=True, size=size, fill=head_fill)
    for i, row in enumerate(rows, 1):
        for j, v in enumerate(row):
            set_cell(t.rows[i].cells[j], str(v), size=size, bold=first_bold and j == 0)
    for row in t.rows:
        for j, c in enumerate(row.cells):
            c.width = Cm(widths[j])
    trPr = t.rows[0]._tr.get_or_add_trPr()
    hdr = OxmlElement("w:tblHeader")
    hdr.set(qn("w:val"), "true")
    trPr.append(hdr)
    borders = t._tbl.tblPr.find(qn("w:tblBorders"))
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        t._tbl.tblPr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), "4")
        e.set(qn("w:color"), "C9C8C2")
        borders.append(e)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def NOTE(title, lines, fill=NOTE_FILL):
    t = doc.add_table(rows=1, cols=1)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    c = t.rows[0].cells[0]
    c.width = Cm(TEXT_W)
    shade(c._tc, fill)
    c.text = ""
    p = c.paragraphs[0]
    runs(p, title, size=10, bold=True, color=BLUE)
    p.paragraph_format.space_after = Pt(2)
    for ln in lines:
        q = c.add_paragraph()
        q.paragraph_format.space_after = Pt(2)
        runs(q, ln, size=9.5)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


FIGN = [0]


def FIGURE(name, caption, width=16.5):
    FIGN[0] += 1
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(os.path.join(FIG, name), width=Cm(width))
    c = doc.add_paragraph()
    c.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = c.add_run(f"Figure {FIGN[0]}. ")
    r.bold = True
    r.font.size = Pt(9)
    runs(c, caption, size=9, color=INK2)
    c.paragraph_format.space_after = Pt(10)


def page_break():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def field(par, code):
    r = par.add_run()
    f1 = OxmlElement("w:fldChar")
    f1.set(qn("w:fldCharType"), "begin")
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = code
    f2 = OxmlElement("w:fldChar")
    f2.set(qn("w:fldCharType"), "separate")
    t = OxmlElement("w:t")
    t.text = "Right-click and choose Update Field to build the table of contents."
    f3 = OxmlElement("w:fldChar")
    f3.set(qn("w:fldCharType"), "end")
    for el in (f1, it, f2, t, f3):
        r._r.append(el)


M = lambda n: f"{n / 1e6:.2f} M"

PF = os.path.join(ROOT, "paper", "figs")


def PFIG(name, caption, width=15.5):
    """Figure from the paper/thesis figure folder (same images as in the LaTeX documents)."""
    FIGURE(os.path.join(PF, name), caption, width)


def READ(lines):
    """'How to read this figure' box."""
    NOTE("How to read this figure", lines)


# =================================================================== title page
for _ in range(4):
    doc.add_paragraph()
P("**FoleyScore · EnvFormer**", size=30, color=BLUE, after=4)
P("Project handbook — complete edition", size=18, color=INK2, after=18)
P("Seeing Sound Events: Explicit, Editable Event Prediction for Well-Timed Video-to-Foley Generation",
  size=13, after=4)
P("M.Tech (Artificial Intelligence) · Dissertation Phase I · video-to-Foley sound generation", size=11,
  color=INK2, after=24)
NOTE("Status on 5 November 2026", [
    "**All experiments are finished.** Eleven Kaggle GPU jobs (1, 1b, 2, 2b, 2c, 2d, 3, 4, 5, 6a, 6b) and the local "
    "analyses are done. Every number in this handbook comes from those saved results.",
    "**The ICME paper (6 pages) and the M.Tech thesis (57 pages) are drafted in LaTeX** and compile cleanly "
    "(`paper/main.tex`, `thesis/MTech_thesis.tex`).",
    "**Still running:** the listening test (friends are taking it). Its numbers are marked as pending in the paper "
    "and thesis and will be filled in when the result codes are collected.",
])
P("How to read this handbook", size=12, color=BLUE, after=2)
B(["**Part A (sections 1–4): the big picture.** What Foley is, what problem we solve, and our idea. Written for "
   "someone with no machine-learning background. Read this first.",
   "**Part B (5–10): exactly how it works.** Data, training targets, features, every layer of the model with its "
   "size and tensor shapes, the losses, training and how we measure results.",
   "**Part C (11): the journey.** Everything we did in the order we did it: why each step was needed, what we "
   "found, and what we changed because of it.",
   "**Part D (12–14): the results.** Every table and figure of the paper and thesis, with a plain explanation of how "
   "to read it and what it shows, including the results that did *not* support a claim.",
   "**Part E (15–17): the documents, the next steps, and questions a reviewer or guide may ask.**",
   "**Appendices:** code map, glossary of every technical word, cheat-sheet of all numbers, compute jobs, references."])
page_break()
P("Contents", size=16, color=BLUE)
field(doc.add_paragraph(), 'TOC \\o "1-2" \\h \\z \\u')
page_break()

# =================================================================== PART A
H1("1. The project on one page")
TABLE(["Question", "Answer"], [
    ["What is the project?", "Automatic **Foley**: making the sound effects for a silent video. This phase focuses on "
     "the part that decides **timing**: predicting *when* each sound happens and *how loud* it is."],
    ["What is our model?", "**EnvFormer** (\"Envelope Transformer\"), Stage 1 of a two-stage system we call "
     "**FoleyScore**. It watches 10 s of silent video (300 frames) and predicts (1) the **loudness curve** of the "
     "sound, one value every 8 ms (1,250 values) as one of 64 loudness classes, and (2) an **event list**: for every "
     "hit, its time in continuous time, its peak loudness and how fast it fades (decay)."],
    ["Why does it matter?", "In two-stage Foley systems the loudness curve decides the timing of the final audio. The "
     "best published model for this step, **Video2RMS** (Video-Foley, IEEE/ACM TASLP 2025), gets only 36% of steps "
     "within ±3 dB, works on the 33 ms video-frame grid, and has no notion of an event."],
    ["What is new?", "(1) **Explicit events + a differentiable renderer**: the model predicts physical events and "
     "turns them into a curve with a formula that training can pass through. (2) **Frame voting**: neighbouring frames "
     "help place each hit. (3) **Annotation-free targets**: everything is learned from the audio, no human labels. "
     "(4) **Timing done right**: true frame timestamps, a model-free audit of the dataset, and a fairer accuracy metric."],
    ["Main results", "Against Video-Foley's own released model: hits placed within 25 ms rise from **38.8% to 64.7%** "
     "(F1), ±3 dB accuracy from **36.8% to 45.4%**, with **6× fewer weights**. Through Video-Foley's own audio "
     "generator, our curves raise hit timing in the generated sound (F1@50 ms) from **0.517 to 0.705** at the **same "
     "audio quality**. Predicted decay follows the material (Spearman **0.66**). Single events can be deleted, moved "
     "or lengthened and the audio follows."],
    ["Honest limits", "A simple regression model (ReWaS-style) has lower linear loudness error (E-L1 0.028 vs 0.035), "
     "though it is worse at ±3 dB and much worse in timing. Strict within-frame timing could not be shown on raw labels. "
     "One dataset only. The audio generator is Video-Foley's, not ours (on purpose, for a fair test)."],
    ["How big / how fast?", f"**{M(P_['envformer'])}** trainable weights (Video2RMS: {M(P_['video2rms_released'])}). "
     "One training run takes about **50 minutes** on a free Kaggle **NVIDIA T4** GPU."],
    ["What data?", "**Greatest Hits** (Owens et al., CVPR 2016): a person hits and scratches objects with a drumstick. "
     "Video-Foley's exact split: **2,212 training / 732 test** clips of 10 s."],
    ["Where are we?", "All experiments done; paper and thesis drafted; listening test collecting answers."],
    ["What next?", "Fill in the listening-test results and personal details → guide review (about 19 Nov) → ICME 2027 "
     "submission. Phase II: our own Stage 2 generator driven directly by the events."],
], [3.0, 14.0], first_bold=True)

H1("2. Background for beginners")
H2("2.1 What is Foley?")
P("In film, most everyday sounds (footsteps, a cup put on a table, a door knock) are not recorded on set. "
  "**Foley artists** record them later in a studio while watching the picture, so every sound lines up with the "
  "action. Doing this automatically from video is called **video-to-audio generation (V2A)** or automatic Foley. "
  "Modern systems use deep neural networks trained on many videos together with their sound.")
H2("2.2 Why timing is the hard part")
B(["A video is a series of still pictures. Greatest Hits video has **29.97 frames per second** (the NTSC rate "
   "30000/1001), so there are **33.4 ms** between two pictures.",
   "A hit happens at an instant, usually *between* two frames: one frame shows the stick just before contact, the "
   "next shows it just after. A model that only says \"the hit is in frame 41\" can be wrong by up to a whole frame.",
   "People notice when sound and picture are out of step. Broadcast guidelines (ITU-R BT.1359) put the detection "
   "threshold at roughly **45 ms when sound comes early** and about 125 ms when it comes late. Sharp sounds like hits "
   "are the least forgiving.",
   "Many video-to-audio models are judged only at ±50 to ±100 ms. Measuring and improving timing at ±10 to ±25 ms is "
   "the gap we target."])
H2("2.3 The two-stage idea (Video-Foley)")
P("Video-Foley (Lee et al., IEEE/ACM TASLP 2025) splits automatic Foley into two steps (Figure 1):")
B(["**Stage 1, Video2RMS:** video → loudness curve (the *RMS envelope*). This decides timing and strength.",
   "**Stage 2, RMS2Sound:** loudness curve + a text prompt → actual sound, using a ControlNet attached to the AudioLDM "
   "audio generator. The generated sound follows the curve closely.",
   "Why this is attractive: the curve is easy to understand and **edit**; Stage 2 can be trained on audio alone, "
   "because the curve can be computed from any sound; and timing becomes something you can measure and fix."])
FIGURE("f1_overview.png", "The FoleyScore pipeline. This phase builds Stage 1 (blue line). For Stage 2 we use Video-Foley's "
       "released generator **unchanged**, so any improvement in the final audio can only come from our Stage 1.")
H2("2.4 Basic ideas used everywhere in this handbook")
TABLE(["Idea", "Plain explanation", "Our numbers"], [
    ["Sample rate", "How many numbers per second describe a sound wave.", "16,000 per second (16 kHz) → 160,000 "
     "numbers per 10 s clip"],
    ["Frame rate (fps)", "Pictures per second in a video.", "29.97 fps → 300 frames per clip"],
    ["RMS loudness", "Root-mean-square of the wave in a short window: a simple measure of how loud the sound is at "
     "that moment.", "window 512 samples (32 ms), step 128 samples (8 ms) → **1,250 values per clip**"],
    ["Envelope", "The loudness curve over time: it jumps up at each hit and fades after it.", "1,250 values"],
    ["µ-law", "A curve that squeezes loud values and stretches quiet ones, so quiet sounds get more detail, like our "
     "ears.", "µ(x) = ln(1 + 63x) / ln(64)"],
    ["64 classes", "Instead of predicting a number, the model picks one of 64 loudness levels (classification). This "
     "trains more reliably for spiky sounds than predicting a number.", "class 0 = silence (RMS < 0.01); 1–63 equally "
     "spaced in µ-law"],
    ["Decibel (dB)", "Logarithmic loudness unit. Video-Foley counts ±2, ±5, ±8 classes as ±1, ±3, ±6 dB.",
     "Accuracy ±1/3/6 dB"],
    ["Onset", "The start time of a sound event (the moment of a hit).", "found automatically from audio"],
    ["Decay time τ", "How fast a sound fades: after τ seconds it has dropped to 37% of its peak.", "≈10 ms (grass) to "
     "≈70 ms (metal) in this data"],
    ["Pretrained, frozen", "A large network trained by someone else on huge data. We only run it to turn frames into "
     "numbers (features) and never change it.", "Synchformer, DINOv2"],
    ["Feature", "A list of numbers describing a frame or a short video window.", "768, 400 or 64 numbers"],
    ["Trainable weights", "The numbers inside our network that training adjusts.", f"{M(P_['envformer'])}"],
    ["Train / validation / test", "Train: clips the model learns from. Validation: clips used to choose settings. "
     "Test: clips used once, at the end, for the reported numbers.", "2,001 / 211 / 732 clips"],
    ["Seed", "The random starting point of training. Training the same model with 3 seeds shows whether a result is "
     "stable or luck.", "3 seeds per main model"],
    ["F1 score", "Combines precision (how many predicted hits are real) and recall (how many real hits were found). "
     "1.0 is perfect.", "F1@25 ms = hits within ±25 ms count"],
    ["p-value, 95% CI", "p: how likely a difference this big would appear by chance if there were no real difference "
     "(small is good, < 0.05 is the usual bar). CI: the range the true difference probably lies in.",
     "bootstrap over recordings"],
], [2.8, 9.0, 5.2], first_bold=True)

H1("3. The problem and the gap")
H2("3.1 The current best Stage 1 model: Video2RMS")
P("We studied the Video-Foley paper, its official code and its released checkpoint. Video2RMS works like this:")
B(["**Features:** BN-Inception (an ImageNet network from 2015) on RGB frames plus RAFT optical flow, 2,048 numbers per "
   "frame. Optical flow is slow to compute.",
   "**Network:** 3 × Conv1d (kernel 5, 2,048 channels) → 2-layer bidirectional LSTM → a Linear layer *over the time "
   "axis* (300 → 1,250 steps) → 64 classes.",
   f"**Size:** {M(P_['video2rms_released'])} trainable weights.",
   "**Published result (Greatest Hits):** E-L1 0.080, accuracy 16.5 / 36.1 / 50.6% within ±1 / 3 / 6 dB."])
H2("3.2 What is missing")
STEPS(["**Timing is stuck on the frame grid.** Every decision is made per video frame and then stretched to 8 ms steps.",
       "**No events.** The output is only a curve: you cannot ask \"when exactly is the third hit and how long does it "
       "ring?\", and you cannot edit one hit.",
       "**Old, slow features.** A 2015 image network plus optical flow.",
       "**Position-specific upsampling.** The time-axis Linear layer has separate weights for every output step, so the "
       "same hit at second 2 and at second 7 is handled by different weights.",
       "**Evaluation gaps.** Timing is never measured in milliseconds, and (as we found) the accuracy rule can be "
       "gamed by near-silent output."])
H2("3.3 Other systems we compare with")
TABLE(["System", "What it does", "Why it matters for us"], [
    ["ReWaS (AAAI 2025)", "Predicts an *energy curve* from frozen Synchformer features with 2 Transformer blocks and an "
     "MLP, trained by regression (L2 loss).", "The strongest simple alternative. We rebuild it on our data "
     "(\"ReWaS-style\")."],
    ["SyncFusion (ICASSP 2024)", "Predicts a yes/no onset per video frame.", "Equivalent to our model with events "
     "fixed at the frame centre (\"frame-level events\" ablation)."],
    ["MMAudio (CVPR 2025)", "A large state-of-the-art end-to-end model: video (+ text) → audio directly.", "Tests "
     "whether a strong end-to-end model already times hits well (it does not)."],
], [3.2, 7.6, 6.2], size=9)

H1("4. Our solution: EnvFormer")
P("**The core idea.** The sound of a struck object is, to a good approximation, a sequence of separate impacts. Each "
  "impact has a start time, a peak loudness and an exponential fade whose speed depends on the material (metal rings, "
  "grass is dead). So instead of drawing a loudness curve frame by frame, EnvFormer **predicts the impacts themselves** "
  "and then **draws the curve from them with a physics-like formula**. Because that formula is differentiable "
  "(training can pass through it), the model learns times, peaks and decays from the real loudness curve.")
H2("4.1 Contributions")
TABLE(["#", "Contribution", "What it fixes", "Where the proof is"], [
    ["1", "**Explicit events + differentiable envelope renderer + event-informed dense head.** Per frame: onset "
     "probability, position inside the frame, peak, decay. A renderer turns events into a curve; the curve is a hint "
     "for a 64-class loudness head in Video-Foley's format.", "No events, frame-grid timing, blurred onsets.",
     "Sections 13.2–13.3."],
    ["2", "**Frame voting.** Every frame within ±3 frames of a hit predicts its distance to the hit with an "
     "uncertainty; the votes are merged by a differentiable mean-shift.", "A single frame sees a hit from one side only.",
     "Ablation table, section 13.3 (+0.015 F1@10 ms, 3 seeds, p < 0.001)."],
    ["3", "**Annotation-free event targets.** Onset, offset, peak and decay are measured from the training audio. Human "
     "labels are used only for testing.", "No labels needed: can scale to large unlabelled video.",
     "Detector check: median 0.4 ms vs human labels (section 6.5)."],
    ["4", "**Timing-faithful data and evaluation.** True frame timestamps; a model-free audit of audio-visual timing in "
     "the dataset; active-step accuracy that closes a metric loophole.", "Hidden timing noise; unfair comparisons.",
     "Sections 11.3–11.4 and 13.1."],
    ["5", "**Evidence on real generated audio**, with Video-Foley's own generator held fixed, plus editing and a "
     "comparison with MMAudio.", "Better curves are useless unless the audio improves.", "Section 13.5–13.7."],
], [0.6, 7.4, 4.0, 5.0], size=8.8)
H2("4.2 What is new and what is standard (honest view)")
B(["**Standard (not claimed as new):** the layer types (Linear, Conv1d, LayerNorm, GELU, Transformer attention, RoPE), "
   "the frozen feature extractors, Video-Foley's targets, loss and metrics.",
   "**Borrowed ideas used in a new place (and cited):** displacement-to-event heads from sports event spotting "
   "(T-DEED, E2E-Spot); voting and mean-shift from object detection; β-NLL from uncertainty estimation; differentiable "
   "signal models from DDSP.",
   "**New (our claims):** predicting sound events from video with continuous time, peak and decay together; merging "
   "frame votes with learned uncertainty, differentiably, into a renderer trained against the real loudness curve; "
   "using the rendered curve as a hint in Video-Foley's dense head; all event targets from audio; and the timing audit "
   "of the benchmark. Our literature checks (2–5 Nov 2026) found no paper doing this."])

# =================================================================== PART B
H1("5. Data: the Greatest Hits dataset")
H2("5.1 What it is")
P("Greatest Hits (Owens et al., \"Visually Indicated Sounds\", CVPR 2016) has **977 video recordings** of a person "
  "hitting and scratching things with a drumstick, indoors and outdoors. Each recording has a denoised video with sound "
  "(`<rec>_denoised.mp4`, 29.97 fps) and a human annotation file (`<rec>_times.txt`) listing the time, material and "
  "action of every hit or scratch. We use the 456 × 256-pixel copy (1.6 GB, \"gh-slim\") for every job, so all runs "
  "see identical inputs.")
H2("5.2 Clips and splits (exactly as Video-Foley)")
TABLE(["Item", "Value"], [
    ["Clip", "10 s cut from a recording. Clip `<recording>_<k>` covers seconds [10k, 10k + 10)."],
    ["Test", "732 clips from 242 recordings (Video-Foley's test list). Used once per trained model."],
    ["Training", "2,212 clips from 731 recordings (Video-Foley's train list). No recording is in both."],
    ["Validation (ours)", "10% of training **recordings** (211 clips), so no recording is split between train and "
     "validation. Leaves 2,001 training clips. Used to pick checkpoints, thresholds and time biases."],
], [3.5, 13.5], first_bold=True)
P("**Why split by recording?** Clips from one recording share the room, the camera and the object. If one clip were in "
  "training and its neighbour in validation, validation would be too easy and would mislead us.", size=9.5, color=INK2)
H2("5.3 What the human labels contain")
P("Over the 2,944 clips there are **42,110 labelled actions** (about 14 per clip): 17,753 hits, 8,152 scratches, and "
  "17 materials (wood, metal, dirt, rock, leaf, plastic, cloth, paper, water, grass, drywall, ceramic, plastic bag, "
  "gravel, glass, carpet, tile). **These labels are never used for training.** They are the ground truth for all timing "
  "metrics and the material groups in the decay analysis.")
H2("5.4 One clip file (written by Kaggle Job 1b)")
P("Each clip becomes one compressed file `clips/<clip>.npz` (features stored as 16-bit numbers):")
TABLE(["Key", "Shape", "Meaning"], [
    ["vid_t", "300", "true time (s) of each video frame, read from the video's timestamps (data version 2)"],
    ["sync, sync_t", "124 × 768, 124", "Synchformer tokens (one per 80 ms) and their times"],
    ["dino", "300 × 400", "DINOv2 per frame: 384 image numbers + 16 \"how much changed\" numbers"],
    ["fdiff", "300 × 64", "frame difference on an 8 × 8 grid"],
    ["rms_cont, rms_cls", "1250, 1250", "loudness target: continuous (linear RMS) and as a class 0–63"],
    ["bright_cls", "1250", "brightness class 0–31 (−1 where silent, ignored)"],
    ["ev_y, ev_soft", "300", "1 if a hit starts in this frame; a soft (Gaussian) version for training"],
    ["ev_off", "300", "where inside the frame the hit starts (0 = frame start, 1 = next frame)"],
    ["ev_amp, ev_logtau", "300", "peak loudness (µ-law) and log decay time of that hit"],
    ["auto_onsets / gt_onsets", "K", "automatic onset times / human labels (testing only)"],
], [3.6, 2.8, 10.6])

H1("6. Training targets computed from the audio")
P("Everything the model learns to predict is computed from the clip's own sound, so no person has to label anything.")
H2("6.1 Loudness target (exactly as Video-Foley)")
STEPS(["Read 10 s of audio at 16 kHz mono (160,000 samples).",
       "Pad 192 samples at each end by mirroring (reflect padding).",
       "Cut windows of 512 samples every 128 samples → **1,250 windows**. RMS of each = √(mean of x²).",
       "Smooth with a zero-phase low-pass filter (4th-order elliptic, applied forwards and backwards). It removes very "
       "fast wiggles without shifting the curve in time.",
       "Convert to classes: 64 bin edges equally spaced in µ-law between µ(0.01) and 1; class 0 = silence."])
P("**Why copy Video-Foley exactly?** So that our curves can drive Video-Foley's released generator without any change, "
  "and so our numbers are directly comparable with theirs.", size=9.5, color=INK2)
FIGURE("f2_real_clip.png", f"A real test clip ({F['real_clip']['clip']}). **A:** our automatic onsets (blue) match the "
       "human labels (orange); thin grey lines are video-frame boundaries, so you can see that hits fall between frames. "
       "**B:** the loudness target, and the curve our renderer draws from the event targets alone (correlation "
       f"{F['real_clip']['render_corr']:.2f}). **C:** the same target as 64 classes.")
H2("6.2 Sound events (our automatic detector)")
STEPS(["**Spectral flux:** short-time Fourier transform (1,024-sample windows every 64 samples = 4 ms); compress with "
       "log(1 + 100·|X|); flux = sum of the positive change from the previous step. It jumps when a new sound starts.",
       "**Peak picking:** keep a step if it is the largest within ±48 ms and above a running median + 0.07.",
       "**Refinement:** the flux window is 64 ms long, so it fires 20–30 ms early. We move each onset to the steepest "
       "rise of a fine energy curve (1 ms steps) between 15 ms before and 45 ms after the coarse time.",
       "**Clean-up:** drop onsets with no real sound after them, and merge onsets closer than 25 ms."])
H2("6.3 Event targets per video frame")
B(["Each onset is given to the video frame that was **on screen** at that moment, using the true frame times. The "
   "**offset** δ (0 to 1) says where inside that frame the hit starts.",
   "**Peak:** the largest RMS shortly after the onset, stored in µ-law.",
   "**Decay τ:** the slope of log(RMS) after the peak, until the next onset: τ = −1 / slope (10 ms … 2 s).",
   "If two onsets fall in one frame, the stronger one is kept. A soft label (Gaussian bump, σ = 0.6 frames) is used for "
   "detection so near misses are punished less."])
H2("6.4 Brightness (auxiliary)")
P("Spectral centroid (the \"centre of mass\" of the spectrum) per 8 ms step on a log scale from 50 Hz to 8 kHz, split "
  "into **32 classes**. It is an extra training task that helps the network learn materials (metal is bright, cloth dull).")
H2("6.5 Does the automatic detector agree with humans?")
P("On real test clips our automatic onsets agree with the human labels with a **median difference of 0.4 ms, F1 = 0.87 "
  "at ±50 ms and recall 0.95**. So the free targets are good enough to train on, and the human labels can be kept for "
  "testing only.")

H1("7. Frozen feature extractors (pretrained, not trained by us)")
P("A neural network cannot learn well from raw pixels when it has only 2,000 training clips. So, like most modern systems, "
  "we first turn the video into **features**: lists of numbers that already describe what is happening, computed by "
  "networks that other researchers trained on millions of videos or images. These extractors are **frozen**: we run them "
  "once and never change their weights. EnvFormer then learns only how to read and combine their numbers. Every native "
  "video frame is decoded **once, with its true timestamp**; this runs once in Kaggle Job 1b, and training only reads the "
  "saved numbers, which is why one EnvFormer run takes under an hour.")
FIGURE("f10_extractors.png", "The three feature extractors, step by step. Grey: pretrained networks (frozen). White: a "
       "formula with no weights. Orange: what EnvFormer receives for one 10 s clip.", width=16.5)
H2("7.1 The three streams at a glance")
TABLE(["", "Synchformer (visual branch)", "DINOv2-S/14", "Frame difference"], [
    ["What it is", "a video transformer trained to judge whether sound and picture are in sync", "an image transformer "
     "trained without labels to describe what a picture shows", "a simple formula: how much each part of the picture "
     "changed since the previous frame"],
    ["Made by", "Iashin et al. (ICASSP 2024); the copy used by MMAudio", "Meta AI (Oquab et al., 2024)", "us (no training)"],
    ["Trained on", "first Something-Something v2 (motion-heavy actions), then AudioSet video with sound", "LVD-142M: "
     "142 million curated images, self-supervised", "nothing"],
    ["Looks at", "16 frames at once (0.64 s)", "one frame", "two neighbouring frames"],
    ["Weights", "122.4 M", "21.7 M", "0"],
    ["Output per 10 s clip", "124 × 768 (one vector every 80 ms)", "300 × 400 (one per frame, 33 ms)", "300 × 64 (one per frame)"],
    ["Good at", "*which* motion makes a sound, and roughly *when*", "*what* is struck (metal, grass, glass…) and where "
     "things changed", "the exact frame where motion starts, stops or bounces"],
    ["Weak at", "fine timing: one vector per 80 ms", "motion (it sees one frame at a time)", "meaning: it cannot tell a "
     "stick from a hand"],
], [2.6, 5.0, 5.0, 4.4], size=8.5, first_bold=True)

H2("7.2 Synchformer: \"does this motion make a sound now?\"")
P("**What it does.** Synchformer was built to answer one question about a video with sound: are the audio and the "
  "picture in sync, and if not, by how much? To do that well, its visual half had to learn which movements produce sound "
  "and at what moment — exactly the knowledge EnvFormer needs. We use only the **visual branch** (the part that looks at "
  "frames); MMAudio, the state-of-the-art generator, uses the same branch for the same reason.")
P("**How it was trained.** The visual branch is a MotionFormer video transformer, first trained to recognise actions in "
  "Something-Something v2 (videos of hands moving objects, where motion matters more than appearance), then trained on "
  "AudioSet videos to match picture and sound segments and to predict their time offset.")
P("**Layer by layer** (read from the network's code; one 0.64 s window):")
TABLE(["Step", "Layer", "Output shape", "Weights", "What happens"], [
    ["Input", "16 frames, 224 × 224 px, values scaled to [−1, 1]", "16 × 3 × 224 × 224", "–", "frames picked at 25 fps "
     "from the true frame times"],
    ["3D patch embedding", "Conv3d(3 → 768, kernel 2 × 16 × 16, stride 2 × 16 × 16)", "8 × 14 × 14 tokens × 768",
     "1.18 M", "each token = a 16 × 16-pixel square over 2 frames (a \"tube\"); + learned space and time positions"],
    ["12 × divided space-time block", "LayerNorm → **time attention** (each square attends to the same square in the 8 "
     "time steps) → LayerNorm → **space attention** (each square attends to the 196 squares of its time step) → "
     "LayerNorm → MLP 768 → 3,072 → 768 (GELU); residual connections; 12 heads of 64", "1,568 tokens × 768",
     "113.4 M (9.45 M each)", "builds a description of what moves where; splitting time and space attention keeps it "
     "affordable"],
    ["Final LayerNorm", "", "1,568 × 768", "1.5 K", "the summary token is dropped"],
    ["Spatial pooling", "1 Transformer encoder layer (12 heads, MLP 3,072) with its own learned summary (CLS) token, run "
     "separately for each of the 8 time steps over its 14 × 14 squares", "8 × 768", "7.09 M", "\"what is happening in "
     "the whole picture at this moment\""],
    ["Time pooling", "none (identity)", "8 × 768", "0", "the 8 time steps are kept"],
], [2.6, 6.4, 2.6, 1.8, 3.6], size=8.2)
P("**How we use it.** The 10 s clip at 25 fps (250 frames) is cut into 30 windows of 16 frames, each starting 8 frames "
  "after the previous one, so windows overlap by half. Each window gives 8 vectors; vectors from overlapping windows that "
  "cover the same two frames are averaged. Result: **124 vectors of 768 numbers per clip, one every 80 ms**, each "
  "stamped with its true time. Code: `SyncExtractor` in `foleyscore/features/extractors.py`.")

H2("7.3 DINOv2-S/14: \"what is in this picture?\"")
P("**What it does.** DINOv2 is a general-purpose image network. Given one picture, it produces a vector that summarises "
  "the whole image (the CLS token) and one vector for each small square (patch tokens). These vectors are known to "
  "describe objects, materials and surfaces very well, without having been trained on any labels.")
P("**How it was trained.** Self-supervised (\"self-DIstillation with NO labels\"): a student network learns to produce "
  "the same description as a slowly updated teacher network for different crops and masked versions of the same image, "
  "on 142 million images. The small version we use (ViT-S/14) was distilled from a much larger one.")
P("**Layer by layer** (read from the network's code; one frame):")
TABLE(["Step", "Layer", "Output shape", "Weights", "What happens"], [
    ["Input", "one frame resized to 224 × 392 px, ImageNet normalisation", "3 × 224 × 392", "–", "every real frame (29.97 fps)"],
    ["Patch embedding", "Conv2d(3 → 384, kernel 14 × 14, stride 14)", "16 × 28 = 448 patches × 384", "0.23 M",
     "each patch = a 14 × 14-pixel square; + 1 summary (CLS) token and learned positions"],
    ["12 × ViT block", "LayerNorm → self-attention (6 heads of 64; Linear 384 → 1,152 for queries, keys, values) → "
     "LayerScale → residual; LayerNorm → MLP 384 → 1,536 → 384 (GELU) → LayerScale → residual", "449 × 384",
     "21.3 M (1.78 M each)", "every square can look at every other square; LayerScale keeps deep training stable"],
    ["Final LayerNorm", "", "449 × 384", "768", ""],
], [2.4, 6.6, 2.8, 1.8, 3.4], size=8.2)
P("**How we use it.** From each frame we keep (1) the **CLS vector (384 numbers)** — what the frame shows, which tells "
  "EnvFormer about the material and therefore the expected loudness and decay; and (2) **how much each patch changed "
  "since the previous frame** (the length of the difference between its vectors), averaged into a 4 × 4 grid (**16 "
  "numbers**) — where in the picture something is changing. Total **400 numbers per frame, 300 × 400 per clip.** "
  "Code: `DinoExtractor`.")

H2("7.4 Frame difference: \"where did the picture just change?\"")
P("**What it does.** No network at all. Each frame is converted to grey, the absolute difference to the previous frame is "
  "taken pixel by pixel, and the result is averaged inside an **8 × 8 grid** of cells (each about 57 × 32 pixels). Result: "
  "**64 numbers per frame**, large where something moved. Because a difference describes the motion *between* two "
  "frames, its time stamp is placed halfway between them.")
CODE(["grey_t   = mean over R, G, B of frame_t / 255           (256 × 456 values between 0 and 1)",
      "diff_t   = | grey_t − grey_(t−1) |",
      "feature  = average of diff_t inside each of the 8 × 8 grid cells   → 64 numbers"])
P("**Why it helps.** A drumstick hit is a sudden stop or bounce of fast motion. Frame difference reacts in the exact frame "
  "where that happens and costs nothing to compute. It is the same signal our model-free audit used (section 11.4). "
  "Code: `framediff_features`.")

H2("7.5 Why these three together, and why frozen")
B(["**Complementary:** Synchformer knows which motions make sound but only every 80 ms; DINOv2 knows what is being "
   "struck; frame difference knows exactly when the motion changes. EnvFormer receives all three, aligned to the true "
   "frame times, and learns how to combine them (with 10% stream dropout so it cannot depend on one stream).",
   "**Frozen:** with 2,000 training clips, fine-tuning 144 M extractor weights would overfit; frozen features make each "
   "training run take about 50 minutes on a free GPU.",
   "**Compared with Video-Foley:** Video2RMS uses BN-Inception (a 2015 image network) on RGB frames plus RAFT optical "
   "flow, which is slow to compute. Its architecture trained on our three streams already improves (±3 dB accuracy 41.9% "
   "vs 36.8%), showing the value of these features; EnvFormer adds a further gain on the same features."])

H1("8. EnvFormer architecture, step by step")
P("Figure 4 shows the whole model. Below, each step is explained with its exact layers and tensor shapes (B = clips in "
  "a batch). Code: `foleyscore/models/envformer.py`.")
FIGURE("f3_architecture.png", "EnvFormer. Grey: frozen features. Blue: trainable layers. Dashed: our parts with no "
       "weights (gradients still flow through them). Orange: outputs. The event branch (left) and the dense branch "
       "(right) share the same trunk.", width=15.0)
H2("8.1 The whole forward pass in one table")
TABLE(["Step", "Operation", "Output shape", "Why"], [
    ["Inputs", "Synchformer / DINOv2 / frame difference", "B×124×768, B×300×400, B×300×64", "three views of the video"],
    ["Adapters", "per stream: LayerNorm + Linear → 384", "B×124×384, B×300×384, B×300×384", "same width for all streams"],
    ["Time alignment", "linear interpolation from each stream's timestamps to the 300 true frame times (no weights)",
     "3 × B×300×384", "one token per real frame; Synchformer upsampled"],
    ["Stream tags + sum", "add a learned 384-vector per stream; sum; whole-stream dropout 10%", "B×300×384",
     "model knows the source; cannot rely on one stream"],
    ["2 Conv blocks", "Conv1d(384→384, k 5) → LayerNorm → GELU, residual", "B×300×384", "local motion (±4 frames ≈ ±133 ms)"],
    ["6 Transformer blocks", "pre-norm attention (6 heads, RoPE) + MLP 384→1,536→384, residual", "B×300×384",
     "context over the whole clip"],
    ["Final LayerNorm", "", "H: B×300×384", "one vector per frame"],
    ["Event head", "Linear 384→384 → GELU → Linear 384→6", "B×300×6", "6 numbers per frame (8.3)"],
    ["Vote merge", "2 mean-shift steps over ±3 frames (no weights)", "B×300", "exact onset position per frame"],
    ["Renderer", "events → curve with the target's own filter (no weights)", "B×1,250", "events must explain the curve"],
    ["Dense head", "Linear 384→256; interpolate to 1,250 steps; + 2 hint channels; Conv1d 258→256 → GELU → Conv1d "
     "256→256 → GELU", "B×256×1,250", "loudness at 8 ms"],
    ["Outputs", "1×1 Conv → 64 classes; 1×1 Conv → 32 brightness classes", "B×64×1,250; B×32×1,250",
     "Video-Foley's format"],
], [2.4, 6.6, 3.8, 4.2], size=8.3)
H2("8.2 Trunk details")
B(["**Conv block (× 2):** x + Dropout(GELU(LayerNorm(Conv1d(x)))). Each block sees 2 frames to each side; two blocks "
   "see ±4 frames. Good for sharp, local events like a stick hitting a surface.",
   "**Transformer block (× 6):** each frame builds a query, key and value (Linear 384 → 1,152); 6 attention heads of 64 "
   "numbers; every frame can look at all 300 frames. Then an MLP (384 → 1,536 → 384, GELU). Both parts are residual "
   "and pre-normalised.",
   "**RoPE (rotary position encoding)** rotates queries and keys by the frame index, so attention depends on how far "
   "apart two frames are, not on their absolute position — the same hit is treated the same at second 2 and second 7."])
H2("8.3 Event head and its six outputs")
P("Event head: Linear(384 → 384) → GELU → Linear(384 → 6). The last bias starts at [−3, 0, 0, 0, 0, 0], so training "
  "begins with few events (sigmoid(−3) ≈ 5%) and a 50 ms decay. For every frame the six raw numbers z₀…z₅ become:")
TABLE(["Output", "Formula", "Meaning"], [
    ["p (onset probability)", "sigmoid(z₀)", "Does a hit start in this frame?"],
    ["r (signed distance)", "0.5 + 3.5 · tanh(z₁), in (−3, 4) frames", "Distance from this frame's start to the nearest "
     "hit. On the hit's own frame this is the position inside the frame δ."],
    ["A (peak)", "sigmoid(z₂)", "Peak loudness in µ-law (0–1)."],
    ["log τ (decay)", "z₃ + ln 0.05", "Decay time in seconds (limited to 5 ms … 3 s)."],
    ["c (vote confidence)", "z₄ (logit)", "Is a hit within ±3 frames? (how much this vote counts)"],
    ["b (vote uncertainty)", "softplus(z₅) + 0.05 frames", "How unsure this frame is about r."],
], [3.6, 5.2, 8.2])
H2("8.4 Frame voting")
P("A frame that contains a hit sees the motion only up to that moment; its neighbours see the stick coming down and "
  "bouncing back. With voting, **every frame within ±3 frames** predicts where the hit is, and the guesses are combined "
  "(Figure 5).")
STEPS(["Each frame j votes for position v_j = j + r_j (in frames), with weight w_j = sigmoid(c_j) / b_j (confident, "
       "certain votes count more).",
       "For each frame i, start at its own vote and run **2 mean-shift steps** over the votes of frames i−3 … i+3: each "
       "vote is weighted by w_j · exp(−½((v_j − m)/0.35)²), and m moves to the weighted average. Votes far from the "
       "current guess count little, so one bad vote cannot pull the answer away.",
       "The merged position replaces δ in the renderer. Everything is differentiable, so training improves the votes."])
FIGURE("f4_votes.png", "Frame voting, illustrated with an assumed noise model (not the trained model): each frame's guess "
       "has an error that grows with its distance from the hit. Over 2,000 random draws the merged vote has a mean error "
       f"of **{F['votes_demo']['mean_err_merged_ms']:.1f} ms** versus **{F['votes_demo']['mean_err_single_ms']:.1f} ms** "
       "for the hit frame's own guess. Real-data evidence is in section 13.3.")
H2("8.5 The envelope renderer (sound physics, no weights)")
CODE(["t_i    = s_i + offset_i · Δ                      hit time (s_i = true frame time)",
      "e_i(t) = A_i · sigmoid((t − t_i)/0.004) · exp(−max(t − t_i, 0)/τ_i)",
      "E(t)   = sqrt( Σ_i p_i · e_i(t)² )               energies of events add",
      "curve  = µ-law( smooth(E) )                     same filter as the target"])
P("Each event rises in about 4 ms and fades exponentially. Overlapping events add their *energies* (squares), as real "
  "sounds do. Each event is weighted by its probability p, so the renderer is differentiable even with respect to "
  "whether an event exists. Because it uses the target's own smoothing filter, the rendered curve can be compared "
  "directly with the real one (Figures 6 and 7).")
FIGURE("f5_renderer.png", "Left: one rendered event with a long and a short decay. Right: three events combined into one "
       "curve.")
PFIG("fig_renderer.png", "The model's own renderer applied to three synthetic events with decay times of 30, 90 and "
     "20 ms. Light vertical lines are video frames: events are placed in continuous time, not on the frame grid. The "
     "small ripples come from the official smoothing filter.", width=13.5)
H2("8.6 Dense head: the 64-class loudness output")
B(["Linear(384 → 256) per frame, then **interpolation in time** from the 300 frame times to the 1,250 RMS step times. "
   "Unlike Video2RMS's time-axis Linear layer, the same rule applies at every moment.",
   "Add **2 hint channels**: the rendered curve and its step-to-step change. The hint is *detached* (no gradient flows "
   "back through it), so the dense loss cannot distort the events; the dense head may use the events' timing or ignore it.",
   "Conv1d(258 → 256, k 5) → GELU → Dropout → Conv1d(256 → 256, k 5) → GELU → 1×1 Conv → **64 loudness logits** per "
   "step (and 32 brightness logits)."])
H2("8.7 Reading out the event list")
P("A frame becomes an event if its probability is above a threshold and is the largest within ±2 frames. Each event is "
  "reported as (time, probability, peak, decay). The threshold and one constant time correction are chosen on "
  "validation clips, never on test clips.")
H2("8.8 Every trainable weight")
parts = P_["parts"]
TABLE(["Part", "Layers", "Weights", "Share"], [
    ["Stream adapters", "3 × (LayerNorm + Linear): 768/400/64 → 384", f"{parts['Stream adapters']:,}",
     f"{parts['Stream adapters'] / P_['envformer'] * 100:.1f}%"],
    ["Stream tags + final norm", "3 × 384 vectors; LayerNorm(384)", f"{parts['Stream tags + final norm']:,}", "<0.1%"],
    ["2 Conv blocks", "Conv1d 384→384 (k 5) + LayerNorm", f"{parts['2 Conv blocks']:,}",
     f"{parts['2 Conv blocks'] / P_['envformer'] * 100:.1f}%"],
    ["6 Transformer blocks", "each: QKV 443,520 · output 147,840 · MLP 1,181,568 · norms 1,536",
     f"{parts['6 Transformer blocks']:,}", f"{parts['6 Transformer blocks'] / P_['envformer'] * 100:.1f}%"],
    ["Event head", "Linear 384→384, Linear 384→6", f"{parts['Event head']:,}",
     f"{parts['Event head'] / P_['envformer'] * 100:.1f}%"],
    ["Dense head", "Linear 384→256 · Conv 258→256 · Conv 256→256 · 1×1 → 64 · 1×1 → 32", f"{parts['Dense head']:,}",
     f"{parts['Dense head'] / P_['envformer'] * 100:.1f}%"],
    ["**Total EnvFormer**", "", f"**{P_['envformer']:,}**", "100%"],
    ["Video2RMS (released)", "3 Conv1d 2048 + BiLSTM + time Linear + Linear → 64", f"{P_['video2rms_released']:,}", ""],
    ["ReWaS-style baseline", "Synchformer → 2 Transformer blocks → MLP", "3,994,753", ""],
], [3.6, 8.4, 2.6, 1.5], size=8.5)
FIGURE("f6_params.png", "Where EnvFormer's weights are, and its size compared with Video2RMS.")

H1("9. Training")
H2("9.1 Losses (what the model is punished for)")
TABLE(["Loss", "Rule", "On which frames", "Weight", "Why"], [
    ["CE-GLS (Video-Foley's, exact)", "Cross-entropy against a soft target: true class 1.0, ±1 class 0.61, ±2 classes "
     "0.37; silence not smoothed", "all 1,250 steps", "1", "being one class off is a small error, not a total miss"],
    ["Event detection", "Focal binary cross-entropy (γ = 2, α = 0.75) on the soft onset labels", "all 300 frames", "1.0",
     "hits are rare; focal loss focuses on hard cases"],
    ["Event regression", "|δ − δ*| + |A − A*| + 0.5·|log τ − log τ*|", "hit frames only", "1.0",
     "learn where, how loud, how long"],
    ["Vote: classification", "BCE: is a hit within ±3 frames?", "all frames", "0.5", "which votes to trust"],
    ["Vote: distance (β-NLL)", "(|r − r*| / b + log b) · b (b held constant in the last factor)", "frames near a hit",
     "0.5", "unsure frames learn a large b and count less; stable training"],
    ["Vote: merged time", "|merged position − δ*|", "hit frames", "0.5", "train the merge end to end"],
    ["Render", "mean |rendered curve − µ-law(real RMS)|", "all 1,250 steps", "0.5", "events alone must explain the sound"],
    ["Brightness", "cross-entropy over 32 classes", "non-silent steps", "0.2", "helps learn materials"],
], [3.0, 5.6, 2.4, 1.1, 4.9], size=8.3)
H2("9.2 Optimiser, schedule and selection")
TABLE(["Setting", "Value", "Why"], [
    ["Optimiser", "AdamW, learning rate 3·10⁻⁴, weight decay 0.05", "standard, stable for Transformers"],
    ["Schedule", "5% warm-up, then cosine down to 0; 150 epochs; batch 32", "smooth training"],
    ["Stability", "mixed precision, gradient clipping 1.0, EMA of weights (0.999) for evaluation", "faster, steadier"],
    ["Checkpoint", "every 5 epochs on validation; keep the best (E-L1)", "never touch test while choosing"],
    ["Seeds", "3 per main configuration", "show that results are not luck"],
    ["Time", "≈ 20 s per epoch, ≈ 50 min per run on one T4", "dozens of runs fit in free Kaggle GPU time"],
], [3.0, 8.0, 6.0], size=8.8, first_bold=True)

H1("10. How we measure results")
H2("10.1 Loudness")
B(["**E-L1:** mean absolute difference between the predicted loudness and the real one (linear RMS). Lower is better.",
   "**Accuracy ±1 / ±3 / ±6 dB:** share of 8 ms steps whose predicted class is within 2 / 5 / 8 classes of the truth.",
   "**Official rule (Video-Foley):** ignore steps where *both* prediction and truth are silent.",
   "**Active-step rule (ours):** ignore exactly the steps where the *truth* is silent — the same steps for every model. "
   "Section 11.3 explains why we needed it: under the official rule, a model that outputs \"almost silent\" everywhere "
   "scores 83%."])
H2("10.2 Timing against human labels")
P("Predicted onsets are paired one-to-one with labelled hits, choosing the pairing with the smallest total distance "
  "(Hungarian algorithm). A pair counts only if the two are within the tolerance. Then precision, recall and **F1** are "
  "computed at ±10, ±25 and ±50 ms, plus the median error in ms. Figure 9 shows a worked example.")
FIGURE("f9_matching.png", "How onset F1 is computed. Each prediction may match at most one labelled hit, and only within "
       "the tolerance window. Here 2 of 6 predictions match 2 of 5 labels, so precision = 2/6, recall = 2/5 and F1 = 0.36.")
H2("10.3 Further timing analyses")
B(["**Recording-calibrated F1:** shift each clip by the median timing error measured on the *other* clips of the same "
   "recording. This removes a per-recording offset (section 11.4) without using any label of the scored clip.",
   "**K-shot calibration:** the same, but using only K = 1, 3 or 10 labelled hits — like a sound designer tapping a few "
   "hits by hand.",
   "**Same-frame share and inside-frame error:** for hits predicted in the correct frame, is the predicted position "
   "inside the frame better than just guessing the frame centre?"])
H2("10.4 Decay")
P("For hits matched within 50 ms, the predicted decay τ is compared with the decay measured in the audio using "
  "**Spearman's ρ** (a rank correlation: 1 = same order, 0 = unrelated). Two references: (1) predicting each hit's decay "
  "as the typical decay of its material — what knowing the material alone gives; (2) fitting a decay to the model's "
  "own dense curve.")
H2("10.5 Generated audio")
B(["**Timing:** onsets detected in the generated audio, matched to the human labels (F1@25/50/100 ms).",
   "**E-L1:** loudness error of the generated audio, computed with Video-Foley's own evaluation code.",
   "**FAD (Fréchet Audio Distance):** compares the *distribution* of embeddings (PANNs network) of generated and real "
   "audio. Lower = more realistic overall. It does not see timing.",
   "**CLAP-A / CLAP-T:** similarity of the generated audio to the real audio (A) or to the text prompt (T) in a joint "
   "audio-text embedding. Higher is better."])
H2("10.6 Statistics: is a difference real?")
B(["**Paired bootstrap over recordings:** resample the test *recordings* with replacement 2,000 times and recompute the "
   "difference between two systems on the same clips each time. Recordings (not clips) are resampled because clips of "
   "one recording are similar.",
   "From the 2,000 differences we read the **95% confidence interval** and a **one-sided p-value** (how often the "
   "difference goes the wrong way).",
   "**Pre-registration:** before each experiment we wrote down which comparison decides each claim and the pass rule "
   "(rules C1–C14 in `docs/PAPER_EVIDENCE_PLAN.md`). This prevents choosing the favourable test after seeing the data. "
   "Rules that failed are reported as failed."])

# =================================================================== PART C
H1("11. The journey: what we did, why, and what changed")
P("This section tells the story in the order it happened. Each step says **why** it was needed, **what** we did, "
  "**what we found**, and **what changed** because of it. The figure below is the map.")
FIGURE("f7_kaggle.png", "Every job of the project. Blue: training or feature jobs. Yellow: jobs using Video-Foley's "
       "released models. Grey: MMAudio. White: analyses on the laptop. Orange: outputs for people (listening test, "
       "paper, thesis).", width=15.5)
H2("11.1 Design and code (30 Oct – 2 Nov)")
B(["**Why:** before spending GPU time we needed the exact rules of the benchmark and a model idea worth testing.",
   "**What:** studied Video-Foley's paper, code and checkpoints, MMAudio and about 20 related papers; re-implemented "
   "Video-Foley's targets, loss and metrics line by line; re-implemented Video2RMS so its released checkpoint loads "
   "exactly; built EnvFormer, the event targets, the renderer, decoding, training and evaluation; wrote automated tests "
   "on synthetic data (23 now).",
   "**Found:** on synthetic data the event head found onsets far better than reading them off a curve (F1 0.996 vs "
   "0.84), and frame voting cut the median timing error from 4.9 to 2.9 ms. Automatic onsets matched human labels "
   "(median 0.4 ms).",
   "**Changed:** the first paper was narrowed to Stage 1 only (EnvFormer); Stage 2 became future work."])
H2("11.2 Jobs 1 and 2: first real results (2–3 Nov)")
B(["**Why:** get features for all 2,944 clips once, then train the first four models: EnvFormer, EnvFormer without "
   "votes, EnvFormer without events (dense only), and Video2RMS's architecture on our features.",
   "**Found:** EnvFormer beat the Video2RMS architecture (E-L1 0.0364 vs 0.0409, ±3 dB 43.8 vs 40.2%) with 6× fewer "
   "weights, and its events timed hits better than its curve. But two things looked wrong: (1) our numbers could not be "
   "compared with the published ones — even a trivial \"almost silent\" prediction scored 80% at ±1 dB; (2) timing was "
   "stuck around 15 ms median, about the size of a frame, and votes gave almost no gain.",
   "**Changed:** instead of tuning the model, we stopped to find out *why* (Job 3)."])
H2("11.3 Job 3: diagnostics — two hidden problems (3 Nov)")
P("**Problem 1: the frames were not where we thought.** Greatest Hits video runs at 29.97 fps. Like many pipelines, "
  "Job 1 extracted frames with `ffmpeg fps=30`, which assumes frame i shows time i/30. It does not: to reach 30 fps "
  "ffmpeg repeats or drops frames, so the picture is up to **30 ms** away from the assumed time (mean 8.5 ms over 943 "
  "clips; 585 clips contain a repeated frame). For a model trying to place hits within 10 ms, this is serious noise.")
PFIG("fig_frame_offsets.png", "Frame timing after `fps=30` extraction. (a) One clip: a repeated frame at the start, then "
     "a slow drift as the 29.97 and 30 fps grids slide apart. (b) The error over all frames of 943 clips.", width=15.5)
READ(["Left: the vertical axis is how far the shown picture is from the time the model assumed. A perfect pipeline "
      "would be a flat line at 0. Instead there is a jump (a repeated frame) and a steady drift.",
      "Right: almost every frame is off, by up to about 17 ms and occasionally 30 ms. **Conclusion:** decode every real "
      "frame with its true timestamp (data version 2)."])
P("**Problem 2: the accuracy rule can be gamed.** The official rule ignores steps where both prediction and truth are "
  "silent. About 75% of all steps are silent. A model that never predicts exact silence is therefore scored on all "
  "steps, most of them nearly silent and easy. \"Always predict class 1\" scores 83% at ±3 dB under the official rule but "
  "only 34% when silent-truth steps are dropped. We added **active-step accuracy** (section 10.1).")
P("**We also proved our protocol matches Video-Foley's** by finding which scoring variant reproduces their published "
  "rows, and later by running their released model (Job 4).")
H2("11.4 The audit: how precisely can video time a hit at all? (3 Nov)")
B(["**Why:** even with correct frames, timing below ~15 ms was hard. Was the model weak, or is there a limit in the "
   "data itself?",
   "**What:** a test with no model at all. For each of 18,602 labelled hits we take a simple motion signal (frame "
   "difference) at the true frame times around the hit. Because hits fall at random positions inside frames, averaging "
   "thousands of them gives a motion profile with 1 ms resolution. Then each recording's profile is fitted with a time "
   "shift, giving that recording's lag between visible motion and labelled sound.",
   "**Found:** motion peaks about 50 ms before the hit (stick coming down) and is lowest 25 ms after. The lag differs "
   "between recordings with a spread (standard deviation) of **23.5 ms**, very reliably (odd vs even hits agree, "
   "r = 0.93). About 11 ms of this is explained by material (soft surfaces like grass sound later); about 21 ms is a "
   "per-recording offset, most likely a small audio-video start offset in each file.",
   "**Changed:** no video-only model can see a per-file offset, so it limits 10 ms timing for *every* model. We therefore "
   "also report timing after recording-level calibration, and we reported the audit itself as a finding."])
PFIG("fig_audit.png", "The model-free audit. (a) Motion around 18,602 labelled hits at true frame times. (b) The "
     "motion-to-hit lag of each of 579 recordings with at least 16 hits.", width=15.5)
READ(["(a) Read the curve from left to right as time around a hit (0 = labelled hit). Motion rises while the stick "
      "swings down, peaks 50 ms before the hit, drops at contact.",
      "(b) Each bar counts recordings with a given lag. If audio and video were perfectly aligned in every file, all "
      "recordings would sit in one narrow bar. Instead they spread over about ±25 ms. The tall bar at the right edge "
      "collects recordings whose lag reached the ±60 ms search limit."])
H2("11.5 Jobs 1b and 2b: fixed data, every claim tested (3–4 Nov)")
B(["**Why:** with the problems understood, rebuild the data correctly and test every claim with 3 seeds and the "
   "pre-registered rules.",
   "**Job 1b:** every real frame decoded once with its true timestamp; Synchformer fed the frames nearest its 25 fps "
   "sampling times; event targets measured from true frame times.",
   "**Job 2b:** 23 runs on two T4 GPUs (≈ 7.5 h): EnvFormer (no votes, main model at that time), frame-level events, "
   "dense only, re-synced training (11.7), the same model on the old data (to measure the timestamp fix), a ReWaS-style "
   "regressor and the Video2RMS architecture — mostly with 3 seeds.",
   "**Found:** true timestamps help (F1@10 ms +0.046, p < 0.001); explicit events beat the dense curve (F1@25 +0.058); "
   "predicted decay is physical (ρ 0.66). Two rules failed (11.7)."])
H2("11.6 Job 4: Video-Foley's own released model (3–4 Nov)")
B(["**Why:** reviewers trust a comparison against the authors' released model run through *their* pipeline more than a "
   "re-implementation.",
   "**What:** ran their Video2RMS checkpoint with their own ffmpeg commands, RAFT optical flow, BN-Inception features "
   "and evaluation code.",
   "**Found:** it reproduces their published table (16.4 / 35.7 / 50.0% vs 16.5 / 36.1 / 50.6%). EnvFormer beats it on "
   "every measure (E-L1 −0.009, ±3 dB +8.6 points, F1@25 ms +0.260, all p < 0.001)."])
H2("11.7 Two ideas that did not work (and what they taught us)")
B(["**Strict within-frame timing (rule C1).** Continuous event times beat frame-centred events at 10 ms (+0.044), but "
   "for hits in the correct frame the predicted position was not better than guessing the frame centre (8.2 vs 7.9 ms). "
   "A later analysis, clearly labelled as post hoc, showed the information *is* there (the predicted position follows "
   "the true one, r = 0.29 vs 0.00 for the frame-level model; after removing recording offsets the error drops below "
   "the centre guess, 7.24 vs 7.71 ms, p < 0.001). The per-recording offsets hide it. **Changed:** the title does not "
   "claim sub-frame localisation.",
   "**Re-synced training (rule C7).** Idea: remove each training recording's audited offset from its sound targets. "
   "Result: timing got *worse* (F1@10 −0.039). **Lesson:** part of the offset is visible in the video (how the person "
   "strikes), and the model was already using it; removing it from the targets removed a useful signal. Reported as a "
   "negative result."])
H2("11.8 Jobs 2c and 2d: votes confirmed, a fair ReWaS baseline (4–5 Nov)")
B(["**Job 2c — votes with 3 seeds.** With one seed, votes looked marginal. With three seeds they gave a small but "
   "consistent gain: F1@10 +0.015, F1@50 +0.014, active ±3 dB +0.4 points (all p ≤ 0.006). **Changed: the final model "
   "is EnvFormer with votes** (\"full\").",
   "**Job 2d — the ReWaS-style regressor, selected fairly.** Under the official rule, its best checkpoint was an early, "
   "almost flat, near-silent model with 83% at ±3 dB and *no detectable onsets* — the loophole in action. Selecting by "
   "active-step E-L1 still picked flat models. Selecting by active ±3 dB accuracy gave a proper model, used everywhere "
   "since. **Found:** it has lower linear E-L1 than ours (0.028 vs 0.035) but is worse at ±3 dB (−1.2 points) and much "
   "worse in timing (F1@25 0.532 vs 0.647). An L2 regressor predicts the *average* of possible curves, which lowers "
   "average amplitude error but smears onsets. We report this trade-off openly."])
H2("11.9 Job 5: does it help real audio? Editing (4–5 Nov)")
B(["**Why:** a better curve only matters if the generated sound gets better.",
   "**What:** ran Video-Foley's released RMS2Sound generator with their exact settings (200 DDIM steps, guidance 3.5, "
   "their prompts) on 240 test clips, driven by the ground-truth curve, our curve and Video-Foley's own curve. Same prompt "
   "and same random seed per clip, so **only the curve differs**. Plus 40 clips where one predicted event was removed, "
   "moved 150 ms later, or given a 4× longer decay.",
   "**Found:** hit timing in the audio improved strongly (F1@50 0.690 vs 0.517); edits worked (removed hit gone in 97.5% "
   "of clips; moved hit at the new time in 95%; decay 3.36× longer)."])
H2("11.10 Job 6 and quality scoring: final model, ReWaS and MMAudio (5 Nov)")
B(["**Job 6a:** the same generator test with the final model and the ReWaS-style curves.",
   "**Job 6b:** MMAudio (large, 44 kHz) on the same clips, with the video plus a material/action prompt, and with video "
   "only. Output resampled to 16 kHz and level-normalised like the others.",
   "**Quality (on the laptop):** FAD (PANNs embeddings) and CLAP similarity for every condition. Installing the usual "
   "FAD toolkit from GitHub was blocked, so we re-implemented its PANNs model and checked that the released weights load "
   "exactly and recognise the sounds correctly.",
   "**Found:** same generator → same quality, better timing; the regressor's lower E-L1 did not give better audio; "
   "MMAudio sounds best (FAD 48.9) but places hits ~60 ms late and scattered (F1@50 0.27)."])
H2("11.11 The listening test (5 Nov)")
B(["**Why:** numbers are not people. Do listeners also hear the timing difference?",
   "**What:** a web page (\"Drumstick Sync Test\") showing the same silent clip twice with two soundtracks: 12 pairs "
   "ours vs Video-Foley (same generator), 12 pairs ours vs MMAudio, and 2 attention checks (real audio vs the same audio "
   "300 ms late). Loudness of each pair matched (−26 LUFS); order and sides random; answers unlock only after both videos "
   "play. Questions: which has the sounds at the right moments, and which sounds more real. Listeners send back a short "
   "result code (checked by a checksum).",
   "**Rule change, made before any participant data:** a pilot run by the author suggested that people may pick the "
   "better-sounding soundtrack for both questions. So the pass rule (C14) now tests timing against Video-Foley only (same "
   "generator, so only timing differs); the MMAudio comparison is still reported in full. The change and its reason are "
   "recorded with the date. The author's own run is excluded.",
   "**Status:** collecting codes in `results/listening/codes.txt`; scoring with `tools/analyze_listening.py` "
   "(needs at least 15 valid listeners)."])
H2("11.12 Writing (5 Nov)")
P("All figures are generated by one script from the saved results (`tools/make_paper_figs.py`). The ICME paper and the "
  "M.Tech thesis are written in LaTeX and built by `tools/build_docs.py`, which also checks page counts, undefined "
  "references and text running into the margins. Part E describes both documents.")
H2("11.13 Summary of decisions")
TABLE(["Decision", "Because", "Effect"], [
    ["Focus the first paper on Stage 1", "Stage 1 decides timing and is the weakest published part", "a clear, testable claim"],
    ["Copy Video-Foley's targets, loss, metrics exactly", "fair comparison; their generator works with our curves",
     "direct comparison and audio test possible"],
    ["Keep Video-Foley's generator fixed", "any audio change must come from our curve", "clean causal test (C9, C13)"],
    ["Decode true frame timestamps", "fps=30 extraction misplaced frames by up to 30 ms", "F1@10 +0.046"],
    ["Report active-step accuracy", "official rule rewards near-silent output", "fair loudness ranking"],
    ["Audit the dataset, report calibrated timing", "per-recording offsets of ~±20 ms limit 10 ms timing", "honest timing claims"],
    ["Adopt votes after 3 seeds", "small but consistent gain", "final model = full"],
    ["Select ReWaS on active ±3 dB", "official selection picked a flat degenerate model", "strongest fair baseline"],
    ["Drop the sub-frame title", "pre-registered C1 failed", "title: \"Seeing Sound Events …\""],
    ["Narrow the listening-test rule (before data)", "timing answers vs MMAudio may follow audio quality",
     "test isolates the curve"],
], [5.0, 6.6, 5.4], size=8.6)

# =================================================================== PART D
H1("12. Results at a glance: every pre-registered rule")
P("Each claim was tied to a comparison and a pass rule **before** its experiment ran. Here is every rule and its outcome. "
  "All p-values come from the paired bootstrap over test recordings.")
TABLE(["Rule", "Claim", "Result", "Verdict"], [
    ["C1", "sub-frame timing", "continuous events beat frame-level events at 10 ms (+0.044) but not the frame-centre guess "
     "inside the frame (8.2 vs 7.9 ms)", "**fails** (2nd part)"],
    ["C2", "true timestamps help", "F1@10 +0.046, F1@25 +0.034 (p < 0.001)", "passes"],
    ["C3", "events beat a dense curve", "F1@25 +0.058, F1@50 +0.061; loudness unchanged", "passes"],
    ["C4", "decay is physical", "ρ 0.66 > curve fit 0.57 > material only 0.24; 0.48 within a material", "passes"],
    ["C5", "better loudness than baselines", "vs Video2RMS arch. yes; vs ReWaS-style: ±3 dB yes, E-L1 no", "**partly**"],
    ["C6", "frame votes help", "F1@10 +0.015, ±3 dB +0.4 pt, 3 seeds (p ≤ 0.006)", "passes"],
    ["C7", "re-synced training helps", "F1@10 −0.039", "**fails**"],
    ["C8", "beats Video-Foley's released model", "E-L1 −0.009, ±3 dB +8.6 pt, F1@25 +0.260", "passes"],
    ["C9", "better-timed generated audio", "same generator: F1@50 +0.173 (no-vote model), +0.188 (final)", "passes"],
    ["C10", "events are usable controls", "remove 2.5% vs 97.5%; shift 95% vs 15%; rest of clip unchanged", "passes"],
    ["C11", "better timing than MMAudio", "F1@50 +0.436 (with prompt), +0.441 (video only)", "passes"],
    ["C12", "regressor's E-L1 ≠ better audio", "audio F1@50 +0.061 for ours", "passes"],
    ["C13", "no loss of audio quality", "FAD −0.8 [−3.3, +2.3]; CLAP-A +0.002", "passes"],
    ["C14", "listeners prefer our timing", "needs ≥ 15 listeners", "**pending**"],
], [1.0, 4.2, 9.2, 2.6], size=8.6)

H1("13. Results, table by table and figure by figure")
H2("13.1 The metric loophole and the Video-Foley reproduction")
PFIG("fig_loophole.png", "Accuracy within ±3 dB under the official rule and on active steps.", width=11.5)
READ(["Two groups of bars: left = the official rule, right = our active-step rule. Each colour is one system.",
      "Under the official rule the grey bar (\"always predict class 1\", a model that learned nothing) and the "
      "officially selected ReWaS-style model score 83% — far above every real model. On active steps they fall to 34% "
      "and 41%, and EnvFormer (blue) is best at 45%.",
      "**Meaning:** the official rule can be gamed by near-silent output. Active-step accuracy is the fair measure."])
TABLE(["Video2RMS", "E-L1", "±1 dB", "±3 dB", "±6 dB"], [
    ["published (Video-Foley paper)", "0.080", "16.5", "36.1", "50.6"],
    ["released checkpoint, their own code", "0.083 (µ-law)", "16.4", "35.7", "50.0"],
    ["released checkpoint, our protocol (official / active)", "0.044 / 0.046 (linear)", "16.5 / 18.2", "35.7 / 36.8",
     "49.9 / 51.0"],
], [6.6, 3.4, 2.3, 2.3, 2.4], size=8.8)
P("**Meaning:** we compare against the real published system, not a weaker copy.", size=9.5, color=INK2)

H2("13.2 Main results: loudness and timing")
TABLE(["Model", "E-L1 ↓", "±1 dB", "±3 dB", "±6 dB", "F1@10", "F1@25", "F1@50", "median ms", "weights"], [
    ["Video-Foley (released)", "0.044", "18.2", "36.8", "51.0", ".174", ".388", ".580", "21.6", "–"],
    ["Video2RMS arch. (our features)", "0.040", "21.2", "41.9", "57.2", ".241", ".511", ".713", "18.0", "82.7 M"],
    ["ReWaS-style", "**0.028**", "**23.5**", "44.2", "59.5", ".245", ".532", ".736", "17.9", "4.0 M"],
    ["EnvFormer dense only", "0.035", "23.0", "45.1", "61.1", ".305", ".576", ".718", "13.3", "13.4 M"],
    ["**EnvFormer (full)**", "0.035", "23.1", "**45.4**", "**61.4**", "**.358**", "**.647**", "**.793**", "**12.4**",
     "13.5 M"],
], [4.4, 1.4, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.6, 1.4], size=8.4)
P("Accuracy on active steps (%). F1 against human hit labels. Mean of 3 seeds (Video2RMS architecture and Video-Foley: "
  "1 run). Bold = best.", size=9, color=INK2)
B(["**vs Video-Foley:** better on every measure (all p < 0.001); median timing error 12.4 instead of 21.6 ms.",
   "**Features vs model:** Video-Foley's architecture on our features already improves (41.9% at ±3 dB), so modern "
   "features help; EnvFormer adds +3.5 points and +0.136 F1@25 on the same features with 6× fewer weights.",
   "**vs ReWaS-style:** it wins linear E-L1 and ties at ±1 dB; EnvFormer wins ±3/±6 dB and all timing measures by a "
   "wide margin (F1@25 +0.115)."])
PFIG("fig_tolerance_thesis.png", "Onset F1 against human labels as the matching tolerance grows (test set, mean over seeds).",
     width=13.5)
READ(["The horizontal axis is how close (in ms) a predicted hit must be to a labelled hit to count. Further right = more "
      "forgiving, so every curve rises.",
      "Higher is better. EnvFormer's events (thick blue) are on top at every tolerance; the gap is largest between 10 and "
      "30 ms, exactly where timing matters for sharp sounds.",
      "Video-Foley (dotted orange) is lowest: even at a forgiving 100 ms it scores below EnvFormer at 40 ms."])
PFIG("fig_example.png", "A test clip chosen at the **median** of EnvFormer's per-clip F1@25 (not a best case); 3 s shown "
     "on the µ-law scale.", width=12.5)
READ(["Grey area = the true loudness; dotted vertical lines = the labelled hits.",
      "Top (ours): blue stems are the predicted events, sitting right on the labelled hits; the blue curve is the dense "
      "output.",
      "Bottom (baselines): the ReWaS-style curve (green dashed) rises early and is wide; Video-Foley's (orange) is late "
      "and low. On this quiet clip EnvFormer over-estimates the loudness of the hits — an honest example, not a "
      "cherry-picked one."])

H2("13.3 Ablations: what each part adds")
TABLE(["Model", "E-L1", "±3 dB", "F1@10", "F1@25", "F1@50", "median ms"], [
    ["**EnvFormer (full)**", "0.035", "45.4", ".358", ".647", ".793", "12.4"],
    ["no frame votes", "0.035", "45.0", ".343", ".634", ".779", "12.7"],
    ["frame-level events (hit at frame centre)", "0.035", "45.2", ".299", ".602", ".773", "14.7"],
    ["dense only (onsets read off the curve)", "0.035", "45.1", ".305", ".576", ".718", "13.3"],
    ["no votes, old 30 fps frame times", "0.036", "44.1", ".297", ".600", ".771", "15.0"],
], [6.2, 1.6, 1.6, 1.6, 1.6, 1.6, 2.0], size=8.6)
B(["**Explicit events** (full vs dense only): F1@25 +0.071 at the same loudness accuracy → events are the main source "
   "of the timing gain.",
   "**Continuous time** (full vs frame-level): F1@10 +0.059, mostly from hits just across a frame boundary that a "
   "frame-level detector can never reach within 10 ms.",
   "**Votes:** +0.015 F1@10 — small but consistent over 3 seeds, and it carries through to generated audio (+0.015 F1@50).",
   "**True timestamps:** +0.046 F1@10 over the old 30 fps frames."])
PFIG("fig_kshot.png", "Onset F1 at 10 ms (left) and 25 ms (right) after calibrating each clip with K labelled hits from "
     "other clips of the same recording.", width=15.5)
READ(["Left to right: no calibration (\"raw\"), then 1, 3, 10 hand-labelled hits, then all other clips of the recording.",
      "One hit is too noisy and slightly hurts; three hits already raise EnvFormer's F1@10 from 0.358 to 0.397, ten hits "
      "to 0.448. The ranking of systems never changes.",
      "**Meaning:** much of the remaining error is a per-recording offset (as the audit predicted). In practice a sound "
      "designer could tap three hits and the rest of the scene would snap into sync."])

H2("13.4 Physically meaningful decay")
TABLE(["Model", "Event head", "Curve fit", "Material only", "Within material"], [
    ["Video-Foley (released)", "–", "0.398", "0.224", "–"],
    ["Video2RMS arch.", "–", "0.516", "0.215", "–"],
    ["ReWaS-style", "–", "0.541", "0.226", "–"],
    ["**EnvFormer (full)**", "**0.659**", "0.594", "0.229", "**0.493**"],
], [5.0, 3.0, 3.0, 3.0, 3.0], size=8.8)
P("Spearman correlation between predicted and measured decay of matched hits (about 8,300 hits).", size=9, color=INK2)
PFIG("fig_decay.png", "Decay time per material: median (dot) and middle 50% (line) over matched test hits, measured in the "
     "audio (hollow grey) and predicted from video (blue).", width=12.5)
READ(["Each row is a material, sorted by how long its sound rings (measured). The horizontal axis is decay time in ms "
      "on a log scale.",
      "If the model were perfect, each blue dot would sit on its grey dot. They mostly do: metal, drywall and tile ring "
      "longest; rock, grass and dirt are dead — and the model got this order **from video alone**.",
      "Glass is the clearest miss (predicted longer than measured); gravel and water are noisy sounds rather than "
      "decaying ones."])

H2("13.5 Generated audio: same generator, better timing")
TABLE(["Curve / system", "F1@25", "F1@50", "E-L1", "hit-count error", "FAD ↓", "CLAP-A ↑"], [
    ["ground truth (upper limit)", ".751", ".799", ".0087", "4.78", "69.2", ".590"],
    ["**EnvFormer (full)**", "**.533**", "**.705**", "**.0135**", "4.65", "68.9", ".587"],
    ["EnvFormer, no votes", ".518", ".690", ".0138", "4.83", "68.7", ".586"],
    ["ReWaS-style", ".472", ".644", ".0145", "6.27", "68.6", ".585"],
    ["Video-Foley", ".346", ".517", ".0160", "4.97", "69.7", ".585"],
    ["MMAudio (video + prompt)", ".138", ".269", ".0255", "5.49", "**48.9**", "**.645**"],
    ["MMAudio (video only)", ".137", ".264", ".0449", "12.06", "84.8", ".533"],
], [5.2, 1.7, 1.7, 1.8, 2.4, 1.8, 2.0], size=8.6)
B(["Top five rows use **the same generator, prompt and seed**; only the curve differs. Our curve raises F1@50 from 0.517 "
   "to 0.705 (+0.188 [+0.156, +0.220]), closing **two thirds** of the gap to the ground-truth curve.",
   "**Quality is unchanged:** FAD and CLAP are the same for all curves (FAD difference −0.8 [−3.3, +2.3]). Even the "
   "ground-truth curve gives the same FAD, which shows FAD measures the generator, not timing.",
   "**ReWaS-style:** its lower curve E-L1 does *not* give better audio: less well timed (−0.061 F1@50) with more extra or "
   "missing hits (hit-count error 6.27 vs 4.65)."])
PFIG("fig_audio.png", "Timing (F1@50 ms) against quality (FAD, lower is better) of the generated audio.", width=11.5)
READ(["Up = better timing; left = better quality. Ideal is the top-left corner.",
      "The envelope-driven systems form a vertical column at FAD ≈ 69: changing the curve moves a system *up or down* "
      "without changing its quality. EnvFormer is the highest point below the ground-truth curve.",
      "MMAudio with a prompt is far to the left (best quality) but at the bottom (poor timing); without the prompt it is "
      "bad on both. **Meaning:** good sound and good timing are different problems; the natural next step is a strong "
      "generator driven by our events (Phase II)."])

H2("13.6 Editing predicted events")
TABLE(["Measure (40 test clips)", "Value"], [
    ["hit present in the unedited audio", "97.5%"],
    ["hit present after REMOVE", "2.5%"],
    ["onset at the new time after SHIFT +150 ms (chance level)", "95.0% (15.0%)"],
    ["onset still at the old time after SHIFT", "0.0%"],
    ["measured decay after DECAY ×4 (median ratio; clips longer)", "×3.36 (95%)"],
    ["rest of the clip unchanged (RMS correlation, remove / shift / decay)", "0.995 / 0.994 / 0.994"],
], [12.0, 5.0], size=8.8)
PFIG("fig_edit.png", "Editing one predicted event of a test clip (the clip whose decay ratio is closest to the median).",
     width=10.5)
READ(["Each row is one version of the same clip. Dashed black = the condition rendered from the (edited) event list; "
      "blue = loudness of the audio the generator produced; the orange dotted line marks the edited hit.",
      "Remove: the hit disappears. Shift: it moves 150 ms later and nothing is left at the old time. Decay ×4: it rings "
      "much longer. A dense predictor offers no such handle."])

H2("13.7 MMAudio in detail")
B(["MMAudio's onsets are a median **60 ms late** relative to the labels (47 ms without the prompt) and widely scattered.",
   "Checks rule out a pipeline error: the video given to MMAudio matches the original at frame offset 0, and its output "
   "level was barely changed by normalisation.",
   "Even shifting MMAudio by its best constant amount (chosen after the fact, +80 ms) gives only F1@50 0.38, against 0.705 "
   "for EnvFormer without any shift.",
   "A 60 ms lag is close to the range where late sound often goes unnoticed in broadcast, so casual listeners may not "
   "hear it — but it is large for Foley editing, and it is what motivates Phase II."])

H2("13.8 Listening study (pending)")
P("The rule C14 needs at least 15 valid listeners. Listeners who pick the 300 ms late copy in either attention check are "
  "excluded. The paper and thesis contain red `[pending]` markers for: the number of listeners, the share of timing "
  "choices for our soundtrack vs Video-Foley's with its 95% interval and p-value, and the timing and realism shares vs "
  "MMAudio. They will be filled in by running `python tools/analyze_listening.py results/listening/codes.txt`.")

H1("14. Limitations, and what the results do not show")
B(["**Lowest linear E-L1 is not ours:** an L2 regressor wins it. We report the trade-off (it smears onsets).",
   "**No within-frame claim on raw labels:** pre-registered C1 failed; post-hoc evidence is labelled as post hoc.",
   "**Re-synced training failed** and is reported as a negative result.",
   "**One dataset:** Greatest Hits (drumstick impacts and scratches). Long, overlapping or continuous sounds (speech, "
   "music, engines) may need richer event models.",
   "**Audio quality is limited by the fixed generator** (Video-Foley's), by design. MMAudio sounds better.",
   "**Frozen features:** the video encoders are not adapted to this task.",
   "**Benchmark noise:** per-recording offsets of about ±20 ms limit how precisely timing below 20 ms can be measured.",
   "**Listening study:** small, and listeners come from the author's network."])

# =================================================================== PART E
H1("15. The paper and the thesis")
TABLE(["", "ICME paper", "M.Tech thesis"], [
    ["File", "`paper/main.tex` → `paper/main.pdf`", "`thesis/MTech_thesis.tex` + `thesis/chapters/` → `MTech_thesis.pdf`"],
    ["Format", "IEEE two-column conference style, anonymous (double-blind), 6 pages including references",
     "Amrita School of Computing template (Dissertation Phase I), 57 pages"],
    ["Contents", "abstract, introduction, related work, method, timing-faithful data and evaluation, experiments "
     "(3 tables, 6 figures), conclusion, 34 references", "title page, bonafide certificate, acknowledgement, abstract, "
     "contents, abbreviations, symbols; 5 chapters (introduction, literature survey, proposed work, results and "
     "inferences, conclusion and Phase II); 48 references; appendix (hyperparameters, compute jobs, code, reproduction)"],
    ["Still to fill", "listening-test numbers (red `[pending]`)", "your name, register number, guide's name and "
     "designation (marked `FILL IN` at the top of the main file); listening-test numbers"],
], [2.4, 7.0, 7.6], size=8.6)
B(["**Build both PDFs:** `python tools/build_docs.py` (copies figures and bibliography into `thesis/`, runs pdflatex and "
   "bibtex, reports pages, undefined references and lines running into the margin). Each folder also compiles on "
   "Overleaf as it is.",
   "**Figures:** `python tools/make_paper_figs.py` regenerates every figure from the saved results.",
   "**Template note:** the department's class file had unbalanced braces (it only compiled with errors). The copy in "
   "`thesis/` fixes them without changing the layout; the original folder is untouched.",
   "**ICME template:** the official ICME 2027 author kit was not online yet; recent ICME calls used IEEE style, 6 pages "
   "including references and double-blind review. When the kit appears, the text moves over unchanged."])

H1("16. Next steps")
FIGURE("f8_timeline.png", "Timeline. Green: done. Blue: running. Light blue: planned.")
TABLE(["When", "Step"], [
    ["now – ~11 Nov", "Collect listening-test codes (aim for 15–20 listeners, headphones); confirm with the guide whether "
     "the anonymous test needs ethics approval."],
    ["~12 Nov", "Run the listening-test analysis; fill the `[pending]` numbers in the paper and thesis."],
    ["12–18 Nov", "Fill in title-page details; polish wording; guide's comments."],
    ["~19 Nov", "Draft to the guide."],
    ["Phase II", "**Stage 2 — our own generator.** Condition a strong flow-matching generator (MMAudio's network) on "
     "EnvFormer's events through a small zero-initialised adapter added to its frame-aligned conditioning, trained on "
     "audio alone (events are computed from audio during training). Goal: MMAudio-level sound with EnvFormer-level timing."],
    ["Phase II", "A second dataset with discrete sound events (e.g. AVSync15 or FoleyBench) to test generalisation; richer "
     "events (brightness, several sources, sustained sounds)."],
    ["Submission", "ICME 2027 (deadline to be confirmed when the call is published)."],
], [3.0, 14.0], size=8.8)

H1("17. Questions a guide or reviewer may ask")
TABLE(["Question", "Short answer"], [
    ["You still use Video-Foley's generator. What is actually yours?", "Stage 1: the model that decides when each sound "
     "happens and how loud it is. Keeping the generator fixed is deliberate: then any improvement in the audio can only "
     "come from our curve. Our own generator is Phase II."],
    ["Is the improvement real or luck?", "3 seeds per main model; every comparison is a paired bootstrap over test "
     "recordings; the main gains have p < 0.001 and confidence intervals far from zero."],
    ["Why not just report the official metric?", "Because a model that outputs almost-silence scores 83% under it. We "
     "report both, and use active-step accuracy (same steps for every model) as primary."],
    ["Why does the ReWaS-style model win E-L1?", "An L2 regressor predicts the average curve, which minimises average "
     "amplitude error but smears onsets. It loses on ±3 dB accuracy, on timing, and on the generated audio."],
    ["Is this just T-DEED's displacement head?", "T-DEED predicts frame offsets from labelled sports events. We learn "
     "continuous distances from audio, weight votes by learned uncertainty, merge them differentiably, add peak and "
     "decay, and train through a physical renderer. Votes are only one part; explicit events give most of the gain."],
    ["Why can't you show timing inside a frame?", "The dataset has per-recording audio-video offsets of about ±20 ms, "
     "larger than half a frame. Our audit measured them without any model. After removing them (post hoc), the "
     "within-frame skill is visible."],
    ["MMAudio sounds better. Why is your work useful?", "MMAudio places hits ~60 ms late and scattered (F1@50 0.27 vs "
     "0.705). Sound quality and timing are separate problems; explicit events solve timing and give editing control."],
    ["Why only Greatest Hits?", "It is the standard benchmark with human hit labels, needed to measure timing in ms. A "
     "second dataset is planned for Phase II."],
    ["Why freeze the video encoders?", "Small dataset (2,000 training clips): training large encoders would overfit, and "
     "freezing keeps a run under an hour on a free GPU."],
    ["Did you change any rule after seeing results?", "No. The one change (listening-test rule) was made before any "
     "participant data, with the date and reason recorded. Failed rules are reported as failed."],
    ["How much compute?", "Free Kaggle T4 GPUs only; about 50 minutes per EnvFormer run."],
], [5.2, 11.8], size=8.6)

# =================================================================== appendices
H1("Appendix A. Code map")
TABLE(["File or folder", "What is inside"], [
    ["foleyscore/rms.py", "exact Video-Foley RMS, filter, µ-law, class edges, filter kernel for the renderer"],
    ["foleyscore/targets.py", "onset detector, event targets (offset, peak, decay), brightness, target shifting"],
    ["foleyscore/streams.py", "timestamps of each feature stream; interpolation to frame times"],
    ["foleyscore/models/envformer.py", "EnvFormer: adapters, trunk, event head, vote merge, renderer, dense head, event list"],
    ["foleyscore/models/video2rms.py, rewas.py", "Video2RMS re-implementation (loads the released checkpoint); "
     "ReWaS-style regressor"],
    ["foleyscore/losses.py", "CE-GLS (exact), focal loss, event, vote (β-NLL) and render losses"],
    ["foleyscore/metrics.py, decode.py", "E-L1, accuracy, onset matching (Hungarian), F1, AP; argmax / expectation / Viterbi"],
    ["foleyscore/engine.py, train_stage1.py", "model building, loss, evaluation, training loop, checkpoint choice"],
    ["foleyscore/features/, data/", "DINOv2, frame-difference, Synchformer extractors; splits, labels, clip files"],
    ["foleyscore/eval/panns_wlc14.py", "PANNs Wavegram-Logmel network for FAD (port of the original, checked)"],
    ["kaggle/", "feature preparation, Video-Foley reference pipeline, generators (Video-Foley, MMAudio), notebooks 01–06"],
    ["tools/analyze_runs.py", "every loudness, timing, decay, calibration and bootstrap number of the results"],
    ["tools/av_audit.py, resync_map.py", "model-free audit; re-synced targets (negative result)"],
    ["tools/analyze_job5.py, audio_quality.py", "generated-audio timing and E-L1; FAD and CLAP"],
    ["tools/make_listening_test.py, analyze_listening.py", "listening-test media and scoring"],
    ["tools/make_paper_figs.py, build_docs.py", "all paper/thesis figures; build both PDFs"],
    ["tools/handbook_figs.py, make_handbook.py", "this handbook"],
    ["tests/test_stage1.py", "23 automated tests on synthetic data"],
    ["docs/PAPER_EVIDENCE_PLAN.md", "every decision rule, written before its experiment, and its verdict"],
], [5.6, 11.4], size=8.5)

H1("Appendix B. Glossary")
TABLE(["Term", "Meaning"], [
    ["Ablation", "Training the model again with one part removed, to measure what that part adds."],
    ["Activation (GELU)", "A simple non-linear function after a layer so the network can learn curved relationships."],
    ["Active-step accuracy", "Accuracy computed only on steps where the true sound is not silent (same steps for every model)."],
    ["AdamW", "A popular optimiser that adapts each weight's step size; \"W\" = weight decay applied separately."],
    ["Attention", "Each frame takes a weighted average of all frames' values, weighted by how well its query matches their "
     "keys. Lets far-apart frames share information."],
    ["AP", "Average precision: area under the precision–recall curve when detections are sorted by confidence."],
    ["β-NLL", "A version of the likelihood loss that keeps confident and uncertain predictions balanced in training."],
    ["Bootstrap", "Estimating uncertainty by resampling the data (here, test recordings) many times."],
    ["CE-GLS", "Cross-entropy with Gaussian label smoothing: being one class off costs less than being far off."],
    ["Checkpoint", "Saved weights of a model at some point in training."],
    ["CLAP", "A network that maps audio and text into one space; similarity there measures how alike they are."],
    ["Confidence interval (95%)", "The range in which the true value lies with 95% confidence."],
    ["ControlNet", "A trainable copy of part of a generator that injects a control signal (here the loudness curve)."],
    ["Conv1d", "A layer that slides a small window along time and combines neighbouring frames."],
    ["DDIM", "A fast sampling method for diffusion models (Video-Foley uses 200 steps)."],
    ["Differentiable", "The output changes smoothly with the input, so training gradients can flow through it."],
    ["Dropout", "Randomly switching off some values during training so the network does not rely on any single one."],
    ["E-L1", "Mean absolute loudness error (linear RMS)."],
    ["EMA", "Exponential moving average of the weights; a smoother copy used for evaluation."],
    ["Epoch", "One pass over all training clips."],
    ["F1", "Harmonic mean of precision and recall."],
    ["FAD", "Fréchet Audio Distance: distance between the embedding distributions of generated and real audio."],
    ["Flow matching", "A way of training generators (used by MMAudio) that turns noise into data along learned paths."],
    ["Frozen", "Weights are not changed during our training."],
    ["Hungarian matching", "Pairs predictions with true events one-to-one with the smallest total distance."],
    ["LayerNorm", "Rescales each vector to a standard range; keeps training stable."],
    ["LUFS", "A standard unit of perceived loudness, used to match the two soundtracks in the listening test."],
    ["Mean shift", "Repeatedly moving a guess to the weighted average of nearby points, finding a cluster's centre."],
    ["µ-law", "A companding curve that gives quiet sounds more resolution."],
    ["p-value", "How often a difference at least this large would appear by chance if there were no real difference."],
    ["Pre-registration", "Writing down the test and pass rule before running the experiment."],
    ["Residual connection", "Adding a block's input to its output (x + f(x)), so information passes easily."],
    ["RoPE", "Rotary position embedding: attention depends on the distance between frames."],
    ["Seed", "The random starting point of a training run."],
    ["Spearman ρ", "Correlation of ranks: 1 = same order, 0 = unrelated."],
    ["Spectral flux", "How much the spectrum increases from one moment to the next; jumps when a sound starts."],
    ["Transformer", "A network built from attention and MLP blocks with residual connections."],
    ["2AFC", "Two-alternative forced choice: the listener must pick one of two options."],
], [3.8, 13.2], size=8.4)

page_break()
H1("Appendix C. Key numbers")
TABLE(["Quantity", "Value"], [
    ["Clip, audio, video", "10 s · 16 kHz mono · 29.97 fps (300 frames, true timestamps)"],
    ["RMS target", "window 512 / step 128 / pad 192 samples · 1,250 steps (8 ms) · zero-phase elliptic filter"],
    ["Loudness classes", "64, µ-law µ = 63, silence below RMS 0.01 · accuracy ±1/3/6 dB = ±2/5/8 classes"],
    ["Onset detector", "STFT 1,024 / hop 64 (4 ms) · refine in [−15, +45] ms · median 0.4 ms vs human labels"],
    ["Features", "Synchformer 124 × 768 · DINOv2 300 × 400 · frame difference 300 × 64"],
    ["EnvFormer", "d 384 · 2 conv (k 5) · 6 Transformer layers, 6 heads, MLP 1,536 · dense 256 · dropout 0.1 · "
     f"{P_['envformer']:,} weights"],
    ["Votes / renderer", "K = 3 frames · bandwidth 0.35 frame · 2 mean-shift steps · β = 1 / attack 4 ms · τ 5 ms – 3 s"],
    ["Loss weights", "CE-GLS 1 · event 1 · vote 0.5 · render 0.5 · brightness 0.2"],
    ["Training", "AdamW 3·10⁻⁴, wd 0.05, 5% warm-up + cosine · 150 epochs · batch 32 · EMA 0.999 · ≈ 50 min on a T4"],
    ["Splits", "train 2,001 · validation 211 · test 732 clips (242 recordings)"],
    ["Final model (test)", "E-L1 0.035 · active ±1/3/6 dB 23.1/45.4/61.4% · F1@10/25/50 0.358/0.647/0.793 · median "
     "12.4 ms · AP 0.771 · decay ρ 0.659"],
    ["Video-Foley released (test)", "E-L1 0.044 · active 18.2/36.8/51.0% · F1 0.174/0.388/0.580 · median 21.6 ms"],
    ["Generated audio (240 clips)", "F1@50: truth 0.799 · ours 0.705 · ReWaS-style 0.644 · Video-Foley 0.517 · MMAudio 0.269"],
    ["Audio quality", "FAD: ours 68.9 · Video-Foley 69.7 · MMAudio 48.9 · CLAP-A 0.587 / 0.585 / 0.645"],
    ["Editing (40 clips)", "remove 2.5% vs 97.5% · shift 95% vs 15% · decay ×3.36 for ×4"],
    ["Dataset audit", "18,602 hits, 813 recordings · lag spread 23.5 ms · split-half r 0.93 · material 11 ms, recording 21 ms"],
    ["Frame-time error (fps=30)", "943 clips · mean 8.5 ms · max 30 ms · 585 clips with a repeated frame"],
], [4.6, 12.4], size=8.5)

H1("Appendix D. Compute jobs")
TABLE(["Job", "Content", "Output"], [
    ["1 / 1b", "cut 2,944 clips, audio targets, three feature streams; 1b with true frame timestamps", "gh-feats / gh-feats-v2"],
    ["2", "first 4 models (EnvFormer, no votes, dense only, Video2RMS arch.)", "results/job2"],
    ["3", "diagnostics: frame-time offsets, scoring variants, timing breakdown, decay per material", "results/job3"],
    ["2b", "23 runs: ablations, baselines, re-sync, old vs new data, mostly 3 seeds", "results/job2b"],
    ["4", "Video-Foley's released Video2RMS through its own pipeline", "results/job2b/results_vf"],
    ["2c / 2d", "votes with 3 seeds; ReWaS-style selected on active ±3 dB", "results/job2b"],
    ["5", "Video-Foley generator: ground truth, ours, Video-Foley curves; editing", "results/job5"],
    ["6a / 6b", "generator with final and ReWaS-style curves; MMAudio with and without prompt", "results/job6"],
    ["local", "audit, all analyses, FAD/CLAP, figures, listening test, paper, thesis, this handbook", "results/, paper/, thesis/"],
], [1.8, 10.6, 4.6], size=8.6)

H1("Appendix E. References")
refs = [
    "Lee, Im, Kim, Nam. Video-Foley: Two-stage video-to-sound generation via temporal event condition for Foley sound. "
    "IEEE/ACM TASLP 2025.",
    "Owens et al. Visually indicated sounds (Greatest Hits). CVPR 2016.",
    "Cheng et al. MMAudio: Taming multimodal joint training for high-quality video-to-audio synthesis. CVPR 2025.",
    "Iashin, Xie, Rahtu, Zisserman. Synchformer: Efficient synchronization from sparse cues. ICASSP 2024.",
    "Oquab et al. DINOv2: Learning robust visual features without supervision. TMLR 2024.",
    "Jeong, Kim, Chun, Lee. Read, Watch and Scream! Sound generation from text and video (ReWaS). AAAI 2025.",
    "Comunità et al. SyncFusion: Multimodal onset-synchronized video-to-audio Foley synthesis. ICASSP 2024.",
    "Chung, Lee, Nam. T-Foley: Temporal-event-guided Foley sound synthesis. ICASSP 2024.",
    "Ton, Hong, Yoo. TARO: Onset-aware conditioning for synchronized video-to-audio synthesis. ICCV 2025.",
    "Du et al. Conditional generation of audio from video via Foley analogies (CondFoleyGen). CVPR 2023.",
    "Wan et al. Action Dubber: Timing audible actions via inflectional flow. ICML 2025.",
    "Li et al. EchoFoley: Event-centric hierarchical control for video grounded creative sound generation. CVPR 2026.",
    "Li et al. FoleyDirector: Fine-grained temporal steering for video-to-audio generation. CVPR 2026.",
    "Dixit et al. FoleyBench: A benchmark for video-to-audio models. ICASSP 2026.",
    "Xarles et al. T-DEED: Precise event spotting in sports videos. CVPR Workshops 2024.",
    "Hong et al. Spotting temporally precise, fine-grained events in video (E2E-Spot). ECCV 2022.",
    "Seitzer et al. On the pitfalls of heteroscedastic uncertainty estimation (β-NLL). ICLR 2022.",
    "Engel et al. DDSP: Differentiable digital signal processing. ICLR 2020.",
    "Lin et al. Focal loss for dense object detection. ICCV 2017.",
    "Su et al. RoFormer: Rotary position embedding. Neurocomputing 2024.",
    "Liu et al. AudioLDM: Text-to-audio generation with latent diffusion models. ICML 2023.",
    "Zhang, Rao, Agrawala. Adding conditional control to text-to-image diffusion models (ControlNet). ICCV 2023.",
    "Kilgour et al. Fréchet Audio Distance. Interspeech 2019. · Kong et al. PANNs. IEEE/ACM TASLP 2020.",
    "Wu et al. Large-scale contrastive language-audio pretraining (CLAP). ICASSP 2023.",
    "ITU-R BT.1359-1. Relative timing of sound and vision for broadcasting. 1998.",
    "The full list (48 entries, with all authors) is in `paper/refs.bib` and the thesis bibliography.",
]
for i, r in enumerate(refs, 1):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.8)
    p.paragraph_format.first_line_indent = Cm(-0.8)
    p.paragraph_format.space_after = Pt(2)
    runs(p, f"[{i}]  {r}", size=9)

# footer with page numbers
for s in doc.sections:
    fp = s.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = fp.add_run("FoleyScore · EnvFormer project handbook · page ")
    r.font.size = Pt(8)
    r.font.color.rgb = INK2
    r2 = fp.add_run()
    for kind, txt in (("begin", None), ("instr", "PAGE"), ("separate", None), ("end", None)):
        if kind == "instr":
            it = OxmlElement("w:instrText")
            it.set(qn("xml:space"), "preserve")
            it.text = txt
            r2._r.append(it)
        else:
            fc = OxmlElement("w:fldChar")
            fc.set(qn("w:fldCharType"), kind)
            r2._r.append(fc)
    r2.font.size = Pt(8)

doc.core_properties.title = "FoleyScore · EnvFormer project handbook (complete edition)"
doc.core_properties.subject = "Explicit, editable sound-event prediction for well-timed video-to-Foley generation"
doc.save(OUT)
print("wrote", OUT)
