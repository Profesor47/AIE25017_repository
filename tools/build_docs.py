"""Build the ICME paper and the M.Tech thesis.

Copies the shared figures and bibliography into thesis/ (so each folder can be uploaded to Overleaf on
its own), then runs pdflatex + bibtex on both documents and reports warnings that matter.

    python tools/build_docs.py              # paper + thesis
    python tools/build_docs.py --only paper
"""
import argparse
import glob
import os
import re
import shutil
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = {"paper": ("paper", "main"), "thesis": ("thesis", "MTech_thesis")}
MIKTEX = os.path.expandvars(r"%LOCALAPPDATA%\Programs\MiKTeX\miktex\bin\x64")


def tool(name):
    for d in (MIKTEX, ""):
        p = os.path.join(d, name + (".exe" if os.name == "nt" else "")) if d else shutil.which(name)
        if p and os.path.exists(p):
            return p
    raise SystemExit(f"{name} not found: install MiKTeX or TeX Live, or upload the folder to Overleaf")


def sync():
    src, dst = os.path.join(ROOT, "paper"), os.path.join(ROOT, "thesis")
    os.makedirs(os.path.join(dst, "figs"), exist_ok=True)
    for f in glob.glob(os.path.join(src, "figs", "*.pdf")) + glob.glob(os.path.join(src, "figs", "*.tex")):
        shutil.copy2(f, os.path.join(dst, "figs"))
    shutil.copy2(os.path.join(src, "refs.bib"), os.path.join(dst, "refs.bib"))


def run(cmd, cwd):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="latin-1",
                       stdin=subprocess.DEVNULL)
    return r.returncode, r.stdout + r.stderr


def build(name):
    folder, main = DOCS[name]
    cwd = os.path.join(ROOT, folder)
    tex = [tool("pdflatex"), "-interaction=nonstopmode", "-halt-on-error", "-enable-installer", main]
    for step in (tex, [tool("bibtex"), main], tex, tex):
        code, out = run(step, cwd)
        if code != 0 and "bibtex" not in step[0]:
            print(out[-3000:])
            raise SystemExit(f"{name}: {os.path.basename(step[0])} failed")
    log = open(os.path.join(cwd, main + ".log"), encoding="latin-1").read()
    pages = re.search(r"Output written on .*?\((\d+) pages", log)
    warn = [l for l in log.splitlines() if re.search(r"Overfull \\hbox \((\d+\.?\d*)pt", l)
            and float(re.search(r"\((\d+\.?\d*)pt", l).group(1)) > 1.0]
    undef = sorted(set(re.findall(r"(?:Citation|Reference) `([^']+)' .*undefined", log)))
    blg = os.path.join(cwd, main + ".blg")
    bib_warn = [l for l in open(blg, encoding="latin-1")] if os.path.exists(blg) else []
    bib_warn = [l.strip() for l in bib_warn if l.startswith("Warning")]
    print(f"{name}: {pages.group(1) if pages else '?'} pages; overfull boxes > 1pt: {len(warn)}; "
          f"undefined refs/cites: {undef or 'none'}; bibtex warnings: {len(bib_warn)}")
    for l in warn[:15]:
        print("   ", l.strip())
    for l in bib_warn[:10]:
        print("   ", l)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(DOCS))
    a = ap.parse_args()
    sync()
    for name in ([a.only] if a.only else list(DOCS)):
        build(name)


if __name__ == "__main__":
    main()
