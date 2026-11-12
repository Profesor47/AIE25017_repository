"""Render PDF pages to PNG for proofreading:  python tools/pdf_pages.py doc.pdf out_dir [first last] [zoom]"""
import os
import sys

import fitz

pdf, out = sys.argv[1], sys.argv[2]
doc = fitz.open(pdf)
first = int(sys.argv[3]) if len(sys.argv) > 3 else 1
last = int(sys.argv[4]) if len(sys.argv) > 4 else len(doc)
zoom = float(sys.argv[5]) if len(sys.argv) > 5 else 1.6
os.makedirs(out, exist_ok=True)
for i in range(first - 1, min(last, len(doc))):
    doc[i].get_pixmap(matrix=fitz.Matrix(zoom, zoom)).save(os.path.join(out, f"p{i + 1:02d}.png"))
print(len(doc), "pages")
