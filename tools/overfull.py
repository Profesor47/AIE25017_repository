"""List overfull boxes with the source file and the offending text:  python tools/overfull.py thesis/MTech_thesis.log"""
import re
import sys

log = open(sys.argv[1], encoding="latin-1").read().splitlines()
stack, out = [], []
for i, line in enumerate(log):
    for m in re.finditer(r"\(([^()\s]+\.tex)|\)", line):
        if m.group(1):
            stack.append(m.group(1))
        elif stack:
            stack.pop()
    m = re.search(r"Overfull \\hbox \((\d+\.?\d*)pt too wide\) (.*)", line)
    if m and float(m.group(1)) > 1.0:
        ctx = " ".join(log[i + 1:i + 3])[:150]
        out.append(f"{float(m.group(1)):6.1f}pt  {stack[-1] if stack else '?'}  {m.group(2)}\n         {ctx}")
print("\n".join(out))
