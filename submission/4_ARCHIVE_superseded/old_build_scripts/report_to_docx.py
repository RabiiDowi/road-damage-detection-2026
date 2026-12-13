"""Final report: docs/FINAL_REPORT_DRAFT.md -> _build/FINAL_REPORT.docx (then Word exports the PDF).
Pandoc needs a blank line before a list that follows a paragraph; the source relies on GitHub-style lists."""
import re, subprocess, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]
lines = (R / "docs/FINAL_REPORT_DRAFT.md").read_text().splitlines()
out, item = [], re.compile(r"^\s*(?:[-*]|\d+\.)\s")
for ln in lines:
    if item.match(ln) and out and out[-1].strip() and not item.match(out[-1]) and not out[-1].startswith(("|", "#", " ")):
        out.append("")
    out.append(ln)
tmp = Path(__file__).parent / "_report_tmp.md"
tmp.write_text("\n".join(out) + "\n")
subprocess.run(["pandoc", str(tmp), "-o", str(Path(__file__).parent / "FINAL_REPORT.docx")], check=True)
tmp.unlink()
print("ok")
