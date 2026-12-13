#!/bin/zsh
# Rebuild every deliverable from the evaluation files. Needs: node + pptxgenjs (NODE_PATH), a Python with
# python-docx/pymupdf (PY), pandoc, Microsoft PowerPoint and Word (for the PDF exports).
set -e
cd "$(dirname "$0")"; S="$(cd .. && pwd)"
PY=${PY:-python3}
python3 content.py                                     # slide notes + script + Q&A text (single source)
node build_deck.js "$S/1_SUBMIT/FINAL_PRESENTATION.pptx"
osascript -e "with timeout of 180 seconds" -e "tell application \"Microsoft PowerPoint\"" -e "open (POSIX file \"$S/1_SUBMIT/FINAL_PRESENTATION.pptx\")" -e "delay 3" -e "set p to active presentation" -e "save p in (POSIX file \"$S/1_SUBMIT/FINAL_PRESENTATION_backup.pdf\") as save as PDF" -e "delay 2" -e "close p saving no" -e "end tell" -e "end timeout"
$PY build_docs.py "$S/3_PERSONAL_PREPARATION"
osascript -e "tell application \"Microsoft Word\" to activate" -e "delay 10"   # first open after launch times out otherwise
for f in PRESENTATION_SCRIPT PROFESSOR_QA_PREPARATION; do
  osascript -e "with timeout of 180 seconds" -e "tell application \"Microsoft Word\"" -e "open (POSIX file \"$S/3_PERSONAL_PREPARATION/$f.docx\")" -e "delay 3" -e "set d to active document" -e "save as d file name (POSIX path of \"$S/3_PERSONAL_PREPARATION/$f.pdf\") file format format PDF" -e "close d saving no" -e "end tell" -e "end timeout"
done
PY=$PY report/make_pdf.sh
cp report/FINAL_REPORT.docx report/FINAL_REPORT.pdf "$S/1_SUBMIT/"
echo "rebuilt all deliverables"
