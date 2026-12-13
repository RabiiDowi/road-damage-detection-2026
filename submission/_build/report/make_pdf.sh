#!/bin/zsh
# Rebuild the report DOCX, let Word update the table of contents, save, and export the PDF.
set -e
cd "$(dirname "$0")"
PY=${PY:-python3}
$PY build_report.py "$PWD/FINAL_REPORT.docx"
osascript -e "with timeout of 240 seconds" -e "tell application \"Microsoft Word\"" -e "open (POSIX file \"$PWD/FINAL_REPORT.docx\")" -e "delay 5" -e "set d to active document" -e "update table of contents 1 of d" -e "delay 2" -e "save d" -e "save as d file name (POSIX path of \"$PWD/FINAL_REPORT.pdf\") file format format PDF" -e "close d saving no" -e "end tell" -e "end timeout"
