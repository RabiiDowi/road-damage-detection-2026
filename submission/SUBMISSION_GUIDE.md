# Submission guide

**Project:** Explainable Road Damage Detection
**Student:** Rabih El Dawi
**Course:** CSC 660 – Artificial Intelligence: Principles and Techniques, Lebanese American University
**Instructor:** Dr. Faisal Abu-Khzam

## 1. What to submit to the professor → `1_SUBMIT/`

| File | What it is |
|---|---|
| `FINAL_REPORT.pdf` | **The report to submit.** 27 pages: cover, abstract and keywords, contents, 9 numbered sections, 11 figures, 14 tables, APA 7 references, appendix. |
| `FINAL_REPORT.docx` | Editable Word version of the same report. Submit it too if an editable copy is requested. |
| `FINAL_PRESENTATION.pptx` | **The presentation to submit and to present from.** Editable, 17 slides, with speaker notes. |
| `FINAL_PRESENTATION_backup.pdf` | PDF copy of the same 17 slides, without notes. Submit it if a PDF is requested, and use it if PowerPoint fails on the day. |

These are the only final versions. Older versions are in `4_ARCHIVE_superseded/` and must not be submitted.

## 2. What to present → `1_SUBMIT/FINAL_PRESENTATION.pptx`

- Present from **`1_SUBMIT/FINAL_PRESENTATION.pptx`** in PowerPoint's Presenter View, so you can see the speaker notes.
- **Timing (10 minutes):**
  - Slides 1–11: about 7 min 20 s of talk.
  - Slide 12: the 2-minute live demo.
  - Slides 13–14: about 50 seconds.
  - Total speaking time is 8 min 10 s, plus 2 min 00 s of demo.
- Slides 15–17 are not presented: slide 15 is the references, and slides 16–17 are backups for questions or a failed demo.
- If PowerPoint fails, open `FINAL_PRESENTATION_backup.pdf`. It has the same slides, but no notes.

## 3. Presentation day → `2_PRESENTATION_DAY/`

- `demo_images/` holds held-out test images for the live demo, plus a non-image file to show the error handling.
- Before the talk, run `./start.sh` in the project folder and open http://localhost:8000.

## 4. Personal preparation (do not submit) → `3_PERSONAL_PREPARATION/`

| File | Use |
|---|---|
| `PRESENTATION_SCRIPT.pdf` / `.docx` | For each slide: what to say, duration, what to point at, transition. Also a timing plan and the step-by-step live demo script. Matches the speaker notes word for word. |
| `PROFESSOR_QA_PREPARATION.pdf` / `.docx` | 33 likely questions with answers, including the hard ones. |
| `AUDIT_SUMMARY.md` | What the final audit found and fixed, and the checks that passed. |

## 5. Archive and build files (do not submit)

- **`4_ARCHIVE_superseded/`:** earlier versions, kept as a record and not deleted.
  - The first report layout.
  - The deck before your name was added to the title slide; the slides are otherwise identical.
  - An old build script.
- **`_build/`:** scripts that regenerate every file above from the evaluation results.
  - `rebuild_all.sh` rebuilds everything.
  - `verify_numbers.py` checks every number in the slides, script, Q&A and report against the evaluation files; it should print "ALL CLAIMS VERIFIED".
  - The report's source text is `_build/report/FINAL_REPORT.md`.
