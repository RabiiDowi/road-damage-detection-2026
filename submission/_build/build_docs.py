"""Presentation script and Q&A documents (DOCX) from content.json, the same source as the slide notes.
Run with a Python that has python-docx:  python build_docs.py <out_dir>"""
import json
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

B = Path(__file__).parent
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else B)
D = json.loads((B / "content.json").read_text())
INK, MUTED, ORANGE, TEAL = RGBColor(0x1F, 0x23, 0x28), RGBColor(0x4B, 0x55, 0x63), RGBColor(0xB4, 0x54, 0x0A), RGBColor(0x0F, 0x76, 0x6E)
mmss = lambda s: f"{s // 60}:{s % 60:02d}"  # noqa: E731


def base(title, subtitle):
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    for side in ("left_margin", "right_margin"):
        setattr(sec, side, Cm(2.3))
    sec.top_margin, sec.bottom_margin = Cm(2.0), Cm(2.0)
    st = doc.styles
    st["Normal"].font.name, st["Normal"].font.size = "Calibri", Pt(11)
    st["Normal"].font.color.rgb = INK
    st["Normal"].paragraph_format.space_after = Pt(6)
    st["Normal"].paragraph_format.line_spacing = 1.15
    for name, size, color in (("Title", 26, INK), ("Heading 1", 18, INK), ("Heading 2", 14, ORANGE), ("Heading 3", 12, TEAL)):
        s = st[name]
        s.font.name, s.font.size, s.font.color.rgb, s.font.bold = "Cambria", Pt(size), color, True
        rpr = s.element.get_or_add_rPr()
        fonts = rpr.find(qn("w:rFonts"))
        fonts = fonts if fonts is not None else OxmlElement("w:rFonts")
        for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            fonts.set(qn(a), "Cambria")
        rpr.append(fonts)
        s.paragraph_format.space_before = Pt(14 if name != "Title" else 0)
        s.paragraph_format.space_after = Pt(6)
        s.paragraph_format.keep_with_next = True
    # footer with page number
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r = fp.add_run(f"{title}  ·  page ")
    r.font.size, r.font.color.rgb = Pt(9), MUTED
    for tag, text in (("begin", None), (None, "PAGE"), ("end", None)):
        run = fp.add_run()
        run.font.size, run.font.color.rgb = Pt(9), MUTED
        if tag:
            el = OxmlElement("w:fldChar"); el.set(qn("w:fldCharType"), tag)
        else:
            el = OxmlElement("w:instrText"); el.set(qn("xml:space"), "preserve"); el.text = text
        run._r.append(el)
    doc.add_paragraph(title, style="Title")
    p = doc.add_paragraph(subtitle)
    p.runs[0].font.color.rgb, p.runs[0].font.size = MUTED, Pt(12)
    doc.core_properties.title = title
    return doc


def shade(cell, hex_):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), hex_)
    tcPr.append(sh)


def table(doc, header, rows, widths):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]; c.text = ""; r = c.paragraphs[0].add_run(h); r.bold = True; r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF); shade(c, "1F2328")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = str(v)
    for row in t.rows:
        for i, w in enumerate(widths):
            row.cells[i].width = Cm(w)
            for p in row.cells[i].paragraphs:
                p.paragraph_format.space_after = Pt(2)
                for r in p.runs:
                    r.font.size = Pt(10)
    return t


def labelled(doc, label, text, color=ORANGE):
    p = doc.add_paragraph()
    r = p.add_run(label + "  "); r.bold = True; r.font.color.rgb = color
    p.add_run(text)
    return p


# ---------------- presentation script ----------------
talk, demo = D["talk_seconds"], D["demo_seconds"]
doc = base("Presentation script", f"Explainable road damage detection: calibrated YOLO11s with HiResCAM. "
           f"Target length: 10 minutes ({mmss(talk)} talk + {mmss(demo)} live demo). Slides: 1_SUBMIT/FINAL_PRESENTATION.pptx.")
doc.add_heading("How to use this script", level=1)
for t in ["Each slide has the words to say, the figure or number to point at, the expected duration and a transition into the next slide. The same text is stored in the speaker notes of the PowerPoint file.",
          "The words are a guide, not something to read out. Practise until you can say the main point of each slide in your own words; the numbers are the part to keep exact.",
          "Slides 15 to 17 (references and two backup slides) are not presented. Use them only for questions or if the demo fails.",
          "Before the talk: start the application with ./start.sh, open http://localhost:8000 and keep submission/2_PRESENTATION_DAY/demo_images open."]:
    doc.add_paragraph(t, style="List Bullet")
doc.add_heading("Timing plan", level=1)
rows, cum = [], 0
for s in D["slides"]:
    cum += s["dur"]
    rows.append([s["n"], s["title"], mmss(s["dur"]), mmss(cum)])
table(doc, ["Slide", "Title", "Duration", "Ends at"], rows, [1.4, 10.0, 2.0, 2.0])
doc.add_paragraph()
doc.add_heading("Slide by slide", level=1)
for s in D["slides"]:
    doc.add_heading(f"Slide {s['n']}: {s['title']}", level=2)
    p = doc.add_paragraph(); r = p.add_run(f"About {s['dur']} seconds"); r.italic = True; r.font.color.rgb = MUTED
    if s["n"] == 12:
        labelled(doc, "What to say", "Follow the live demonstration script in the next section. Keep talking while the page loads; describe what the audience should look at.")
    else:
        labelled(doc, "What to say", s["say"])
    labelled(doc, "Point to", s["point"], TEAL)
    labelled(doc, "Transition", s["transition"], MUTED)
doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
doc.add_heading("Live demonstration script (2 minutes)", level=1)
doc.add_paragraph("All images in submission/2_PRESENTATION_DAY/demo_images are held-out test images that the model never trained on. Every number the application shows comes from the deployed model at that moment; nothing is prepared in advance.")
for step, text in D["demo"]:
    doc.add_heading(step, level=3)
    doc.add_paragraph(text)
doc.add_heading("Questions", level=1)
doc.add_paragraph(f"A separate document, PROFESSOR_QA_PREPARATION, contains {len(D['qa'])} likely questions with answers that match the report and the slides.")
doc.save(OUT / "PRESENTATION_SCRIPT.docx")

# ---------------- Q&A preparation ----------------
doc = base("Professor Q&A preparation", f"{len(D['qa'])} likely questions with answers, consistent with the final report, the slides and the evaluation files.")
doc.add_heading("How to answer", level=1)
for t in ["Answer the question in the first sentence, then give one number or reason. Stop there unless asked for more.",
          "When a question touches a limitation, agree first and then say what you did about it. Every limitation below is already disclosed in the report.",
          "If you do not know, say so and say how you would find out. Do not guess numbers."]:
    doc.add_paragraph(t, style="List Bullet")
groups = [("A. Detection and YOLO", 0, 5), ("B. Confidence and calibration", 5, 9), ("C. Explainability (HiResCAM)", 9, 13),
          ("D. Statistics and training", 13, 16), ("E. Data, leakage and test-set use", 16, 20), ("F. Model selection and thresholds", 20, 23),
          ("G. Results, generalisation and limitations", 23, 26), ("H. Severity, application and contribution", 26, len(D["qa"]))]
k = 0
for name, a, b in groups:
    doc.add_heading(name, level=1)
    for q, ans in D["qa"][a:b]:
        k += 1
        doc.add_heading(f"Q{k}. {q}", level=3)
        doc.add_paragraph(ans)
doc.save(OUT / "PROFESSOR_QA_PREPARATION.docx")
print("wrote script + Q&A to", OUT)
