"""Academic report: FINAL_REPORT.md -> FINAL_REPORT.docx (pandoc + python-docx post-processing).
Word then updates the table of contents and exports the PDF (see make_pdf.applescript call in the README).
Run:  <python with python-docx> build_report.py <out.docx>"""
import copy
import re
import subprocess
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).parent
FIG = HERE.parent / "report_figures"
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else HERE / "FINAL_REPORT.docx")
COVER = dict(title="Explainable Road Damage Detection",
             subtitle="A calibrated YOLO11 detector with per-detection HiResCAM explanations, apparent-severity estimation and a web application",
             student="Rabih El Dawi", university="Lebanese American University",
             course="CSC 660 – Artificial Intelligence: Principles and Techniques", professor="Dr. Faisal Abu-Khzam")
INK = ACCENT = MUTED = RGBColor(0, 0, 0)   # black only
BODY_FONT, HEAD_FONT = "Cambria", "Calibri"

# ---------------------------------------------------------------- 1. number figures, tables, sections
md = (HERE / "FINAL_REPORT.md").read_text()
nums = {}
for kind, label in (("fig", "Figure"), ("tbl", "Table")):
    for i, key in enumerate(re.findall(r"\{\{" + kind + r"def:(\w+)\}\}", md), 1):
        nums[f"{kind}:{key}"] = (label, i)
# section numbers: count numbered headings
h = [0, 0, 0]
secnum = {}
for line in md.splitlines():
    m = re.match(r"^(#{1,3}) (.+?)(\s*\{([^}]*)\})?\s*$", line)
    if not m:
        continue
    attrs = m.group(4) or ""
    if "-" in attrs.split() or ".unnumbered" in attrs:
        continue
    lvl = len(m.group(1))
    h[lvl - 1] += 1
    for j in range(lvl, 3):
        h[j] = 0
    ident = re.search(r"#([\w:-]+)", attrs)
    if ident:
        secnum[ident.group(1)] = ".".join(str(x) for x in h[:lvl])
md = re.sub(r"\{\{(fig|tbl)def:(\w+)\}\}", lambda m: "%s %d." % nums[f"{m.group(1)}:{m.group(2)}"], md)
md = re.sub(r"\{\{(fig|tbl):(\w+)\}\}", lambda m: str(nums[f"{m.group(1)}:{m.group(2)}"][1]), md)
md = re.sub(r"\{\{sec:(\w+)\}\}", lambda m: secnum["sec:" + m.group(1)], md)
md = md.replace("{#sec:", "{#")
assert "{{" not in md, re.findall(r"\{\{[^}]+\}\}", md)[:3]
tmp = FIG / "_report_tmp.md"
tmp.write_text(md)

# ---------------------------------------------------------------- 2. reference document (styles)
ref = HERE / "_reference.docx"
subprocess.run(["pandoc", "-o", str(ref), "--print-default-data-file", "reference.docx"], check=True)
rd = Document(ref)


def style_font(st, name, size, bold=None, italic=None, color=INK):
    st.font.name, st.font.size = name, Pt(size)
    if bold is not None:
        st.font.bold = bold
    if italic is not None:
        st.font.italic = italic
    st.font.color.rgb = color
    rpr = st.element.get_or_add_rPr()
    f = rpr.find(qn("w:rFonts"))
    if f is None:
        f = OxmlElement("w:rFonts"); rpr.append(f)
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        f.set(qn(a), name)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if f.get(qn(a)) is not None:
            del f.attrib[qn(a)]


S = rd.styles
for name in ("Normal", "Body Text", "First Paragraph", "Compact"):
    st = S[name]
    style_font(st, BODY_FONT, 11)
    pf = st.paragraph_format
    pf.line_spacing, pf.space_before, pf.space_after = 1.2, Pt(0), Pt(7 if name != "Compact" else 3)
    if name != "Compact":
        pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
for name, size, before, after in (("Heading 1", 15, 20, 8), ("Heading 2", 12.5, 14, 5), ("Heading 3", 11.5, 10, 4)):
    st = S[name]
    style_font(st, HEAD_FONT, size, bold=True, italic=False, color=ACCENT)
    st.paragraph_format.space_before, st.paragraph_format.space_after = Pt(before), Pt(after)
    st.paragraph_format.keep_with_next = True
for name in ("Image Caption", "Table Caption"):
    st = S[name]
    style_font(st, HEAD_FONT, 9.5, italic=False, color=MUTED)
    st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    st.paragraph_format.space_before, st.paragraph_format.space_after = Pt(4 if name == "Image Caption" else 10), Pt(12 if name == "Image Caption" else 4)
    st.paragraph_format.line_spacing = 1.1
S["Table Caption"].paragraph_format.keep_with_next = True
for name in ("Captioned Figure", "Figure"):
    if name in [s.name for s in S]:
        S[name].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        S[name].paragraph_format.keep_with_next = True
        S[name].paragraph_format.space_before = Pt(8)
style_font(S["Verbatim Char"], "Menlo", 9, color=INK)
if "Hyperlink" in [x.name for x in S]:
    S["Hyperlink"].font.color.rgb = INK
    S["Hyperlink"].font.underline = False
sec = rd.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.5)
sec.top_margin, sec.bottom_margin = Cm(2.5), Cm(2.3)
rd.save(ref)

# ---------------------------------------------------------------- 3. pandoc
subprocess.run(["pandoc", str(tmp), "-N", "--reference-doc", str(ref), "--resource-path", str(FIG), "-o", str(OUT)], check=True, cwd=FIG)
tmp.unlink()
ref.unlink()

# ---------------------------------------------------------------- 4. post-processing
doc = Document(OUT)
body = doc.element.body


def para_after(p_el, text="", style=None):
    new = OxmlElement("w:p")
    p_el.addnext(new)
    from docx.text.paragraph import Paragraph
    p = Paragraph(new, doc._body)
    if style:
        p.style = doc.styles[style]
    if text:
        p.add_run(text)
    return p


def page_break_before(p):
    p.paragraph_format.page_break_before = True


def field(run, instr):
    for tag, text in (("begin", None), (None, instr), ("separate", None), (None, "​"), ("end", None)):
        if tag:
            el = OxmlElement("w:fldChar"); el.set(qn("w:fldCharType"), tag)
        elif text == "​":
            el = OxmlElement("w:t"); el.text = "Right-click and choose Update Field to build the table of contents."
        else:
            el = OxmlElement("w:instrText"); el.set(qn("xml:space"), "preserve"); el.text = instr
        run._r.append(el)


paras = doc.paragraphs
# -- cover page, inserted before the first paragraph
first = paras[0]
cover = []


def cover_par(text, size, bold=False, color=INK, before=0, after=0, font=HEAD_FONT, italic=False):
    p = first.insert_paragraph_before()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(before), Pt(after)
    p.paragraph_format.line_spacing = 1.1
    if text:
        r = p.add_run(text)
        r.font.size, r.font.bold, r.font.color.rgb, r.font.name, r.font.italic = Pt(size), bold, color, font, italic
    return p


cover_par(COVER["university"].upper(), 13, True, ACCENT, before=40, after=4)
cover_par("", 11, before=120)
cover_par(COVER["title"], 26, True, INK, after=10, font=BODY_FONT)
cover_par(COVER["subtitle"], 13, False, MUTED, after=0, font=BODY_FONT, italic=True)
cover_par("", 11, before=40)
cover_par("Final Project Report", 12, True, ACCENT, after=0)
cover_par("", 11, before=150)
for label, val in (("Student", COVER["student"]), ("Course", COVER["course"]), ("Instructor", COVER["professor"])):
    p = cover_par("", 11, after=6)
    r = p.add_run(label + ":  "); r.font.size, r.font.color.rgb, r.font.name = Pt(11), MUTED, HEAD_FONT
    r = p.add_run(val); r.font.size, r.font.bold, r.font.name = Pt(11.5), True, HEAD_FONT
# section break after the cover (cover = section 1, no header/footer)
last_cover = first._p.getprevious()
from docx.text.paragraph import Paragraph  # noqa: E402
lc = Paragraph(last_cover, doc._body)
sp = lc._p.get_or_add_pPr()
sect = copy.deepcopy(body.sectPr)
sp.append(sect)

# -- abstract heading style: centred, unnumbered
paras = doc.paragraphs
for p in paras:
    if p.text.strip() == "Abstract":
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    if p.text.startswith("Keywords:"):
        p.paragraph_format.space_before = Pt(8)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT

# -- table of contents replaces [[TOC]]; it is followed by a section break (front matter = section 2)
for p in doc.paragraphs:
    if p.text.strip() == "[[TOC]]":
        for r in p.runs:
            r.text = ""
        page_break_before(p)
        hd = p.insert_paragraph_before()
        hr = hd.add_run("Contents"); hr.font.name, hr.font.size, hr.font.bold, hr.font.color.rgb = HEAD_FONT, Pt(15), True, ACCENT
        hd.paragraph_format.space_after = Pt(10)
        hd.paragraph_format.page_break_before = True
        p.paragraph_format.page_break_before = False
        field(p.add_run(), 'TOC \\o "1-2" \\h \\z \\u')
        sp = p._p.get_or_add_pPr()
        sp.append(copy.deepcopy(body.sectPr))
        break

# -- page breaks before Introduction (main matter), References and Appendix
for p in doc.paragraphs:
    if p.style.name == "Heading 1" and (p.text.endswith("Introduction") or p.text in ("References",) or p.text.startswith("Appendix")):
        if not p.text.endswith("Introduction"):
            page_break_before(p)

# -- headers and footers per section
secs = doc.sections
for i, s in enumerate(secs):
    s.page_width, s.page_height = Cm(21.0), Cm(29.7)
    s.left_margin = s.right_margin = Cm(2.5)
    s.top_margin, s.bottom_margin = Cm(2.5), Cm(2.3)
    s.header_distance, s.footer_distance = Cm(1.2), Cm(1.1)
    s.header.is_linked_to_previous = False
    s.footer.is_linked_to_previous = False
    if i > 0:
        s.start_type = WD_SECTION.NEW_PAGE
    pg = s._sectPr.find(qn("w:pgNumType"))
    if pg is None:
        pg = OxmlElement("w:pgNumType"); s._sectPr.append(pg)
    if i == 1:
        pg.set(qn("w:fmt"), "lowerRoman"); pg.set(qn("w:start"), "1")
    elif i == 2:
        pg.set(qn("w:fmt"), "decimal"); pg.set(qn("w:start"), "1")
    hp, fp = s.header.paragraphs[0], s.footer.paragraphs[0]
    for p in (hp, fp):
        for r in list(p.runs):
            r._r.getparent().remove(r._r)
    if i == 0:
        continue
    hp.text = ""
    r = hp.add_run(f"{COVER['title']}  ·  {COVER['student']}")
    r.font.size, r.font.color.rgb, r.font.name = Pt(8.5), MUTED, HEAD_FONT
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    b = OxmlElement("w:pBdr"); bt = OxmlElement("w:bottom")
    for k, v in (("val", "single"), ("sz", "4"), ("space", "4"), ("color", "000000")):
        bt.set(qn(f"w:{k}"), v)
    b.append(bt); hp._p.get_or_add_pPr().append(b)
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = fp.add_run(); r.font.size, r.font.color.rgb, r.font.name = Pt(9), MUTED, HEAD_FONT
    for tag, text in (("begin", None), (None, "PAGE"), ("separate", None), (None, "1"), ("end", None)):
        if tag:
            el = OxmlElement("w:fldChar"); el.set(qn("w:fldCharType"), tag)
        elif text == "PAGE":
            el = OxmlElement("w:instrText"); el.set(qn("xml:space"), "preserve"); el.text = "PAGE"
        else:
            el = OxmlElement("w:t"); el.text = text
        r._r.append(el)

# -- captions: bold "Figure N." / "Table N." prefix
for p in doc.paragraphs:
    if p.style.name in ("Image Caption", "Table Caption") and p.runs:
        txt = "".join(r.text for r in p.runs)
        m = re.match(r"^((Figure|Table) \d+\.)", txt)
        if m:
            first_run = p.runs[0]
            if first_run.text.startswith(m.group(1)):
                rest = first_run.text[len(m.group(1)):]
                first_run.text = m.group(1)
                first_run.bold = True
                first_run.font.color.rgb = INK
                nr = copy.deepcopy(first_run._r)
                first_run._r.addnext(nr)
                from docx.text.run import Run
                rr = Run(nr, p)
                rr.text = rest
                rr.bold = False
                rr.font.color.rgb = MUTED

# -- tables: three-line academic style, compact font, header repeat
def set_cell_border(cell, **kw):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = tcPr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders"); tcPr.append(borders)
    for edge, (sz, color) in kw.items():
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single" if sz else "nil"); el.set(qn("w:sz"), str(sz or 0)); el.set(qn("w:color"), color or "auto")
        borders.append(el)


for t in doc.tables:
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    tblPr = t._tbl.tblPr
    for tag in ("w:tblBorders", "w:tblStyle"):
        e = tblPr.find(qn(tag))
        if e is not None:
            tblPr.remove(e)
    w = OxmlElement("w:tblW"); w.set(qn("w:w"), "5000"); w.set(qn("w:type"), "pct")
    old = tblPr.find(qn("w:tblW"))
    if old is not None:
        tblPr.remove(old)
    tblPr.append(w)
    cm = OxmlElement("w:tblCellMar")
    for side, v in (("left", 70), ("right", 70), ("top", 25), ("bottom", 25)):
        e = OxmlElement(f"w:{side}"); e.set(qn("w:w"), str(v)); e.set(qn("w:type"), "dxa"); cm.append(e)
    tblPr.append(cm)
    nrows = len(t.rows)
    # column widths from content: the longest unbreakable token sets a floor, total text length the share
    TEXT_W = 16.0  # cm
    ncols = len(t.columns)
    longest = [0] * ncols; total = [0] * ncols
    for row in t.rows:
        for ci, cell in enumerate(row.cells[:ncols]):
            txt = cell.text.strip()
            toks = txt.split()
            longest[ci] = max(longest[ci], max((len(x) for x in toks), default=1))
            total[ci] = max(total[ci], len(txt))
    weights = [max(lo * 1.15, min(tot, 34) * 0.75, 4) for lo, tot in zip(longest, total)]
    scale = TEXT_W / sum(weights)
    widths = [Cm(w_ * scale) for w_ in weights]
    grid = t._tbl.tblGrid
    for gc, wd in zip(grid.findall(qn("w:gridCol")), widths):
        gc.set(qn("w:w"), str(int(wd.twips)))
    lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); tblPr.append(lay)
    for row in t.rows:
        for ci, cell in enumerate(row.cells[:ncols]):
            cell.width = widths[ci]
    for ri, row in enumerate(t.rows):
        if ri == 0:
            trPr = row._tr.get_or_add_trPr()
            hdr = OxmlElement("w:tblHeader"); trPr.append(hdr)
        cant = OxmlElement("w:cantSplit"); row._tr.get_or_add_trPr().append(cant)
        for cell in row.cells:
            kw = {}
            if ri == 0:
                kw["top"] = (12, "000000"); kw["bottom"] = (6, "000000")
                tcPr = cell._tc.get_or_add_tcPr()
                sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), "FFFFFF"); tcPr.append(sh)
            if ri == nrows - 1:
                kw["bottom"] = (12, "000000")
            elif ri > 0:
                kw["bottom"] = (0, None)
            set_cell_border(cell, **kw)
            for p in cell.paragraphs:
                p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(1), Pt(1)
                p.paragraph_format.line_spacing = 1.0
                p.paragraph_format.keep_with_next = ri < nrows - 1
                if p.alignment == WD_ALIGN_PARAGRAPH.JUSTIFY or p.alignment is None:
                    pass
                for r in p.runs:
                    r.font.size = Pt(8.5)
                    r.font.name = HEAD_FONT
                    if ri == 0:
                        r.font.bold = True

# -- breathing space after every table
for t in doc.tables:
    nxt = t._tbl.getnext()
    if nxt is not None and nxt.tag == qn("w:p"):
        Paragraph(nxt, doc._body).paragraph_format.space_before = Pt(10)

# -- references: hanging indent, left aligned
in_refs = False
for p in doc.paragraphs:
    if p.style.name == "Heading 1":
        in_refs = p.text.strip() == "References"
        continue
    if in_refs and p.text.strip():
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.left_indent = Cm(1.27)
        p.paragraph_format.first_line_indent = Cm(-1.27)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.line_spacing = 1.1
        from docx.text.run import Run
        for r_el in p._p.iter(qn("w:r")):          # includes runs inside hyperlinks
            Run(r_el, p).font.size = Pt(10)

# -- equations: centre the display-math paragraphs
for p in doc.paragraphs:
    if p._p.find(qn("m:oMathPara")) is not None:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER

doc.core_properties.title = COVER["title"]
doc.core_properties.author = COVER["student"]
doc.core_properties.subject = COVER["course"]
doc.save(OUT)
print("wrote", OUT, "| figures", sum(1 for k in nums if k.startswith("fig")), "| tables", sum(1 for k in nums if k.startswith("tbl")), "| sections", secnum)
