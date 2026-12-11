"""Build the paper (paper_v2.md + references_v2.txt) into a two-column PDF and a Word file.

Needs reportlab and python-docx (not in requirements.txt; install them separately).
Usage:  python docs/paper/build_paper_v2.py <out.pdf> <out.docx>
"""

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


# region Parsing
def read_source():
    text = (HERE / "paper_v2.md").read_text(encoding="utf-8")
    _, head, body = text.split("---", 2)
    meta = dict(line.split(": ", 1) for line in head.strip().splitlines())
    refs = {}
    for line in (HERE / "references_v2.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            key, ref = line.split("|", 1)
            refs[key] = ref
    return meta, body, refs


def number_citations(body: str, refs: dict):
    """[@a; @b] -> [1], [2] in order of first appearance."""
    order = []

    def repl(match):
        keys = [k.strip().lstrip("@") for k in match.group(1).split(";")]
        nums = []
        for k in keys:
            if k not in refs:
                raise KeyError(f"unknown reference {k}")
            if k not in order:
                order.append(k)
            nums.append(order.index(k) + 1)
        nums.sort()
        return "[" + "], [".join(str(n) for n in nums) + "]" if len(nums) <= 2 else \
            "[" + "], [".join(str(n) for n in nums) + "]"

    body = re.sub(r"\[(@[^\]]+)\]", repl, body)
    return body, [refs[k] for k in order]


def blocks(body: str):
    """Yield (kind, data): h1, h2, para, bullet, table(caption, rows), figure(caption, file)."""
    lines = body.splitlines()
    i = 0
    para = []
    caption = None

    def flush():
        nonlocal para
        if para:
            out = ("para", " ".join(para))
            para = []
            return out
        return None

    while i < len(lines):
        s = lines[i].strip()
        if s.startswith("TABLE: "):
            f = flush()
            if f:
                yield f
            caption = s[7:]
        elif s.startswith("|"):
            f = flush()
            if f:
                yield f
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            yield ("table", (caption, rows))
            caption = None
            continue
        elif s.startswith("!["):
            f = flush()
            if f:
                yield f
            m = re.match(r"!\[(.*)\]\((.*)\)", s)
            yield ("figure", (m.group(1), m.group(2)))
        elif s.startswith("# "):
            f = flush()
            if f:
                yield f
            yield ("h1", s[2:])
        elif s.startswith("## "):
            f = flush()
            if f:
                yield f
            yield ("h2", s[3:])
        elif s.startswith("- "):
            f = flush()
            if f:
                yield f
            yield ("bullet", s[2:])
        elif not s:
            f = flush()
            if f:
                yield f
        else:
            para.append(s)
        i += 1
    f = flush()
    if f:
        yield f


ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]
# endregion


# region PDF
def column_widths(rows, total, string_width, size=7, pad=5):
    """Each column is at least as wide as its longest word (so no word is broken); the space
    left is shared in proportion to how much text the column holds."""
    n = len(rows[0])

    def w(text, bold):
        return string_width(text, "Serif-B" if bold else "Serif", size)

    least = [max(w(word, i == 0) for i, r in enumerate(rows) for word in (r[j].split() or [""])) + pad
             for j in range(n)]
    full = [max(w(r[j], i == 0) for i, r in enumerate(rows)) + pad for j in range(n)]
    if sum(least) >= total:
        return [total * x / sum(least) for x in least]
    if sum(full) <= total:
        extra = (total - sum(full)) / n
        return [x + extra for x in full]
    room = [f - m for f, m in zip(full, least)]
    share = (total - sum(least)) / sum(room)
    return [m + r * share for m, r in zip(least, room)]


def build_pdf(meta, body, refs, out):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.pdfmetrics import registerFontFamily
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import (BaseDocTemplate, Frame, FrameBreak, Image, KeepTogether, NextPageTemplate,
                                    PageTemplate, Paragraph, Spacer, Table, TableStyle)

    fonts = "C:/Windows/Fonts/"
    for name, file in (("Serif", "times.ttf"), ("Serif-B", "timesbd.ttf"), ("Serif-I", "timesi.ttf"),
                       ("Serif-BI", "timesbi.ttf")):
        pdfmetrics.registerFont(TTFont(name, fonts + file))
    registerFontFamily("Serif", normal="Serif", bold="Serif-B", italic="Serif-I", boldItalic="Serif-BI")

    base = ParagraphStyle("b", fontName="Serif", fontSize=9.5, leading=11.4, alignment=TA_JUSTIFY,
                          firstLineIndent=9, spaceAfter=2)
    first = ParagraphStyle("f", parent=base, firstLineIndent=0)
    title = ParagraphStyle("t", fontName="Serif", fontSize=21, leading=25, alignment=TA_CENTER, spaceAfter=8)
    auth = ParagraphStyle("a", fontName="Serif", fontSize=10.5, leading=13, alignment=TA_CENTER)
    affil = ParagraphStyle("af", parent=auth, fontName="Serif-I", fontSize=9, leading=11, spaceBefore=3)
    h1 = ParagraphStyle("h1", fontName="Serif", fontSize=9.5, leading=12, alignment=TA_CENTER,
                        spaceBefore=7, spaceAfter=3)
    h2 = ParagraphStyle("h2", fontName="Serif-I", fontSize=9.5, leading=12, spaceBefore=5, spaceAfter=2)
    abstract = ParagraphStyle("ab", parent=first, fontName="Serif-B", fontSize=8.7, leading=10.4)
    bullet = ParagraphStyle("bu", parent=first, leftIndent=10, bulletIndent=2)
    cap = ParagraphStyle("c", fontName="Serif", fontSize=7.8, leading=9.2, alignment=TA_CENTER,
                         spaceBefore=4, spaceAfter=3)
    fcap = ParagraphStyle("fc", parent=cap, alignment=TA_JUSTIFY, spaceAfter=6)
    cell = ParagraphStyle("ce", fontName="Serif", fontSize=7, leading=8.2)
    cellh = ParagraphStyle("ch", parent=cell, fontName="Serif-B")
    ref = ParagraphStyle("r", fontName="Serif", fontSize=7.6, leading=9, leftIndent=14, firstLineIndent=-14,
                         spaceAfter=1.5)

    def inline(t):
        t = t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        t = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)
        t = re.sub(r"(?<![\w*])\*([^*]+)\*(?![\w*])", r"<i>\1</i>", t)
        return t

    W, H = A4
    margin, gap = 16 * mm, 6 * mm
    colw = (W - 2 * margin - gap) / 2
    head_h = 52 * mm

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Serif", 8)
        canvas.drawCentredString(W / 2, 9 * mm, str(doc.page))
        canvas.restoreState()

    first_frames = [Frame(margin, H - margin - head_h, W - 2 * margin, head_h, id="head"),
                    Frame(margin, 15 * mm, colw, H - margin - head_h - 15 * mm, id="c1"),
                    Frame(margin + colw + gap, 15 * mm, colw, H - margin - head_h - 15 * mm, id="c2")]
    later = [Frame(margin, 15 * mm, colw, H - margin - 15 * mm, id="l1"),
             Frame(margin + colw + gap, 15 * mm, colw, H - margin - 15 * mm, id="l2")]
    doc = BaseDocTemplate(out, pagesize=A4, title=meta["title"], author="Humayoon, Faiq, Dahani, Shah")
    doc.addPageTemplates([PageTemplate("first", first_frames, onPage=footer),
                          PageTemplate("later", later, onPage=footer)])

    story = [Paragraph(inline(meta["title"]), title)]
    names = meta["authors"].split(", ")
    story.append(Paragraph(", ".join(names[:2]) + "<br/>" + ", ".join(names[2:]), auth))
    story.append(Paragraph(inline(meta["affiliation"]), affil))
    story += [NextPageTemplate("later"), FrameBreak()]

    section = None
    tables = figures = 0
    after_heading = True
    for kind, data in blocks(body):
        if kind == "h1":
            section = data
            if data == "Abstract":
                continue
            story.append(Paragraph(inline(data.upper() if not data[0].isdigit() else data), h1)
                         if not data.startswith(("I", "V", "X")) or " " not in data else
                         Paragraph(inline(data.split(" ", 1)[0] + " " + data.split(" ", 1)[1].upper()), h1))
            after_heading = True
        elif kind == "h2":
            story.append(Paragraph(inline(data), h2))
            after_heading = True
        elif kind == "para":
            if section == "Abstract":
                story.append(Paragraph("<i>Abstract</i>\u2014" + inline(data), abstract))
                story.append(Paragraph("<b><i>Index Terms</i>\u2014" + inline(meta["keywords"]) + "</b>",
                                       ParagraphStyle("k", parent=abstract, spaceBefore=4)))
                continue
            story.append(Paragraph(inline(data), first if after_heading else base))
            after_heading = False
        elif kind == "bullet":
            story.append(Paragraph(inline(data), bullet, bulletText="\u2022"))
        elif kind == "table":
            caption, rows = data
            tables += 1
            widths = column_widths(rows, colw, pdfmetrics.stringWidth)
            cells = [[Paragraph(inline(c), cellh if r == 0 else cell) for c in row] for r, row in enumerate(rows)]
            t = Table(cells, colWidths=widths, repeatRows=1)
            t.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
                                   ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
                                   ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
                                   ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                   ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
                                   ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 2)]))
            label = f"TABLE {ROMAN[tables - 1]}<br/>" + inline(caption or "").upper()
            story.append(KeepTogether([Paragraph(label, cap), t, Spacer(1, 5)]))
        elif kind == "figure":
            caption, file = data
            figures += 1
            from reportlab.lib.utils import ImageReader

            path = HERE / file
            if not path.exists():
                story.append(Paragraph(f"[Figure missing: {file}]", cap))
                continue
            iw, ih = ImageReader(str(path)).getSize()
            img = Image(str(path), width=colw, height=colw * ih / iw)
            story.append(KeepTogether([img, Paragraph(f"Fig. {figures}. " + inline(caption), fcap)]))

    story.append(Paragraph("REFERENCES", h1))
    for n, r in enumerate(refs, start=1):
        story.append(Paragraph(f"[{n}]&nbsp;&nbsp;" + inline(r), ref))
    doc.build(story)
# endregion


# region Word
def build_docx(meta, body, refs, out):
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Cm, Pt

    d = Document()
    style = d.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(10)
    for section in d.sections:
        section.left_margin = section.right_margin = Cm(2)

    def add_runs(p, text):
        for part in re.split(r"(\*\*[^*]+\*\*|(?<![\w*])\*[^*]+\*(?![\w*]))", text):
            if part.startswith("**"):
                p.add_run(part[2:-2]).bold = True
            elif part.startswith("*") and part.endswith("*") and len(part) > 2:
                p.add_run(part[1:-1]).italic = True
            else:
                p.add_run(part)

    p = d.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(meta["title"])
    r.font.size = Pt(18)
    for line in (meta["authors"], meta["affiliation"]):
        p = d.add_paragraph(line)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    section = None
    tables = figures = 0
    for kind, data in blocks(body):
        if kind == "h1":
            section = data
            d.add_heading(data, level=1)
        elif kind == "h2":
            d.add_heading(data, level=2)
        elif kind == "para":
            p = d.add_paragraph()
            add_runs(p, data)
            if section == "Abstract":
                p = d.add_paragraph()
                p.add_run("Index Terms\u2014" + meta["keywords"]).italic = True
        elif kind == "bullet":
            add_runs(d.add_paragraph(style="List Bullet"), data)
        elif kind == "table":
            caption, rows = data
            tables += 1
            p = d.add_paragraph(f"TABLE {ROMAN[tables - 1]}. {caption}")
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            t = d.add_table(rows=len(rows), cols=len(rows[0]))
            t.style = "Table Grid"
            for i, row in enumerate(rows):
                for j, c in enumerate(row):
                    cell = t.cell(i, j)
                    cell.text = c.replace("**", "")
                    for para in cell.paragraphs:
                        for run in para.runs:
                            run.font.size = Pt(8)
                            run.bold = i == 0
        elif kind == "figure":
            caption, file = data
            figures += 1
            if (HERE / file).exists():
                d.add_picture(str(HERE / file), width=Cm(9))
                d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            p = d.add_paragraph(f"Fig. {figures}. {caption}")
    d.add_heading("References", level=1)
    for n, r in enumerate(refs, start=1):
        p = d.add_paragraph(f"[{n}] {r}")
        p.paragraph_format.left_indent = Cm(0.8)
        p.paragraph_format.first_line_indent = Cm(-0.8)
        for run in p.runs:
            run.font.size = Pt(8.5)
    d.save(out)
# endregion


def main():
    meta, body, refs = read_source()
    body, ordered = number_citations(body, refs)
    leftover = re.findall(r"\{\{[A-Z0-9_]+\}\}", body)
    if leftover:
        print("placeholders still open:", sorted(set(leftover)))
    build_pdf(meta, body, ordered, sys.argv[1])
    build_docx(meta, body, ordered, sys.argv[2])
    print(f"built {sys.argv[1]} and {sys.argv[2]} with {len(ordered)} references")


if __name__ == "__main__":
    main()
