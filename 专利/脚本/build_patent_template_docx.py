#!/usr/bin/env python3
"""Build the teacher-template (瑞途) patent disclosure DOCX from a Markdown source.

Usage: python3 专利/脚本/build_patent_template_docx.py <input.md> <output.docx>
"""
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

BODY_EA = "宋体"
HEAD_EA = "黑体"
LATIN = "Times New Roman"
CODE_LATIN = "Consolas"

USABLE_CM = 16.0

MD_INLINE_RE = re.compile(r"(\*\*.+?\*\*|`[^`]+`)")


def set_run_font(run, ea=BODY_EA, latin=LATIN, size=None, bold=None, color=None):
    run.font.name = latin
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.rFonts
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), latin)
    rfonts.set(qn("w:hAnsi"), latin)
    rfonts.set(qn("w:eastAsia"), ea)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if color is not None:
        run.font.color.rgb = RGBColor(*color)


def add_inline(paragraph, text, *, base_size=10.5, ea=BODY_EA, color=None, bold=False):
    for token in MD_INLINE_RE.split(text):
        if not token:
            continue
        if token.startswith("**") and token.endswith("**") and len(token) > 4:
            add_inline(paragraph, token[2:-2], base_size=base_size, ea=ea, color=color, bold=True)
        elif token.startswith("`") and token.endswith("`") and len(token) > 2:
            run = paragraph.add_run(token[1:-1])
            set_run_font(run, ea=ea, latin=CODE_LATIN, size=base_size - 1.5,
                         bold=(True if bold else None), color=color)
        else:
            run = paragraph.add_run(token)
            set_run_font(run, ea=ea, size=base_size,
                         bold=(True if bold else None), color=color)


def style_normal(doc):
    st = doc.styles["Normal"]
    st.font.name = LATIN
    st.font.size = Pt(10.5)
    rpr = st.element.rPr
    rfonts = rpr.rFonts
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), LATIN)
    rfonts.set(qn("w:hAnsi"), LATIN)
    rfonts.set(qn("w:eastAsia"), BODY_EA)
    pf = st.paragraph_format
    pf.line_spacing = 1.3
    pf.space_before = Pt(0)
    pf.space_after = Pt(3)


def add_heading(doc, text, level):
    sizes = {1: 15, 2: 13, 3: 11.5}
    before = {1: 12, 2: 10, 3: 8}
    after = {1: 6, 2: 4, 3: 3}
    p = doc.add_heading("", level=level)
    run = p.add_run(text)
    set_run_font(run, ea=HEAD_EA, size=sizes[level], bold=True, color=(0, 0, 0))
    pf = p.paragraph_format
    pf.space_before = Pt(before[level])
    pf.space_after = Pt(after[level])
    pf.keep_with_next = True
    pf.line_spacing = 1.15
    return p


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def set_cell_margins(table, top=0, bottom=0, left=80, right=80):
    tblPr = table._tbl.tblPr
    for el in tblPr.findall(qn("w:tblCellMar")):
        tblPr.remove(el)
    mar = OxmlElement("w:tblCellMar")
    for tag, val in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        el = OxmlElement(f"w:{tag}")
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tblPr.insert_element_before(
        mar, "w:tblLook", "w:tblCaption", "w:tblDescription", "w:tblPrChange"
    )


def add_table(doc, all_rows):
    header = all_rows[0]
    rows = all_rows[1:]
    ncol = len(header)
    table = doc.add_table(rows=len(all_rows), cols=ncol)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table.style = "Table Grid"

    widths = None
    h0 = header[0] if header else ""
    if ncol == 2:
        widths = [4.5, USABLE_CM - 4.5]
    elif ncol == 3:
        if h0.startswith("量"):
            widths = [6.5, 5.5, 4.0]
        elif h0.startswith("项"):
            widths = [3.5, 3.5, 9.0]
        elif h0.startswith("方向"):
            widths = [2.8, 5.5, 7.7]
        elif "缩写" in h0:
            widths = [3.2, 5.7, 7.1]
        else:
            widths = [4.5, 5.0, 6.5]
    elif ncol == 4:
        if h0.startswith("编号"):
            widths = [1.3, 2.8, 7.8, 4.1]
        else:
            widths = [4.0, 6.2, 3.0, 2.8]
    else:
        widths = [USABLE_CM / ncol] * ncol

    # table-wide width (python-docx already injected a tblW element)
    tblPr = table._tbl.tblPr
    tblW = tblPr.find(qn("w:tblW"))
    if tblW is None:
        tblW = OxmlElement("w:tblW")
        tblPr.insert_element_before(tblW, "w:jc", "w:tblCellSpacing", "w:tblInd",
                                    "w:tblBorders", "w:shd", "w:tblLayout",
                                    "w:tblCellMar", "w:tblLook", "w:tblCaption",
                                    "w:tblDescription", "w:tblPrChange")
    tblW.set(qn("w:w"), str(int(USABLE_CM * 567)))
    tblW.set(qn("w:type"), "dxa")
    set_cell_margins(table)

    for j, w in enumerate(widths):
        table.columns[j].width = Cm(w)

    is_form = header[0].startswith("专利名称")
    for i, row in enumerate(all_rows):
        tr = table.rows[i]
        for j in range(ncol):
            cell = tr.cells[j]
            cell.width = Cm(widths[j])
            cell.text = ""
            p = cell.paragraphs[0]
            pf = p.paragraph_format
            pf.line_spacing = 1.0
            pf.space_before = Pt(0)
            pf.space_after = Pt(0)
            text = row[j] if j < len(row) else ""
            base = 9.0 if ncol <= 3 else 8.5
            add_inline(p, text, base_size=base)
            if i == 0 and not is_form:
                for run in p.runs:
                    run.font.bold = True
                shade(cell, "D9E2F3")
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if i == 0 and not is_form:
            trPr = tr._tr.get_or_add_trPr()
            tblHeader = OxmlElement("w:tblHeader")
            tblHeader.set(qn("w:val"), "true")
            trPr.append(tblHeader)

    # spacer paragraph
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(2)
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.line_spacing = 1.0
    return table


def split_table_row(line):
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [c.strip() for c in line.split("|")]


def is_separator_row(cells):
    return bool(cells) and all(re.fullmatch(r":?-{2,}:?", c) for c in cells)


def add_picture_block(doc, caption, path):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    run = p.add_run()
    width = 13.5 if caption.startswith("图 1") else 15.0
    run.add_picture(path, width=Cm(width))

    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_before = Pt(0)
    cap.paragraph_format.space_after = Pt(4)
    cr = cap.add_run(caption)
    set_run_font(cr, ea=HEAD_EA, size=9.5, bold=True, color=(0, 0, 0))


def add_footer_page_number(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = p.add_run("第 ")
    set_run_font(r1, size=9, color=(89, 89, 89))
    r = p.add_run()
    fld1 = OxmlElement("w:fldChar")
    fld1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld2 = OxmlElement("w:fldChar")
    fld2.set(qn("w:fldCharType"), "end")
    r._r.append(fld1)
    r._r.append(instr)
    r._r.append(fld2)
    set_run_font(r, size=9, color=(89, 89, 89))
    r3 = p.add_run(" 页")
    set_run_font(r3, size=9, color=(89, 89, 89))


def build(md_path: Path, docx_path: Path):
    lines = md_path.read_text(encoding="utf-8").splitlines()
    doc = Document()
    style_normal(doc)

    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.54)
    sec.bottom_margin = Cm(2.54)
    sec.left_margin = Cm(2.5)
    sec.right_margin = Cm(2.5)
    add_footer_page_number(sec)

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i].rstrip()
        s = line.strip()

        if not s:
            i += 1
            continue

        if s.startswith("# ") and not s.startswith("## "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(6)
            r = p.add_run(s[2:].strip())
            set_run_font(r, ea=HEAD_EA, size=18, bold=True, color=(0, 0, 0))
            i += 1
            continue

        if s.startswith("（依据"):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(8)
            r = p.add_run(s)
            set_run_font(r, size=10, color=(89, 89, 89))
            i += 1
            continue

        if s.startswith("## "):
            add_heading(doc, s[3:].strip(), 1)
            i += 1
            continue
        if s.startswith("### "):
            add_heading(doc, s[4:].strip(), 2)
            i += 1
            continue
        if s.startswith("#### "):
            add_heading(doc, s[5:].strip(), 3)
            i += 1
            continue

        if s.startswith("|"):
            tbl_lines = []
            while i < n and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            parsed = [split_table_row(t) for t in tbl_lines]
            parsed = [row for row in parsed if not is_separator_row(row)]
            if parsed:
                add_table(doc, parsed)
            continue

        m = re.match(r"^!\[(.+?)\]\((.+?)\)$", s)
        if m:
            caption, rel = m.group(1).strip(), m.group(2).strip()
            img_path = (md_path.parent / rel) if not Path(rel).is_absolute() else Path(rel)
            # robust: try relative to the md file, then repo root, then cwd
            if not img_path.exists():
                img_path = md_path.parent.parent / rel
            if not img_path.exists():
                img_path = Path(rel)
            add_picture_block(doc, caption, str(img_path))
            i += 1
            continue

        if s.startswith("> "):
            p = doc.add_paragraph()
            pf = p.paragraph_format
            pf.left_indent = Cm(0.74)
            pf.first_line_indent = Cm(0)
            pf.space_before = Pt(2)
            pf.space_after = Pt(4)
            add_inline(p, s[2:].strip(), base_size=9.5, color=(89, 89, 89))
            i += 1
            continue

        mb = re.match(r"^([-*])\s+(.*)$", s)
        if mb:
            p = doc.add_paragraph()
            pf = p.paragraph_format
            pf.left_indent = Cm(0.74)
            pf.first_line_indent = Cm(-0.35)
            pf.space_after = Pt(2)
            r = p.add_run("• ")
            set_run_font(r, size=10.5)
            add_inline(p, mb.group(2))
            i += 1
            continue

        mo = re.match(r"^(\d+)\.\s+(.*)$", s)
        if mo:
            p = doc.add_paragraph()
            pf = p.paragraph_format
            pf.left_indent = Cm(0.74)
            pf.first_line_indent = Cm(-0.45)
            pf.space_after = Pt(2)
            r = p.add_run(f"{mo.group(1)}. ")
            set_run_font(r, size=10.5)
            add_inline(p, mo.group(2))
            i += 1
            continue

        # default paragraph
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.first_line_indent = Cm(0.74)
        add_inline(p, s)
        i += 1

    doc.core_properties.title = "发明专利申请技术资料交底书"
    doc.core_properties.author = ""
    doc.save(str(docx_path))


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    md = Path(sys.argv[1])
    out = Path(sys.argv[2])
    build(md, out)
    print(f"wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
