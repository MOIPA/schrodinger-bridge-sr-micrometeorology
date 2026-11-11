#!/usr/bin/env python3
"""Build the thesis proposal DOCX from the Markdown source.

The Markdown file is the single source of truth. This script only handles
layout: cover page, headings, justified body text, grid tables, page numbers,
hanging-indent references, and the two administrative forms.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ROW_HEIGHT_RULE
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor, Cm

HERE = Path(__file__).resolve().parent
SRC = HERE / "Proposal_Generative_Diffusion_3D_Wind_Downscaling.md"
OUT = HERE / "Proposal_TangZiqing_2026.docx"

BODY_FONT = "Times New Roman"
EA_FONT = "SimSun"


# --------------------------------------------------------------------------- #
# Low-level helpers
# --------------------------------------------------------------------------- #
def set_run_font(run, size=None, bold=None, italic=None, color=None):
    run.font.name = BODY_FONT
    run._element.rPr.rFonts.set(qn("w:eastAsia"), EA_FONT)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic
    if color is not None:
        run.font.color.rgb = color


def add_runs(paragraph, text, size=12, bold=False, italic=False, color=None):
    """Add text with **bold** and *italic* inline markup."""
    pattern = re.compile(r"(\*\*.+?\*\*|\*[^*]+?\*)")
    pos = 0
    for m in pattern.finditer(text):
        if m.start() > pos:
            run = paragraph.add_run(text[pos:m.start()])
            set_run_font(run, size, bold, italic, color)
        token = m.group(0)
        if token.startswith("**"):
            run = paragraph.add_run(token[2:-2])
            set_run_font(run, size, True, italic, color)
        else:
            run = paragraph.add_run(token[1:-1])
            set_run_font(run, size, bold, True, color)
        pos = m.end()
    if pos < len(text):
        run = paragraph.add_run(text[pos:])
        set_run_font(run, size, bold, italic, color)


def shade_cell(cell, hex_fill="E7E6E6"):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def set_cell_margins(table, top=40, bottom=40, left=70, right=70):
    tblPr = table._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for tag, value in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        node = OxmlElement(f"w:{tag}")
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")
        mar.append(node)
    tblPr.append(mar)


def repeat_header(row):
    trPr = row._tr.get_or_add_trPr()
    tblHeader = OxmlElement("w:tblHeader")
    tblHeader.set(qn("w:val"), "true")
    trPr.append(tblHeader)


def cant_split(row):
    trPr = row._tr.get_or_add_trPr()
    cantSplit = OxmlElement("w:cantSplit")
    cantSplit.set(qn("w:val"), "true")
    trPr.append(cantSplit)


def add_page_number(paragraph):
    run = paragraph.add_run()
    fldChar1 = OxmlElement("w:fldChar")
    fldChar1.set(qn("w:fldCharType"), "begin")
    instrText = OxmlElement("w:instrText")
    instrText.set(qn("xml:space"), "preserve")
    instrText.text = " PAGE "
    fldChar2 = OxmlElement("w:fldChar")
    fldChar2.set(qn("w:fldCharType"), "separate")
    t = OxmlElement("w:t")
    t.text = "1"
    fldChar3 = OxmlElement("w:fldChar")
    fldChar3.set(qn("w:fldCharType"), "end")
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(t)
    run._r.append(fldChar3)


def add_horizontal_rule(paragraph):
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "6")
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), "999999")
    pBdr.append(bottom)
    pPr.append(pBdr)


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def parse_front_matter(lines):
    meta = {}
    if lines and lines[0].strip() == "---":
        end = 1
        while end < len(lines) and lines[end].strip() != "---":
            line = lines[end]
            if ":" in line:
                key, value = line.split(":", 1)
                meta[key.strip()] = value.strip()
            end += 1
        return meta, lines[end + 1:]
    return meta, lines


def is_table_sep(line):
    stripped = line.strip()
    return "---" in stripped and bool(re.match(r"^\|[\s\-:|]+\|$", stripped))


def split_table_row(line):
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [cell.strip() for cell in line.split("|")]


def body_word_count(lines):
    """Count words in Sections 1-7, excluding tables, headings, references."""
    count = 0
    in_body = True
    for line in lines:
        s = line.strip()
        if s.startswith("# References") or s.startswith("# Administrative"):
            in_body = False
        if not in_body:
            continue
        if not s or s.startswith("#") or s.startswith("|") or s == "\\":
            continue
        count += len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'’\-/]*", s))
    return count


# --------------------------------------------------------------------------- #
# Document construction
# --------------------------------------------------------------------------- #
def main():
    raw = SRC.read_text(encoding="utf-8")
    lines = raw.splitlines()
    meta, body = parse_front_matter(lines)

    doc = Document()

    # Page setup: A4, 2.54 cm top/bottom, 3.17 cm left/right.
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.54)
    sec.bottom_margin = Cm(2.54)
    sec.left_margin = Cm(3.17)
    sec.right_margin = Cm(3.17)
    sec.header_distance = Cm(1.25)
    sec.footer_distance = Cm(1.25)
    sec.different_first_page_header_footer = True

    # Normal style.
    normal = doc.styles["Normal"]
    normal.font.name = BODY_FONT
    normal.font.size = Pt(12)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), EA_FONT)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    # Header and footer (not on the cover).
    header = sec.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r = header.add_run("Thesis Proposal Report  |  Tang Ziqing  |  November 2026")
    set_run_font(r, 8.5, color=RGBColor(0x66, 0x66, 0x66))

    footer = sec.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_page_number(footer)
    for run in footer.runs:
        set_run_font(run, 10, color=RGBColor(0x33, 0x33, 0x33))

    # ------------------------------------------------------------------ #
    # Cover page
    # ------------------------------------------------------------------ #
    def cover_para(text="", size=12, bold=False, space_before=0, space_after=0, color=None):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(space_before)
        p.paragraph_format.space_after = Pt(space_after)
        p.paragraph_format.line_spacing = 1.15
        if text:
            add_runs(p, text, size=size, bold=bold, color=color)
        return p

    cover_para("NANJING-HELSINKI INSTITUTE IN ATMOSPHERIC", 12, True, space_before=18, space_after=2)
    cover_para("AND EARTH SYSTEM SCIENCES", 12, True, space_after=2)
    cover_para("NANJING UNIVERSITY", 12, True, space_after=42)

    cover_para("THESIS PROPOSAL REPORT", 20, True, space_after=30)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.line_spacing = 1.2
    r1 = p.add_run("Generative Diffusion Model for 3D")
    set_run_font(r1, 22, True)
    r1.add_break()
    r2 = p.add_run("Low-Altitude Wind Field Downscaling")
    set_run_font(r2, 22, True)

    cover_para("", 12, space_after=30)

    # Cover fields table (borderless).
    fields = [
        ("Name", meta.get("name", "")),
        ("Student ID", meta.get("student_id", "")),
        ("Major", meta.get("major", "")),
        ("Mentor", meta.get("mentor", "")),
        ("Title of Report", meta.get("title", "")),
        ("Submission date", meta.get("date", "")),
    ]
    table = doc.add_table(rows=len(fields), cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table.columns[0].width = Cm(4.9)
    table.columns[1].width = Cm(9.6)
    for i, (label, value) in enumerate(fields):
        cells = table.rows[i].cells
        cells[0].width = Cm(4.9)
        cells[1].width = Cm(9.6)
        for j, txt in enumerate((label, value)):
            cell_p = cells[j].paragraphs[0]
            cell_p.paragraph_format.space_before = Pt(5)
            cell_p.paragraph_format.space_after = Pt(5)
            cell_p.paragraph_format.line_spacing = 1.1
            cell_p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.LEFT
            add_runs(cell_p, txt, size=11.5, bold=(j == 0))
        # remove borders
        for cell in cells:
            tcPr = cell._tc.get_or_add_tcPr()
            borders = OxmlElement("w:tcBorders")
            for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
                el = OxmlElement(f"w:{edge}")
                el.set(qn("w:val"), "nil")
                borders.append(el)
            tcPr.append(borders)

    cover_para("", 12, space_before=24, space_after=0)
    cover_para("A thesis proposal submitted for the degree of Master of Science", 10.5, False, color=RGBColor(0x44, 0x44, 0x44))
    cover_para("in Atmospheric Science", 10.5, False, color=RGBColor(0x44, 0x44, 0x44))

    cover_para("Student's signature: ____________________    Date: ____________________",
               10.5, False, space_before=42)

    doc.add_page_break()

    # ------------------------------------------------------------------ #
    # Body
    # ------------------------------------------------------------------ #
    i = 0
    in_references = False
    in_forms = False
    pending_page_break = False

    def add_body_para(text, style="normal"):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.space_before = Pt(0)
        if style == "ref":
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.left_indent = Inches(0.5)
            p.paragraph_format.first_line_indent = Inches(-0.5)
            p.paragraph_format.space_after = Pt(4)
        elif style == "formblanks":
            p.paragraph_format.space_after = Pt(18)
            p.paragraph_format.line_spacing = 1.0
        if text.startswith("**Table"):
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.space_before = Pt(6)
        add_runs(p, text, size=11 if style == "ref" else 12)
        return p

    while i < len(body):
        line = body[i]
        s = line.strip()

        if not s:
            i += 1
            continue

        # Headings
        if s.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.keep_with_next = False
            add_runs(p, s[4:], size=11.5, bold=True)
            i += 1
            continue

        if s.startswith("## "):
            if in_forms and s.startswith("## Record of Thesis Proposal Defence"):
                doc.add_page_break()
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(5)
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.keep_with_next = True
            add_runs(p, s[3:], size=13, bold=True)
            i += 1
            continue

        if s.startswith("# "):
            title = s[2:]
            if title.startswith("References"):
                in_references = True
                in_forms = False
            elif title.startswith("Administrative Forms"):
                doc.add_page_break()
                in_references = False
                in_forms = True
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(18 if in_references else (6 if in_forms else 16))
            p.paragraph_format.space_after = Pt(8)
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.keep_with_next = True
            add_runs(p, title, size=16, bold=True)
            if in_forms:
                add_horizontal_rule(p)
            i += 1
            continue

        # Backslash blank lines in forms
        if s == "\\":
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(18)
            p.paragraph_format.line_spacing = 1.0
            i += 1
            continue

        # Tables
        if s.startswith("|"):
            rows = []
            while i < len(body) and body[i].strip().startswith("|"):
                if not is_table_sep(body[i]):
                    rows.append(split_table_row(body[i]))
                i += 1
            if not rows:
                continue
            ncols = max(len(r) for r in rows)
            rows = [r + [""] * (ncols - len(r)) for r in rows]
            table = doc.add_table(rows=len(rows), cols=ncols)
            table.style = "Table Grid"
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            table.autofit = True
            set_cell_margins(table)
            fs = 8.0 if ncols >= 7 else (8.5 if ncols >= 5 else 9.0)
            is_assessment = rows and "Specialization / direction" in rows[0]
            for r_idx, row in enumerate(rows):
                tr = table.rows[r_idx]
                cant_split(tr)
                if is_assessment and r_idx > 0:
                    tr.height = Inches(0.38)
                    tr.height_rule = WD_ROW_HEIGHT_RULE.AT_LEAST
                if r_idx == 0:
                    repeat_header(tr)
                for c_idx, cell_text in enumerate(row):
                    cell = tr.cells[c_idx]
                    p = cell.paragraphs[0]
                    p.paragraph_format.space_before = Pt(1)
                    p.paragraph_format.space_after = Pt(1)
                    p.paragraph_format.line_spacing = 1.0
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                    add_runs(p, cell_text, size=fs, bold=(r_idx == 0))
                    if r_idx == 0:
                        shade_cell(cell)
            # spacing after table
            spacer = doc.add_paragraph()
            spacer.paragraph_format.space_after = Pt(2)
            spacer.paragraph_format.line_spacing = 1.0
            spacer.add_run("").font.size = Pt(2)
            continue

        # Figures
        if s.startswith("!["):
            m = re.match(r"^!\[.*?\]\((.+?)\)\s*$", s)
            if m:
                img = SRC.parent / m.group(1)
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(6)
                p.paragraph_format.space_after = Pt(2)
                p.paragraph_format.keep_with_next = True
                p.add_run().add_picture(str(img), width=Cm(14.6))
                i += 1
                continue

        # Figure captions
        if s.startswith("**Figure "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(12)
            p.paragraph_format.line_spacing = 1.15
            add_runs(p, s, size=9.5)
            i += 1
            continue

        # Regular paragraph
        if in_references:
            add_body_para(s, style="ref")
        elif in_forms and (s.startswith("Mentor's signature") or s.startswith("Signature of the assessment")):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(360) if s.startswith("Mentor's") else Pt(200)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.tab_stops.add_tab_stop(Inches(6.27), WD_TAB_ALIGNMENT.RIGHT)
            left, right = s.split("    Date:", 1)
            add_runs(p, left, size=10.5)
            p.add_run("\t")
            add_runs(p, "Date:" + right, size=10.5)
        else:
            add_body_para(s)

        i += 1

    # ------------------------------------------------------------------ #
    # Properties and validation
    # ------------------------------------------------------------------ #
    doc.core_properties.title = meta.get("title", "")
    doc.core_properties.author = meta.get("name", "")
    doc.core_properties.subject = "Thesis proposal report"
    doc.core_properties.keywords = "low-altitude wind, 3D downscaling, diffusion model, WRF"

    doc.save(OUT)

    reopened = Document(OUT)
    body_words = body_word_count(body)
    print(f"Wrote {OUT}")
    print(f"Paragraphs: {len(reopened.paragraphs)}, tables: {len(reopened.tables)}")
    print(f"Body words (Sections 1-7, excluding tables/references): {body_words}")
    print(f"File size: {OUT.stat().st_size / 1024:.1f} KB")

    # Sanity checks
    assert body_words >= 3000, "Body word count below the master's requirement"
    assert len(reopened.tables) >= 4, "Expected at least 4 tables (2 content + 2 forms)"
    text = "\n".join(p.text for p in reopened.paragraphs)
    for needle in (
        "Proposed Title and Abstract",
        "Proposed Scientific Problem and Significance",
        "Current Status of International and Domestic Studies",
        "Specific Contents, Objectives and Key Scientific Problems",
        "Research Plan and Feasibility",
        "Progress Related to This Proposed Study",
        "Preliminary Chapter Outline",
        "References",
        "Administrative Forms",
    ):
        assert needle in text, f"Missing section: {needle}"
    print("Validation: all required sections present, word count OK.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
