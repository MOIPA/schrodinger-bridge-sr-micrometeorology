#!/usr/bin/env python3
"""按原版（瑞途）模板的格式生成最终交底书。

母版：专利/模板/瑞途专利交底书模板-通用_转换母版.docx
  —— 保留原版的页眉（logo + 标题）、页脚页码、基本信息表、备注和「正文 A」样式；
  —— 自「一、发明名称」起替换为 04_交底书_最终版.md 的内容。

用法：python3 专利/脚本/build_final_docx.py [input.md] [output.docx]
"""
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TEMPLATE = ROOT / "模板" / "瑞途专利交底书模板-通用_转换母版.docx"

BODY_FONT = "SimSun"          # 原版正文 eastAsia 字体
HEAD_FONT = "SimHei"          # 标题字体(黑体),与正文宋体区分
BODY_SIZE = 12
HEADING_SIZE = {1: 16, 2: 14, 3: 13}
USABLE_CM = 16.8


# ---------------------------------------------------------------------------
# runs / paragraphs
# ---------------------------------------------------------------------------
def _set_fonts(run, ea, size, bold=False):
    rPr = run._element.get_or_add_rPr()
    rf = rPr.rFonts
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rPr.insert(0, rf)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rf.set(qn(attr), ea)
    if size:
        run.font.size = Pt(size)
    if bold:
        run.font.bold = True


def add_inline(par, text, ea=BODY_FONT, size=BODY_SIZE, base_bold=False):
    """给段落加 runs；解析 **粗体**，去掉残留的 markdown 反引号。"""
    text = text.replace("`", "")
    parts = re.split(r"(\*\*.+?\*\*)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            t = part[2:-2]
            bold = True
        else:
            t = part
            bold = base_bold
        if not t:
            continue
        r = par.add_run(t)
        _set_fonts(r, ea, size, bold=bold)


def body_par(doc, text, *, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=BODY_SIZE, bold=False,
             left=None, first=None, space_after=6, keep_with_next=False):
    p = doc.add_paragraph(style="正文 A")
    pf = p.paragraph_format
    pf.space_before = Pt(0)
    pf.space_after = Pt(space_after)
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    if left is not None:
        pf.left_indent = Cm(left)
    if first is not None:
        pf.first_line_indent = Cm(first)
    if keep_with_next:
        pf.keep_with_next = True
    p.alignment = align
    add_inline(p, text, ea=BODY_FONT, size=size, base_bold=bold)
    return p


def heading_par(doc, text, level):
    """level=1：原版一级标题（居中、SimSong Bold 14pt）；level=2/3：左对齐同字体。"""
    p = doc.add_paragraph(style="正文 A")
    p.paragraph_format.space_before = Pt(10 if level >= 2 else 14)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if level == 1 else WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.keep_with_next = True
    add_inline(p, text, ea=HEAD_FONT, size=HEADING_SIZE.get(level, 13), base_bold=True)
    return p


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------
def set_cell_borders(cell, color="000000", sz="4"):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = OxmlElement("w:tcBorders")
    for side in ("top", "left", "bottom", "right"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), sz)
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), color)
        borders.append(el)
    tcPr.append(borders)


def table_set_borders(table):
    tbl = table._tbl
    tblPr = tbl.tblPr
    old = tblPr.find(qn("w:tblBorders"))
    if old is not None:
        tblPr.remove(old)
    b = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "000000")
        b.append(el)
    tblPr.append(b)


def shade(cell, fill="CED7E7"):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def set_cell_margins(table, top=40, bottom=40, left=80, right=80):
    tblPr = table._tbl.tblPr
    old = tblPr.find(qn("w:tblCellMar"))
    if old is not None:
        tblPr.remove(old)
    mar = OxmlElement("w:tblCellMar")
    for side, val in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    # tblCellMar must precede tblLook (if present)
    tblLook = tblPr.find(qn("w:tblLook"))
    if tblLook is not None:
        tblLook.addprevious(mar)
    else:
        tblPr.append(mar)


def split_row(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def column_widths(header):
    n = len(header)
    h0 = header[0]
    if h0 == "编号":
        return [1.1, 2.8, 12.9], 10.5
    if h0 == "适用配置":
        return [2.8, 3.0, 11.0], 10.0
    if h0 == "记号":
        return [3.8, 13.0], 11.5
    if h0 in ("输入组（×通道数）", "输入组及通道数"):
        return [3.3, 6.5, 2.9, 4.1], 10.5
    if n == 2:
        return [3.6, 13.2], 11
    if h0 == "量":
        return [5.6, 5.2, 6.0], 11
    if h0 == "项" and header[1] == "来源":
        return [3.2, 3.0, 10.6], 10.5
    if h0 == "方向":
        return [2.5, 5.0, 9.3], 10.8
    if h0 == "缩写/代号":
        return [2.8, 6.2, 7.8], 10.5
    return [USABLE_CM / n] * n, 10.5


def add_table(doc, rows):
    header = split_row(rows[0])
    data = [split_row(r) for r in rows[2:]]
    ncol = len(header)
    table = doc.add_table(rows=1 + len(data), cols=ncol)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table_set_borders(table)
    set_cell_margins(table)
    widths, fs = column_widths(header)
    # fixed layout
    tblPr = table._tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblPr.append(layout)
    for i, w in enumerate(widths):
        table.columns[i].width = Cm(w)

    def fill(row_idx, cells, bold=False):
        for j in range(ncol):
            cell = table.cell(row_idx, j)
            cell.width = Cm(widths[j])
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            pf = p.paragraph_format
            pf.space_before = Pt(0)
            pf.space_after = Pt(0)
            pf.line_spacing = 1.0
            txt = cells[j] if j < len(cells) else ""
            add_inline(p, txt, ea=BODY_FONT, size=fs, base_bold=bold)
            set_cell_borders(cell)

    fill(0, header, bold=True)
    for j in range(ncol):
        shade(table.cell(0, j))
    # repeat header row
    trPr = table.rows[0]._tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader")
    th.set(qn("w:val"), "true")
    trPr.append(th)
    for i, r in enumerate(data, 1):
        fill(i, r)
    return table


# ---------------------------------------------------------------------------
# main conversion
# ---------------------------------------------------------------------------
def clear_template_body(doc):
    body = doc.element.body
    children = list(body)
    start = None
    for i, el in enumerate(children):
        if el.tag == qn("w:p"):
            txt = "".join(t.text or "" for t in el.iter(qn("w:t")))
            if txt.strip().startswith("一、发明名称"):
                start = i
                break
    if start is None:
        raise RuntimeError("母版中找不到「一、发明名称」")
    for el in children[start:]:
        if el.tag == qn("w:sectPr"):
            continue
        body.remove(el)


def fill_basic_info(doc, patent_title):
    """保留原版基本信息表，预填专利名称与「发明」选项，并用 ☐ 补回被转版丢掉的复选框。

    原版 .doc 的选项是 Word FORMCHECKBOX 域；Pages 转成 .docx 时域丢失，只剩文字。
    """
    t = doc.tables[0]
    # 专利名称
    cell = t.rows[0].cells[1]
    p = cell.paragraphs[0]
    if not p.runs:
        r = p.add_run(patent_title)
        _set_fonts(r, "SimSun", 12)
    else:  # 已有内容则只在空时填
        if not p.text.strip():
            p.runs[0].text = patent_title
    # 与选项有关的 4 行
    # 1 拟申请专利类型：run 结构 ['发明','  ','实用新型  外观设计','  ','发明和实用同时']
    runs = t.rows[1].cells[1].paragraphs[0].runs
    if len(runs) >= 5:
        runs[0].text = "☑ 发明"
        runs[2].text = "☐ 实用新型  ☐ 外观设计"
        runs[4].text = "☐ 发明和实用同时"
    # 2 相关权限
    r = t.rows[2].cells[1].paragraphs[0].runs
    if r:
        r[0].text = "☐ 提前公开  ☐ 放弃主动修改权限"
    # 3 提交申请时提实审
    r = t.rows[3].cells[1].paragraphs[0].runs
    if r:
        r[0].text = "☐ 是        ☐ 否"
    # 9 是否费减备案
    r = t.rows[9].cells[1].paragraphs[0].runs
    if r:
        r[0].text = "☐ 是  ☐ 否"


def add_image_block(doc, caption, path, width_cm):
    p = doc.add_paragraph(style="正文 A")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    run = p.add_run()
    run.add_picture(str(path), width=Cm(width_cm))
    cap = doc.add_paragraph(style="正文 A")
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(6)
    add_inline(cap, caption, ea=HEAD_FONT, size=12, base_bold=True)


def build(md_path: Path, docx_path: Path):
    doc = Document(str(TEMPLATE))
    clear_template_body(doc)

    lines = md_path.read_text(encoding="utf-8").splitlines()
    patent_title = ""
    for k, l in enumerate(lines):
        if l.startswith("## 一、发明名称"):
            for nxt in lines[k + 1:]:
                if nxt.strip():
                    patent_title = nxt.strip()
                    break
            break
    fill_basic_info(doc, patent_title)
    n = len(lines)
    i = 0
    while i < n:
        line = lines[i].rstrip()
        if not line.strip():
            i += 1
            continue

        # --- headings
        if line.startswith("#"):
            m = re.match(r"^(#{1,4})\s+(.*)$", line)
            lvl = len(m.group(1)) - 1  # '##' -> level 1
            hp = heading_par(doc, m.group(2).strip(), max(1, lvl))
            if m.group(2).strip().startswith("附："):
                hp.paragraph_format.keep_with_next = False
            i += 1
            continue

        # --- images
        if line.startswith("!["):
            m = re.match(r"!\[(.*?)\]\((.*?)\)", line)
            caption, rel = m.group(1).strip(), m.group(2).strip()
            path = (md_path.parent / rel).resolve()
            fm = re.search(r"图\s*(\d)", caption)
            num = int(fm.group(1)) if fm else 1
            width = {1: 16.4, 2: 16.4, 3: 16.4, 4: 16.4}.get(num, 16.4)
            add_image_block(doc, caption, path, width)
            i += 1
            continue

        # --- tables
        if line.startswith("|"):
            rows = []
            while i < n and lines[i].startswith("|"):
                rows.append(lines[i].strip())
                i += 1
            add_table(doc, rows)
            continue

        # --- blockquotes (rendered as body paragraphs)
        if line.startswith(">"):
            txt = line.lstrip(">").strip()
            if txt:
                body_par(doc, txt)
            i += 1
            continue

        # --- bullet list
        if line.startswith("- ") or line.startswith("• "):
            txt = "• " + line[2:].strip()
            body_par(doc, txt, left=0.7, first=-0.7)
            i += 1
            continue

        # --- numbered list
        if re.match(r"^\d+[\.、]\s", line):
            body_par(doc, line.strip(), left=0.7, first=-0.7)
            i += 1
            continue

        # --- plain paragraph: merge following non-blank non-block lines
        buf = [line.strip()]
        i += 1
        while i < n and lines[i].strip() and not lines[i].startswith(("|", "#", "![", ">", "- ")):
            buf.append(lines[i].strip())
            i += 1
        body_par(doc, "".join(buf))

    doc.save(str(docx_path))
    print(f"wrote {docx_path} ({docx_path.stat().st_size} bytes)")


def main():
    md = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "04_交底书_最终版.md"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "04_交底书_最终版.docx"
    build(md, out)


if __name__ == "__main__":
    main()
