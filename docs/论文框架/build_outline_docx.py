# -*- coding: utf-8 -*-
"""生成《硕士学位论文框架与完成进度》docx。

章节骨架严格沿用导师《研究任务计划与硕士论文大纲》，不改结构；
所有数字均可经“附录 A 数字出处索引”追溯到 docs/ 下的报告文件。
"""

import os

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "硕士论文框架与进度_20261113.docx")

FONT_CN_BODY = "宋体"
FONT_CN_HEAD = "黑体"
FONT_EN = "Times New Roman"

DONE, PART, NEG, TODO, WIP = "已完成", "部分完成", "负结果", "未开始", "进行中"
STATUS_COLOR = {
    DONE: RGBColor(0x1E, 0x7A, 0x34),
    PART: RGBColor(0xB4, 0x5F, 0x06),
    NEG: RGBColor(0xC0, 0x39, 0x2B),
    TODO: RGBColor(0x80, 0x80, 0x80),
    WIP: RGBColor(0x1F, 0x4E, 0x9A),
}
STATUS_FILL = {
    DONE: "E4F0E6",
    PART: "FBEFD9",
    NEG: "F8E0DC",
    TODO: "EFEFEF",
    WIP: "DDE7F4",
}


# --------------------------------------------------------------------------
# 基础排版工具
# --------------------------------------------------------------------------
def set_font(run, cn=FONT_CN_BODY, size=10.5, bold=False, color=None, en=FONT_EN):
    run.font.size = Pt(size)
    run.bold = bold
    run.font.name = en
    if color is not None:
        run.font.color.rgb = color
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), en)
    rfonts.set(qn("w:hAnsi"), en)
    rfonts.set(qn("w:eastAsia"), cn)


def set_para_format(p, before=0, after=4, line=1.45, first_indent=None,
                    align=None, keep_with_next=False, size=10.5):
    """行距按“倍数 × 字号”折算成固定磅值，保证换字体后版面不变形。"""
    pf = p.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = Pt(round(size * line, 1))
    if first_indent is not None:
        pf.first_line_indent = Cm(first_indent)
    if align is not None:
        p.alignment = align
    if keep_with_next:
        pf.keep_with_next = True


def shade_cell(cell, fill):
    tcpr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcpr.append(shd)


def cell_valign_center(cell):
    tcpr = cell._tc.get_or_add_tcPr()
    va = OxmlElement("w:vAlign")
    va.set(qn("w:val"), "center")
    tcpr.append(va)


def set_cell_margins(table, top=60, bottom=60, left=90, right=90):
    tblpr = table._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for tag, val in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        el = OxmlElement("w:" + tag)
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tblpr.append(mar)


def set_col_widths(table, widths_cm):
    """同时写 tblGrid 与每个单元格的 tcW —— 只写 tcW 时 LibreOffice 会用等分网格。"""
    table.autofit = False
    tblpr = table._tbl.tblPr
    tblw = tblpr.find(qn("w:tblW"))
    if tblw is None:
        tblw = OxmlElement("w:tblW")
        tblpr.append(tblw)
    tblw.set(qn("w:w"), str(int(sum(widths_cm) * 567)))
    tblw.set(qn("w:type"), "dxa")
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblpr.append(layout)
    for i, w in enumerate(widths_cm):
        table.columns[i].width = Cm(w)
    for row in table.rows:
        for i, w in enumerate(widths_cm):
            row.cells[i].width = Cm(w)


def repeat_header(row):
    trpr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:tblHeader")
    el.set(qn("w:val"), "true")
    trpr.append(el)


def add_field(paragraph, instr, size=9, cn=FONT_CN_BODY):
    run = paragraph.add_run()
    set_font(run, cn=cn, size=size)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr_el = OxmlElement("w:instrText")
    instr_el.set(qn("xml:space"), "preserve")
    instr_el.text = instr
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr_el)
    run._r.append(fld_end)


# --------------------------------------------------------------------------
# 文档级构件
# --------------------------------------------------------------------------
def build_table(doc, headers, rows, widths, font_size=9, header_fill="E8EAED",
                status_col=None, zebra=True, pad=60):
    """rows: list of list[str]；status_col 指明哪一列按状态着色/填充。"""
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_cell_margins(table, top=pad, bottom=pad)

    hdr = table.rows[0]
    repeat_header(hdr)
    for i, h in enumerate(headers):
        cell = hdr.cells[i]
        cell.width = Cm(widths[i])
        shade_cell(cell, header_fill)
        cell_valign_center(cell)
        p = cell.paragraphs[0]
        set_para_format(p, before=1, after=1, line=1.15, size=font_size,
                        align=WD_ALIGN_PARAGRAPH.CENTER)
        run = p.add_run(h)
        set_font(run, cn=FONT_CN_HEAD, size=font_size, bold=True)

    for r_idx, row in enumerate(rows):
        tr = table.add_row()
        for c_idx, val in enumerate(row):
            cell = tr.cells[c_idx]
            cell.width = Cm(widths[c_idx])
            cell_valign_center(cell)
            if status_col is not None and c_idx == status_col and val in STATUS_FILL:
                shade_cell(cell, STATUS_FILL[val])
            elif zebra and r_idx % 2 == 1:
                shade_cell(cell, "F7F8F9")
            p = cell.paragraphs[0]
            set_para_format(p, before=1, after=1, line=1.15, size=font_size,
                            align=WD_ALIGN_PARAGRAPH.CENTER
                            if c_idx in (0,) or (status_col is not None and c_idx == status_col)
                            else WD_ALIGN_PARAGRAPH.LEFT)
            run = p.add_run(val)
            color = STATUS_COLOR.get(val) if (status_col is not None and c_idx == status_col) else None
            set_font(run, size=font_size, bold=bool(color), color=color)
    set_col_widths(table, widths)
    return table


def add_caption(doc, text):
    p = doc.add_paragraph()
    set_para_format(p, before=2, after=10, line=1.2, align=WD_ALIGN_PARAGRAPH.LEFT)
    run = p.add_run(text)
    set_font(run, size=8.5, color=RGBColor(0x66, 0x66, 0x66))


# --------------------------------------------------------------------------
# 内容
# --------------------------------------------------------------------------
def build_cover(doc):
    def blank(n=1, size=10.5):
        for _ in range(n):
            par = doc.add_paragraph()
            set_para_format(par, after=0, line=1.0, size=size)

    blank(6)
    p = doc.add_paragraph()
    set_para_format(p, after=6, line=1.2, size=26, align=WD_ALIGN_PARAGRAPH.CENTER)
    set_font(p.add_run("硕士学位论文框架与完成进度"), cn=FONT_CN_HEAD, size=26, bold=True)

    p = doc.add_paragraph()
    set_para_format(p, after=4, line=1.2, size=12, align=WD_ALIGN_PARAGRAPH.CENTER)
    set_font(p.add_run("Research Framework and Progress Report"), size=12,
             color=RGBColor(0x55, 0x55, 0x55))

    blank(3)
    p = doc.add_paragraph()
    set_para_format(p, after=8, line=1.5, size=18, align=WD_ALIGN_PARAGRAPH.CENTER)
    set_font(p.add_run("基于深度学习的低空三维风场时空降尺度研究"), cn=FONT_CN_HEAD, size=18, bold=True)

    p = doc.add_paragraph()
    set_para_format(p, after=6, line=1.4, size=11, align=WD_ALIGN_PARAGRAPH.CENTER)
    set_font(p.add_run("Deep Learning for Spatio-temporal Downscaling of 3-D Wind Fields in the Lower Boundary Layer"),
             size=10.5, color=RGBColor(0x55, 0x55, 0x55))

    blank(6)
    info = [("汇 报 人", "唐子晴"), ("研究方向", "大气科学 · 气象大数据与人工智能"),
            ("所属课题", "深圳低空三维风场降尺度（case01，2020 年 7 月）"),
            ("提交日期", "2026 年 11 月 15 日")]
    for k, v in info:
        p = doc.add_paragraph()
        set_para_format(p, after=6, line=1.4, size=11, align=WD_ALIGN_PARAGRAPH.CENTER)
        set_font(p.add_run(k + "　"), size=11, color=RGBColor(0x44, 0x44, 0x44))
        set_font(p.add_run(v), size=11, bold=True)

    blank(5)
    p = doc.add_paragraph()
    set_para_format(p, after=2, line=1.4, size=9, align=WD_ALIGN_PARAGRAPH.CENTER)
    set_font(p.add_run("依据导师 2026 年 11 月 12 日群内要求整理"), size=9,
             color=RGBColor(0x77, 0x77, 0x77))
    p = doc.add_paragraph()
    set_para_format(p, after=0, line=1.4, size=9, align=WD_ALIGN_PARAGRAPH.CENTER)
    set_font(p.add_run("章节结构沿用导师《研究任务计划与硕士论文大纲》，未作改动"), size=9,
             color=RGBColor(0x77, 0x77, 0x77))


def build_body(doc):
    H1 = lambda t: add_h1(doc, t)
    H2 = lambda t: add_h2(doc, t)

    def body(text, indent=0.0):
        p = doc.add_paragraph()
        set_para_format(p, after=4, line=1.45, first_indent=indent,
                        align=WD_ALIGN_PARAGRAPH.JUSTIFY)
        set_font(p.add_run(text), size=10.5)
        return p

    def lead(text):
        p = doc.add_paragraph()
        set_para_format(p, before=2, after=8, line=1.45, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
        set_font(p.add_run(text), size=10, color=RGBColor(0x3A, 0x3A, 0x3A))

    def field(label, text):
        p = doc.add_paragraph()
        set_para_format(p, after=3, line=1.45, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
        p.paragraph_format.left_indent = Cm(0.0)
        set_font(p.add_run(label + "　"), cn=FONT_CN_HEAD, size=10, bold=True,
                 color=RGBColor(0x22, 0x22, 0x22))
        set_font(p.add_run(text), size=10.5)

    def progress(exp, wr, status, note=""):
        p = doc.add_paragraph()
        set_para_format(p, after=10, line=1.35, align=WD_ALIGN_PARAGRAPH.LEFT)
        set_font(p.add_run("进　度　"), cn=FONT_CN_HEAD, size=10, bold=True,
                 color=RGBColor(0x22, 0x22, 0x22))
        set_font(p.add_run("实验 "), size=9.5, color=RGBColor(0x44, 0x44, 0x44))
        set_font(p.add_run(exp), size=9.5, bold=True)
        set_font(p.add_run("　／　写作 "), size=9.5, color=RGBColor(0x44, 0x44, 0x44))
        set_font(p.add_run(wr), size=9.5, bold=True)
        set_font(p.add_run("　　"), size=9.5)
        set_font(p.add_run("【" + status + "】"), size=10, bold=True,
                 color=STATUS_COLOR[status])
        if note:
            set_font(p.add_run("　" + note), size=9, color=RGBColor(0x66, 0x66, 0x66))

    # ======================================================================
    H1("§0　这份文件是什么")

    body("这是按导师 11 月 12 日群内要求提交的“论文框架 + 每章主要内容 + 完成进度”三合一材料。"
         "章节骨架直接来自导师《研究任务计划与硕士论文大纲》，一级、二级标题不改动；"
         "本文档填进去的是两样东西：每一节准备写什么，以及目前手上已有什么证据。", 0.0)

    p = doc.add_paragraph()
    set_para_format(p, before=2, after=4, line=1.45)
    set_font(p.add_run("三个口径先说清楚："), cn=FONT_CN_HEAD, size=10, bold=True)

    items = [
        ("① 结构不动。", "七章标题、节标题与导师大纲逐字一致。若某节现有证据不足以支撑，"
                    "标注状态并写明缺什么，而不是删节或合并。"),
        ("② 进度分两列。", "“实验”指该节所需的数值实验是否跑完、有无可引用读数；"
                      "“写作”指正文是否已成文。两列分开报，是因为目前实验完成度约八成、写作完成度为零，"
                      "合成一个数字会把问题盖掉。"),
        ("③ 每个数字带出处。", "正文中的结果一律用〔标记〕标注，标记到附录 A 查文件路径。"
                         "凡是项目自建、非导师提供的量，在 §4 逐条列明来源与重建依据。"),
    ]
    for head, txt in items:
        p = doc.add_paragraph()
        set_para_format(p, after=3, line=1.45, first_indent=0.74,
                        align=WD_ALIGN_PARAGRAPH.JUSTIFY)
        set_font(p.add_run(head), cn=FONT_CN_HEAD, size=10, bold=True)
        set_font(p.add_run(txt), size=10.5)

    p = doc.add_paragraph()
    set_para_format(p, before=6, after=4, line=1.45)
    set_font(p.add_run("状态图例："), cn=FONT_CN_HEAD, size=10, bold=True)
    legend = [(DONE, "该节所需实验全部完成，读数可直接写进正文"),
              (PART, "主体已完成，但有明确缺口（缺一组实验或缺一项指标）"),
              (NEG, "实验完成，但结果是负的（精度未提升或变差）——正文会如实写"),
              (WIP, "正在跑，尚无可用读数"),
              (TODO, "尚未开始")]
    table = doc.add_table(rows=0, cols=2)
    table.autofit = False
    set_cell_margins(table, top=30, bottom=30)
    for st, desc in legend:
        tr = table.add_row()
        c0, c1 = tr.cells[0], tr.cells[1]
        c0.width = Cm(3.0)
        c1.width = Cm(13.0)
        shade_cell(c0, STATUS_FILL[st])
        p0 = c0.paragraphs[0]
        set_para_format(p0, before=1, after=1, line=1.2, align=WD_ALIGN_PARAGRAPH.CENTER)
        set_font(p0.add_run("【" + st + "】"), size=9.5, bold=True, color=STATUS_COLOR[st])
        p1 = c1.paragraphs[0]
        set_para_format(p1, before=1, after=1, line=1.2)
        set_font(p1.add_run(desc), size=9.5)
    set_col_widths(table, [2.6, 13.4])

    body("")
    body("一句话结论：七章里有五章可以直接落笔；第 6 章缺的是观测数据接入——不是缺数据（探空数据已确认可得，"
         "属纯工作量）；第 3、4 章各有一处口径需要与老师当面对齐。真正卡进度的不是实验，是写作。")

    # ======================================================================
    doc.add_page_break()
    H1("§1　总体进度")

    H2("分章进度")
    rows = [
        ["第 1 章", "研究背景、国内外进展、研究内容与结构", "文献就绪", "0%", "素材齐，缺成文"],
        ["第 2 章", "数据与变量体系、两个空间、标准化、真值诊断、两层评估", "90%", "0%", "只差观测锚定层"],
        ["第 3 章", "网络结构、分组消融、下垫面、太阳编码、损失设计", "100%", "0%", "含一处系统性负结果"],
        ["第 4 章", "方法对比、分布类指标、监督空间选择、最终配置", "85%", "0%", "一组关键组合未测"],
        ["第 5 章", "技巧—跨度规律、多档联合、时间维增强", "90%", "0%", "T5.3 部分完成"],
        ["第 6 章", "跨参数化、eta 鲁棒性、观测锚定、个例分析", "45%", "0%", "模型侧完成，观测侧未接"],
        ["第 7 章", "主要结论、创新点、局限与展望", "20%", "0%", "依赖前六章定稿"],
    ]
    build_table(doc, ["章", "本章内容", "实验", "写作", "状态说明"], rows,
                [1.7, 7.2, 1.8, 1.5, 3.8], font_size=9)
    add_caption(doc, "表 1　分章进度。实验列按“该章所需实验已产生可引用读数的比例”估；写作列全为 0，"
                     "因为目前没有任何一章正文成文——这是这份框架要解决的问题。")

    H2("35 项任务的完成分布")
    body("导师大纲共列 35 项具体任务（T0.1–T6.5）。按“实验是否做完、有无可引用读数”计：已完成 27 项"
         "（其中 4 项是负结果——实验做完了，但精度没有提升）、部分完成 5 项、未开始 3 项，合计 27/35 ≈ 77%，"
         "约四分之三的实验任务已经收口。剩下的 8 项里，5 项是“差最后一块”（T0.7、T3.5、T5.3、T6.2、T6.5），"
         "3 项需要接入新数据（T0.8、T6.3、T6.4）——而这 3 项中只有 T0.8（风廓线雷达）真正依赖外部资源。"
         "逐项状态见 §3。")
    p = doc.add_paragraph()
    set_para_format(p, before=2, after=8, line=1.45)
    set_font(p.add_run("需要提请注意："), cn=FONT_CN_HEAD, size=10, bold=True,
             color=STATUS_COLOR[NEG])
    set_font(p.add_run("大纲把“原生网格自洽的物理约束”列为创新点之一，而第 3 章的四项约束实验"
                       "（散度、涡度、谱、极值）全部以精度为代价。这一条如何表述，建议组会定口径。"), size=10.5)

    H2("三处需要组会拍板的问题")
    q = [
        ("问题一｜物理约束的负结果怎么写。",
         "第 3.5 节：散度约束确实把输出散度压低 34%、超阈值比例压低 58%，机制成立；但残差模型的输出散度本来"
         "就已经贴着真值水平（P95 5.5×10⁻⁴ 对真值 4.9×10⁻⁴），训练期的惩罚项主要在罚单步估计器的随机噪声。"
         "是写成“机理成立但精度无增量”的定标方法与负结果发现，还是调整创新点表述？"),
        ("问题二｜监督空间的最终形态。",
         "第 4.3 节：双空间联合监督的切变收益（−20.5%）三种子一致显著，主指标改善（−9.2%）则对种子敏感。"
         "更关键的是，联合监督是在扩散/SI 框架上验证的，而目前最优的回归架构是在另一条训练器上训练的——"
         "“回归 + 联合监督”这个组合从来没有跑过。是先补这一组（单臂约 35 min GPU）再定稿检查点 C，"
         "还是按现有结果定稿？"),
        ("问题三｜test 只有 6 天。",
         "全部跨档位结果共用 6 个 24 小时的测试块，所有置信区间都在 ±11 个百分点量级。"
         "四折按日交叉验证的方案已定稿并提交代码（把 test 从 6 天扩到 28 天），但尚无读数。"
         "第 5 章是否等它出结果再写？"),
    ]
    for head, txt in q:
        p = doc.add_paragraph()
        set_para_format(p, before=4, after=2, line=1.4, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
        set_font(p.add_run(head), cn=FONT_CN_HEAD, size=10, bold=True)
        p = doc.add_paragraph()
        set_para_format(p, after=8, line=1.45, first_indent=0.74,
                        align=WD_ALIGN_PARAGRAPH.JUSTIFY)
        set_font(p.add_run(txt), size=10.5)

    # ======================================================================
    doc.add_page_break()
    H1("§2　章节框架与每节主要内容")

    body("以下逐章逐节给出三件事：这一节准备写什么、手上已有什么证据、进度如何。"
         "证据一律用〔标记〕指向附录 A 的文件。第 1 章为综述章，不涉及本文实验。")

    # ---------------------------- 第 1 章 ----------------------------
    H1("第 1 章　绪论")
    lead("本章不依赖本文实验，作用是立题：说明为什么需要 1 km 以下的三维风场、现有方法差在哪、本文要做哪三件事。")

    H2("1.1　研究背景与意义")
    field("写什么", "低空经济（物流、巡检、载人飞行）对 1 km 以下三维风场的业务需求，与现有数值模式业务分辨率"
                   "（3–9 km）之间的落差；动力降尺度每提升一档分辨率的算力代价；由此引出数据驱动降尺度的动机。")
    field("现有证据", "非实验章。产业与政策背景见文献综述〔文献〕；算力代价可用本项目的实际配置作例证——"
                    "四重嵌套 27/9/3/1 km 的模拟成本〔0〕。")
    progress("—", "0%", DONE, "不需实验，素材齐")

    H2("1.2　国内外研究进展")
    field("写什么", "统计降尺度与动力降尺度两条传统路线；深度学习降尺度的三条脉络——判别回归型、生成对抗型、"
                   "扩散/生成型，物理约束作为横切主题；最后落到研究空白：现有工作的降尺度目标多为单层风速，"
                   "或已插值到等压面/固定高度的产品，而“模式层三维风场的监督空间选择”这一精度损失发生在哪个"
                   "空间的问题，尚未被正面研究。")
    field("现有证据", "8 篇核心文献已逐篇读完并成文〔文献〕，与本文的异同对照已成表（含 CorrDiff 系、GAN 系、"
                    "风能资源应用）。综述骨架可直接落笔。")
    progress("—", "0%", DONE, "文献 100%，缺成文")

    H2("1.3　研究内容与论文结构")
    field("写什么", "三项研究内容：① 监督空间选择（模式层监督 vs 双空间联合监督）；② 降尺度技巧随跨度如何变化；"
                   "③ 时间维增强与跨参数化、跨垂直层配置的泛化；配一张七章结构图。")
    field("现有证据", "三项内容分别对应第 4、5、6 章，均已有结果，见后文。")
    progress("100%", "0%", DONE)

    # ---------------------------- 第 2 章 ----------------------------
    H1("第 2 章　数据、变量体系与评估框架")
    lead("本章是全文的“宪法”：数据怎么来、变量怎么选、在哪个空间打分、怎么防泄漏。"
         "后面所有章节的对比之所以可比，全靠这一章的口径。")

    H2("2.1　WRF 四重嵌套模拟、两套参数化配置与观测数据")
    field("写什么", "深圳 case01（2020 年 7 月）四重嵌套 d01–d04（27/9/3/1 km）的模拟配置；myj 与 ysu 两套边界层"
                   "参数化；两端数据的规模与逐时对齐方式；本节末尾交代观测资料的可得性评估。")
    field("现有证据", "细端 d04 按逐 10 分钟抽取共 8928 个样本（744 文件 × 6 帧 × 2 套参数化），粗端 1488 个整点"
                    "样本，两端 744 = 744 逐时对齐；抽查与原始 wrfout 逐点偏差为 0〔0〕。观测可得性："
                    "探空 IGRA 九龙站（45004）完全可得；地面站 GHCNh 域内仅香港 2 站且为 3 小时频次；"
                    "风廓线/激光测风雷达在共享数据中没有〔可行性〕。")
    progress("100%", "0%", DONE)

    H2("2.2　变量体系")
    field("写什么", "动力核心（粗端 U/V 23 层）、几何通道（由 PHB 导出的逐层 z_agl）、下垫面（月均 log z0）、"
                   "时间与太阳强迫编码（cos SZA）；以及“不输入地理坐标”的三条理由和支撑它的反例实验。"
                   "几何通道要专门讨论业务可得性——PHB 在业务系统中不一定输出。")
    field("现有证据", "网络输入 146 通道（72 状态 + 74 条件）；最终输入集 V* = 粗端 U/V（23 层）+ 粗端逐层 z_agl "
                    "+ log z0 + cos(SZA) 单通道 + 细端几何。输入 XLAT/XLONG 的对照臂主指标恶化 0.083 m/s"
                    "（+8.6%，显著），实证支持“坐标不进网络”〔1〕。")
    progress("100%", "0%", DONE)

    H2("2.3　训练空间与评估空间")
    field("写什么", "两种监督方式的定义——模式层监督与双空间联合监督，唯一差别是精度损失在哪个空间计算；"
                   "AGL 11 层交付空间（10–1000 m）与 ln z 线性插值算子；10 m 由 U10/V10 诊断通道承担；"
                   "插值算子本身的误差定标。")
    field("现有证据", "AGL 11 层：10/30/50/70/100/150/200/300/500/700/1000 m。往返试验（AGL→模式层→AGL）"
                    "误差 u 0.146、v 0.155 m/s，约为信号量级的 11%，远小于任务误差（31% 量级），"
                    "因此插值算子不构成瓶颈〔0〕。")
    progress("100%", "0%", DONE)

    H2("2.4　数据使用规范、标准化与模型元数据")
    field("写什么", "防泄漏规则（细端逐时刻量一律禁用，只作监督目标）；标准化细则（风分量 μ=0 只缩放不平移、"
                   "逐层 σ、粗细端独立统计、长尾变量先变换、残差项重算 σ）；eta 配置与统计量作为模型元数据"
                   "随权重一同分发，保证推理端可复现。")
    field("现有证据", "训练/验证/测试 = 528/72/144 小时（71.0/9.7/19.4%），按天气过程切 10 个连续块，"
                    "留出块 0/5/9 互不相邻；σ 只在训练块上统计〔0〕〔冻结〕。")
    progress("100%", "0%", DONE)

    H2("2.5　真值场诊断")
    field("写什么", "四项诊断及其各自回答的问题：各档动能谱与有效分辨率（降尺度目标定在哪）、d04 原生 C 网格的"
                   "∇·(ρu) 残差定标（物理约束应该定多严）、跨嵌套位置偏移（粗端有没有系统位移）、"
                   "两套参数化之间的差异（跨配置泛化的难度基线）。")
    field("现有证据", "各档动能谱在约 7Δx 之后一致变陡（d04 即 7 km），降尺度可学习目标定在其上；"
                    "9 km 与 1 km 之间无系统性位置偏移；myj 与 ysu 近地风速差 1.39 m/s，故训练固定 myj〔0〕。")
    progress("100%", "0%", DONE)

    H2("2.6　两层评估体系、分层维度与显著性检验")
    field("写什么", "内部评估层（以 d04 为裁判，统一在 AGL 空间：逐层误差、切变误差、能谱、分位数、散度残差、"
                   "空间分布）与观测锚定层（地面站 10 m、探空分箱）；分层维度——昼夜、城郊、强弱风、"
                   "相对 PBLH 位置；以及块 bootstrap 显著性检验的口径。")
    field("现有证据", "内部评估层已全部实现并在每一阶段使用，分层掩码含 pbl_low / pbl_ent / pbl_high 三档〔3e〕；"
                    "显著性用配对移动块 bootstrap（块长 24 h、2000 次重采样）〔3c〕。观测锚定层尚未接入，"
                    "对应 6.3、6.4 两节。")
    progress("90%", "0%", PART, "内部层完成，观测层未接")

    # ---------------------------- 第 3 章 ----------------------------
    H1("第 3 章　模式层降尺度基准模型与输入条件分析")
    lead("本章解决“网络吃什么、损失怎么定”两个地基问题，产出最终输入集 V* 与损失 L*。"
         "也是全文唯一一处系统性负结果所在，会如实写并给出机制解释。")

    H2("3.1　网络结构与训练配方")
    field("写什么", "79.26 M 参数 UNet（inner 64、channel_mults [1,2,4,8,8]、attn_res [16]）的三个结构要点："
                   "几何解读通道、高分辨率静态场的中部注入、残差学习；以及训练配方（L1、lr 2×10⁻⁴、"
                   "150 轮上限、耐心 40、固定随机种子）。")
    field("现有证据", "残差输出相对直接输出在同配置下降 27%（1.311 → 0.963 m/s），并且改变了整张消融表的排序——"
                    "直接输出时 15 个配置中有 13 个打不过不学习的插值基线〔1〕。学习率 5×10⁻⁴ → 2×10⁻⁴ "
                    "消除了训练早期的间歇性崩塌，精度打平（0.9574 对 0.9601）〔2〕。")
    progress("100%", "0%", DONE)

    H2("3.2　近地表参数冗余分析与分组消融")
    field("写什么", "按“边界层湍流混合强度”这一条物理通道组织变量，而不是逐个变量判断重要性；然后做分组增量"
                   "消融——MOST 组（RMOL/UST/PBLH）、强度补充组（HFX/T2/PSFC）、垂直层结组（θ 廓线）、"
                   "粗端 W、几何通道。每组的物理含义不同，因此结果可以进入机理讨论而不只是排名。")
    field("现有证据", "以残差基准 0.9634 为参照：cos SZA 替代四通道时间编码 0.9601（打平）、+细端 log z0 "
                    "0.9607（打平）、+θ 廓线 +0.009（显著但仅 0.9%）、+MOST 组 +0.010（不显著）、"
                    "+逐层 z_agl 差场 +0.034、+urban 分数 +0.079、+water/veg +0.081、+坐标 +0.083、"
                    "+二维地形差 +0.116、+粗端 W +0.121、+逐时 PH +0.143〔1〕。")
    progress("100%", "0%", DONE, "含多项负结果，均如实写")

    H2("3.3　下垫面三级消融")
    field("写什么", "log z0 → urban fraction → water/vegetation fraction 的逐级增量，"
                   "分离动量粗糙度通道与热力反差通道各自的贡献。")
    field("现有证据", "只有 log z0 有效（打平，作为必须项保留）；urban 与 water/vegetation 分别 +0.079 / +0.081 m/s，"
                    "显著变差〔1〕。结论：在本文设置下下垫面主要通过动量粗糙度影响风场，热力反差通道没有增量。")
    progress("100%", "0%", DONE)

    H2("3.4　太阳强迫编码方案与地理坐标泄漏对照")
    field("写什么", "仅时间编码 / 仅 cos SZA / 两者兼有三种组合，取最简且不劣者；以及地理坐标泄漏的对照实验——"
                   "这是“不输入坐标”这条设计原则的实证支撑。")
    field("现有证据", "cos SZA 单通道 0.9601 与四通道时间编码 0.9634 打平，按“取最简”选 cos SZA；"
                    "在阶段 3 的胜出架构上复核，四通道时间编码 0.8275（Δ −0.0002，CI [−0.0074, +0.0109]），"
                    "结论稳定，V* 不动〔3i〕。坐标泄漏臂 +0.083 m/s，训练/验证误差下降而测试变差的方向与预期一致〔1〕。")
    progress("100%", "0%", DONE)

    H2("3.5　损失设计：极值项、谱损失、原生网格连续方程约束")
    field("写什么", "四类候选项与纯 L1 的对比；散度约束的离散口径（原生 C 网格、可压缩形式 ∇·(ρu)、"
                   "按真值残差 P95 定标、权重三档敏感性）；以及“机制明明成立却没有正收益”的物理解释。")
    field("现有证据", "负结果。L* = 纯 L1。相对基准：涡度结构匹配 +4.2%、L1+谱 +5.2%、L2 +6.1%、"
                    "散度约束（含预热）+8.6%、极值项 +15.7%（显著有害，退化到插值基线水平）。"
                    "散度约束确实把输出散度压低 34%、超阈值比例压低 58%，但残差模型的输出散度本来就贴着真值"
                    "（P95 5.5×10⁻⁴ 对真值 4.9×10⁻⁴），训练期的 hinge 主要在惩罚单步估计器的随机噪声〔2〕。")
    progress("100%", "0%", NEG, "四项全负，需定口径")

    H2("3.6　本章小结")
    field("写什么", "给出 V* 与 L* 的最终取值；两条工程结论（残差输出是第一杠杆、学习率决定训练稳定性）；"
                   "把“物理约束无正收益”作为机理发现陈述，而不是当作失败一句带过。")
    progress("100%", "0%", DONE)

    # ---------------------------- 第 4 章 ----------------------------
    H1("第 4 章　降尺度方法对比与监督空间选择")
    lead("本章是全文核心，对应里程碑检查点 C——第一篇期刊论文与专利的触发点。")

    H2("4.1　方法对比：插值基线、UNet、Transformer 类、回归 + 扩散两步法")
    field("写什么", "四类方法的公平对比设计（容量匹配、种子重复、同一评估口径）；为什么确定性指标与分布类指标"
                   "必须并报；以及各方法的失效模式。")
    field("现有证据", "主指标（144 h，AGL 10–500 m 矢量 RMSE）：未学习基线 y0 1.1161、双三次插值 1.1617；"
                    "SI 扩散集合 0.9420；回归 0.8277（−12.1%，CI [−0.1856, −0.0520]）、第二种子 0.8215（−12.8%）；"
                    "EDM 两步法 0.8715（−7.5%）；SwinIR 0.9984（+5.9%）；同容量 UNet-small 1.0596（+12.5%）。"
                    "容量从 19.87 M 增至 79.26 M 仅值 11.1%，而同容量档 SwinIR 比 UNet-small 好 5.8%〔3c〕〔3h〕。")
    progress("100%", "0%", DONE)

    H2("4.2　确定性指标与分布类指标的综合评估")
    field("写什么", "为什么不能只用 RMSE 排序；集合质量的三项指标（spread、CRPS、秩直方图）；"
                   "平滑与准确之间的权衡——这一节要为第 4.4 节的最终选型提供理由。")
    field("现有证据", "EDM 的 CRPS 0.3384 为四臂最好（比 SI 集合 −6.8%），spread/RMSE 由 0.61–0.69 修复到 "
                    "0.87–0.91，秩直方图由 U 形翻成中间隆起；但 RMSE 输给纯回归。结论定为“要条件均值选回归，"
                    "要概率分布选 EDM”〔3g〕。SwinIR 点误差更差但切变误差更平滑（−12.2%），属“以抹平换差分平滑”〔3c〕。")
    progress("100%", "0%", DONE)

    H2("4.3　监督空间的选择")
    field("写什么", "模式层监督与双空间联合监督的正面对决；附加消融把“监督空间对齐”与“等效低层加权”两种效应"
                   "分开；并论证“直接学习 AGL 层”是被支配方案（主指标与切变两项都更差）。")
    field("现有证据", "基线 0.9574 / 纯 AGL 0.9383（−2.0%，不显著）/ 低层加权 0.8904（−7.0%）/ "
                    "加法联合 0.8697（−9.2%）；切变 0.00885 → 0.00704（−20.5%）。三种子重复后："
                    "切变 −13.7% ~ −20.5% 三种子一致显著、10 m 最低层一致改善，是稳健收益；"
                    "池化主指标的改善为 −0.01% ~ −9.2%（均值 −4.9%），对种子敏感，单种子的 −9.2% 不能单独引用〔3〕。"
                    "效应分解：总增益 ≈ 低层加权 76% + 空间对齐 24%。超分增益随高度单调衰减："
                    "10 m +29.9% → 500 m +18.1% → 1000 m +14.2%〔3f〕。")
    progress("100%", "0%", PART, "主指标种子敏感")

    H2("4.4　本章小结：最终配置与一处尚未闭合的口子")
    field("写什么", "给出 M* + S* + V* + L* 的最终组合；并交代一个尚未闭合的地方——这是本章必须写进去的自我"
                   "批评。")
    field("现有证据", "按主指标排序，回归 + 模式层监督的 0.8277 为目前最优；联合监督的收益主要在切变（−20.5%）"
                    "与低层。但联合监督是在扩散/SI 框架上验证的，回归是在另一条训练器上——"
                    "“回归 + 联合监督”这个组合没有任何配置，从未跑过。这是检查点 C 之前唯一值得补的关键臂，"
                    "单臂约 35 min GPU〔3c〕〔配置〕。")
    progress("85%", "0%", PART, "关键组合未测")

    # ---------------------------- 第 5 章 ----------------------------
    H1("第 5 章　跨分辨率与时间维降尺度")
    lead("本章回答“跨度变大怎么办”和“时间上怎么加密”，是第二篇期刊论文的主体。")

    H2("5.1　27/9/3 km → 1 km 的技巧退化规律与有效分辨率解释")
    field("写什么", "三个分辨率档位（外加一个合成稀释探针）的绝对误差与相对插值增益；用 WRF 有效分辨率理论解释"
                   "“增益为何不随跨度衰减”；并明确写出样本量带来的置信区间限制。")
    field("现有证据", "绝对 RMSE 0.4748 / 0.8277 / 1.0909（3× / 9× / 27×）；插值基线 0.6433 / 1.1161 / 1.5168；"
                    "相对增益 26.2% / 25.8% / 28.1%（极差 2.2 个百分点）。54 km 合成点（由 d01 隔点抽样构造）"
                    "1.2008 / 1.7041 / 29.5%。硬限制：test 只有 6 个 24 h 块，增益置信区间宽约 ±11 个百分点，"
                    "因此只能说“看不出随跨度衰减”〔4c〕。")
    progress("100%", "0%", DONE)

    H2("5.2　辅助变量价值随降尺度跨度的变化")
    field("写什么", "在 27→1 上复做缩减版消融，检验两个假设：辅助变量的边际价值是否随跨度增大而增大；"
                   "粗端 W 的价值是否随输入分辨率变化。同时要交代一次中途修正——T4.3 曾出现离群读数，"
                   "复核后确认是训练器与评估口径错配，统一口径后重训。")
    field("现有证据", "统一回归口径后：aux 1.0835（Δ −0.0074，不显著）、w 1.0923（Δ +0.0014，不显著）；"
                    "3→1 加 W 为 0.4696（Δ −0.0053，显著）。多档联合（T4.2）：multi9 0.4730（Δ −0.0018，不显著）、"
                    "multi27 0.4703（Δ −0.0045，CI [−0.0101, −0.0008]，显著但小于 0.0100 的实用性门槛），"
                    "按事先冻结的判据只计为边际增量〔4b〕〔4d〕。")
    progress("100%", "0%", DONE, "含一次口径错配的更正")

    H2("5.3　逐时 → 逐 10 分钟时间增强：方法、基线与变率评估")
    field("写什么", "由两端整点帧重建中间 5 帧的窗口任务；线性时间插值（LI）基线；评估以 10 分钟变率的分布"
                   "与增量误差为主——不以逐点 RMSE 定胜负，否则“压平变率”就能骗到好分数。")
    field("现有证据", "u/v RMSE 0.4769 → 0.4437 m/s（−6.96%），合并 5 个时效的配对块 bootstrap +7.53%"
                    "（CI [+6.28, +10.25]）；w −12.80%，10 m 风 −9.10%。10 分钟增量量级 0.904 × 真值"
                    "（LI 为 0.937 ×），增量误差 0.3504 → 0.3103（−11.45%），即收益不是靠压平变率换来的〔5a〕。")
    progress("70%", "0%", PART, "时间谱与 rank 直方图未做")

    H2("5.4　本章小结")
    field("写什么", "两条结论（增益平台的存在、时间维存在可测技巧）+ 一条限制（置信区间宽度来自样本量）+ "
                   "与第二篇文章的关系。")
    progress("90%", "0%", PART, "待 5.3 补齐谱与 rank")

    # ---------------------------- 第 6 章 ----------------------------
    H1("第 6 章　泛化能力、鲁棒性与观测锚定检验")
    lead("本章检验“模型学到的是物理映射，还是这份数据的指纹”。目前完成一半：模型侧做完了，观测侧还没接。")

    H2("6.1　跨参数化配置泛化")
    field("写什么", "配置 1 训练 → 配置 2 测试及反向，回答模型学到的是参数化的指纹还是物理映射；"
                   "四个迁移臂的对称性检验。")
    field("现有证据", "四臂相对插值增益（种子均值）：myj→myj 27.81%、ysu→ysu 29.15%、myj→ysu 26.11%、"
                    "ysu→myj 23.86%。可迁移但不对称：正向掉 1.7 个百分点、反向掉 5.3 个百分点，两臂种子范围"
                    "不重叠；反向均值贴在预登记的 24% 线上，因此只写“贴线、略偏单向”，不写“证明对称”〔6b〕。")
    progress("100%", "0%", DONE)

    H2("6.2　粗端垂直层配置不匹配的鲁棒性与输入适配")
    field("写什么", "粗端 eta 与训练时不一致时的性能损失；以及输入适配方法 adapt_coarse_input() 的设计"
                   "（按真实高度定位源坐标 → 插值到训练时的静态层高序列 → 范围检查与日志）。")
    field("现有证据", "以“评估期把粗端前 23 层按 2×/4× 抽稀再线性插回”作近似：2× 1.0915（Δ +0.0006，不显著）、"
                    "4× 1.1211（Δ +0.0302，+2.8%，显著）；相对插值增益不降反升（28.1% → 28.6% → 29.0%）〔6a〕。"
                    "这是扰动近似，不是换 eta 重跑；adapt_coarse_input() 本身尚未实现。")
    progress("60%", "0%", PART, "抽稀近似，非重跑")

    H2("6.3　地面站 10 m 检验")
    field("写什么", "产品与 d04 分别对观测的误差并列报告——要回答的是“产品与真值共同离真实大气有多远”，"
                   "而不是“产品离真值有多远”；须注明 WRF U10 为瞬时量、观测为 10 分钟平均的定义差异。")
    field("现有证据", "暂无。数据部分可得：GHCNh 域内仅香港 2 站（45039 / 45045），时间分辨率 3 小时；"
                    "深圳本地站（59493）不在该数据集中〔可行性〕。")
    progress("0%", "0%", TODO, "需先接入 2 站")

    H2("6.4　垂直廓线检验")
    field("写什么", "GPS 探空按 AGL 目标层分箱平均后与产品对比；限定过渡时段（气球升速稳定）、"
                   "给 bootstrap 置信区间、说明气球漂移带来的代表性误差。若后续取得雷达资料，"
                   "增加连续廓线并单列一节。")
    field("现有证据", "暂无。数据已确认可得：IGRA 九龙站（45004，22.31°N / 114.17°E，距域中心约 35 km，"
                    "1949–2026 共 8.8 万条记录），不依赖外部资源，属纯工作量〔可行性〕。")
    progress("0%", "0%", TODO, "数据可得，未接入")

    H2("6.5　典型天气过程个例分析")
    field("写什么", "强风 / 大切变过程、晴天日循环、夜间稳定边界层（低空急流）三类共 2–3 个个例的场结构对比图。")
    field("现有证据", "已有素材：07-31 强风日与同协议确定性基线打平（+0.011），其余四天赢 0.16–0.23、"
                    "07-30 赢 0.051；日变化曲线呈“清晨难、傍晚易”，幅度 1.63×〔3e〕。夜间低空急流个例尚未挑选。")
    progress("50%", "0%", PART, "个例未挑")

    H2("6.6　面向低空保障应用的能力与局限")
    field("写什么", "把前面各章的数字翻译成应用语言——哪些高度、哪些天气条件下可用，误差多大，什么情况下不能用。"
                   "这一节是全文与“低空经济”这个立项理由之间的兑现环节。")
    progress("—", "0%", TODO, "依赖 6.3/6.4 结果")

    # ---------------------------- 第 7 章 ----------------------------
    H1("第 7 章　总结与展望")
    lead("本章不产生新结果，全部内容由前六章支撑。")

    H2("7.1　主要结论")
    field("写什么", "五条结论，分别对应第 4、5、6 章：① 输入集与损失的收敛过程及其机理；② 监督空间选择的收益"
                   "与效应分解；③ 技巧随跨度不衰减（含样本量限制）；④ 时间维的可测技巧；⑤ 跨参数化可迁移"
                   "但不对称。")
    progress("100%", "0%", DONE, "素材齐")

    H2("7.2　创新点")
    field("写什么", "大纲列出五条。按现有证据逐条核对后，其中四条有直接支撑，一条需要调整表述："
                   "① 模式层三维目标与监督空间选择的正面研究（支撑充分）；"
                   "② 可微插值层双空间联合监督（切变 −20.5% 三种子稳健，主指标种子敏感）；"
                   "③ 原生网格自洽的物理约束——⚠ 四项约束实验全部负收益，建议改成“定标方法 + 负结果发现”；"
                   "④ 跨档位技巧退化规律（四个点、增益极差 2.2 个百分点，样本量受限）；"
                   "⑤ 两层评估体系与输入适配机制（内部层完成，观测层与适配函数待补）。")
    progress("100%", "0%", NEG, "第③条需定口径")

    H2("7.3　局限与展望")
    field("写什么", "局限：仅一个月的模拟、天气型覆盖有限；垂直观测密度不足；跨档位结果共用 6 天测试集。"
                   "展望：生成式时间降尺度、与微尺度模式衔接、观测锚定层的完整闭环。")
    progress("100%", "0%", DONE)

    # ---------------------------- §3 ----------------------------
    doc.add_page_break()
    H1("§3　任务清单与完成状态")
    body("下表逐项对应导师大纲的 35 项任务。状态判定只看“该任务所需实验是否完成、有无可引用读数”，"
         "不看正文是否成文（成文进度统一记在 §1.1 的写作列）。")

    rows = [
        ["T0.1", "数据管线与四档一致性核对", DONE, "744 = 744 逐时对齐，逐点偏差 0", "d01–d03 已供阶段 4 使用"],
        ["T0.2", "训练空间与标准化", DONE, "23 层、146 通道，σ 仅训练块统计", "—"],
        ["T0.3", "AGL 评估空间与插值算子", DONE, "11 层，往返误差 0.15 m/s", "—"],
        ["T0.4", "插值误差定标", DONE, "约为信号量级的 11%", "—"],
        ["T0.5", "真值诊断四项", DONE, "7Δx 变陡、无系统位移、配置差 1.39 m/s", "—"],
        ["T0.6", "数据划分", DONE, "10 块，528/72/144 h", "6 天 test 是全篇 CI 宽的根因"],
        ["T0.7", "评估协议（两层）", PART, "内部层全部实现，含相对 PBLH 分层", "观测锚定层未接入"],
        ["T0.8", "风廓线雷达资料", TODO, "—", "共享数据中无，需老师协调"],
        ["T1.1", "基线", DONE, "y0 1.1161 / 双三次 1.1617", "—"],
        ["T1.2", "几何通道消融", DONE, "z_agl 差场 +0.034、地形差 +0.116", "均显著变差"],
        ["T1.3", "增量消融（W/MOST/强度组/θ/PH）", DONE, "无一改善，最差 +0.243", "—"],
        ["T1.4", "太阳强迫编码", DONE, "cos SZA 0.9601 对四通道 0.9634", "按最简原则取 cos SZA"],
        ["T1.5", "下垫面三级消融", DONE, "z0 有效；urban/水植 +0.079/+0.081", "热力通道无增量"],
        ["T1.6", "输出形式", DONE, "残差输出 −27%", "第一杠杆"],
        ["T1.7", "坐标泄漏对照", DONE, "+0.083 m/s（显著变差）", "反例成立"],
        ["T2.1", "损失对比", NEG, "谱 +5.2%、L2 +6.1%", "负结果"],
        ["T2.2", "极值损失", NEG, "+15.7%，退化到基线水平", "负结果，显著有害"],
        ["T2.3", "连续方程约束", NEG, "+8.6%；散度 −34%、超阈值 −58%", "机制成立、精度无增量"],
        ["T2.4", "涡度结构匹配", NEG, "+4.2%", "负结果"],
        ["T3.1–3.3", "架构对比（3 项）", DONE, "回归 0.8277 / EDM 0.8715 / SwinIR 0.9984", "—"],
        ["T3.4", "消融复核", DONE, "tenc Δ−0.0002、z0 Δ+0.0046", "V* 不动"],
        ["T3.5", "监督空间对比", PART, "联合 0.8697（−9.2%），切变 −20.5%", "主指标种子敏感；与回归未合测"],
        ["T4.1", "27→1 与 3→1", DONE, "1.0909 / 0.4748（增益 28.1% / 26.2%）", "—"],
        ["T4.2", "多档联合", DONE, "multi27 Δ−0.0045 < 0.0100 门槛", "显著但未过实用门槛"],
        ["T4.3", "缩减消融复做", DONE, "统一口径后 aux Δ−0.0074、w Δ+0.0014", "口径错配已结案"],
        ["T5.1", "时间增强模块", DONE, "0.4769 → 0.4437 m/s（−6.96%）", "—"],
        ["T5.2", "LI 基线", DONE, "0.4769 m/s", "—"],
        ["T5.3", "变率/谱/rank 评估", PART, "变率与增量误差已做", "时间谱、rank 直方图未做"],
        ["T6.1", "跨参数化泛化", DONE, "27.8/29.2/26.1/23.9%", "可迁移但不对称"],
        ["T6.2", "eta 不匹配与输入适配", PART, "2× 无损失、4× +2.8%", "抽稀近似；adapt 函数未实现"],
        ["T6.3", "地面站 10 m 检验", TODO, "—", "香港 2 站（3 小时）可得，未接入"],
        ["T6.4", "探空廓线检验", TODO, "—", "IGRA 九龙站可得，纯工作量"],
        ["T6.5", "典型过程个例分析", PART, "07-31 强风日、日循环曲线", "低空急流个例未挑"],
    ]
    build_table(doc, ["编号", "任务", "状态", "主要证据 / 产物", "缺口与备注"], rows,
                [1.8, 4.5, 1.8, 4.5, 3.4], font_size=8.5, status_col=2)
    add_caption(doc, "表 2　35 项任务状态一览（T3.1–3.3 三项架构对比合并为一行，按 3 项计）。"
                     "计数：已完成 27（含负结果 4）、部分完成 5、未开始 3，合计 35。"
                     "证据列的数字均可在附录 A 对应文件中找到原始表格。")

    # ---------------------------- §4 ----------------------------
    H1("§4　自建项与口径偏离声明")

    body("以下各项不是导师提供的现成数据或既定口径，而是项目自行重建、自行选定或与大纲字面存在偏差的实现。"
         "按项目规则，凡涉及这些内容，正文必须显式标注来源与重建依据——这一节就是那份清单，"
         "写作时会照此逐条加注。")

    rows = [
        ["1", "粗端 log z0", "自建",
         "大纲表 1 列为必须输入，但老师未提供数据。由服务器共享的 WPS 静态地理数据（MODIS 下垫面 + "
         "月植被覆盖度），按 WRF 自带 Noah Z0BRD 公式（查 VEGPARM.TBL）离线重建；水面按大纲规定取月均表值"
         "（wrfout 不输出 ZNT，协议冻结 §3 已记录）。",
         "“按 WRF Noah 公式由 WPS 静态地理数据重建”"],
        ["2", "逐层 z_agl（几何通道）", "自算",
         "由 wrfout 的 PHB 导出（PHB/g − HGT，不用 PH）。算法为大纲明确规定，非自选口径。",
         "“自 wrfout PHB 计算，算法见大纲 §2”"],
        ["3", "cos(SZA)", "自算",
         "由时间与经纬度计算的天文量。已与 WRF 输出 COSZEN 逐点核验，最大偏差 0.007。",
         "“天文公式计算，与 COSZEN 核验偏差 0.007”"],
        ["4", "54 km 粗端点", "自建合成",
         "非第四级嵌套，由 d01（27 km）隔点抽样构造的稀释探针，仅用于“跨度继续增大”的趋势外推。",
         "图注写明“合成稀释点，非独立模拟”"],
        ["5", "T6.2 的层不匹配扰动", "近似方法",
         "评估期把粗端前 23 层按 2×/4× 抽稀再线性插回，是扰动近似，不是换 eta 重跑。",
         "“抽稀扰动近似，非换 eta 重跑”"],
        ["6", "EDM 两步法实现", "自实现",
         "Karras 预条件 + Heun 采样，自行实现，非 PhysicsNeMo 官方实现；与原文的超参对齐情况需在正文说明。",
         "“依据 Karras 等（2022）自行实现”"],
        ["7", "四折 CV 的标准化统计量", "已知局限",
         "沿用基座训练集的 σ，对测试日存在轻微统计泄漏；判据已冻结，读数时须一并报告该局限。",
         "“σ 沿用基座，存在轻微泄漏”"],
        ["8", "训练层数 23 层", "口径待确认",
         "大纲括注“2 km 以下所有层”字面约为 40 层；实际取 23 层（模式层索引 3–25），"
         "理由是 2 km 以上不进入评估。需在组会确认是否需改。",
         "正文注明“取 2 km 以下 23 层”"],
    ]
    build_table(doc, ["#", "项目", "性质", "来源与重建依据", "正文标注方式"], rows,
                [0.9, 3.1, 1.9, 6.5, 3.6], font_size=8.5)
    add_caption(doc, "表 3　自建项与口径偏离清单。第 1、2 项是此前汇报中被质疑过的两处，正文会按此格式加注。")

    # ---------------------------- §5 ----------------------------
    H1("§5　下一步安排")
    body("按里程碑，检查点 C（方法定稿 + 首篇投稿 + 专利）尚未达成，D（全部冻结）未到。"
         "以下排期以“实验收尾 + 写作启动”并行推进为原则。")

    rows = [
        ["11 月下旬", "补“回归 + 联合监督”臂，定稿检查点 C 的方法口径",
         "1 臂约 35 min GPU；结果直接决定 4.4 与 7.2 怎么写"],
        ["11 月下旬", "四折按日 CV 出读数，收窄第 5 章置信区间",
         "代码已提交，约 2.5 GPU 时；判据已冻结"],
        ["11 月下旬 – 12 月上旬", "撰写第 2、3、4 章正文",
         "第 2 章基本是誊写；第 3、4 章需补图"],
        ["12 月", "接入 IGRA 探空（6.4）与香港 2 站（6.3）",
         "纯工作量，无外部依赖；T0.8 雷达需老师协调"],
        ["12 月", "撰写第 5、6 章正文", "依赖上两项读数"],
        ["1 月", "个例分析（6.5）、全文合稿、专利交底书",
         "专利须在首篇投稿前递交"],
    ]
    build_table(doc, ["时间", "事项", "依赖 / 成本"], rows,
                [3.4, 7.4, 5.2], font_size=9)
    add_caption(doc, "表 4　至检查点 D 的排期。")

    # ---------------------------- 附录 ----------------------------
    H1("附录 A　数字出处索引")
    body("正文中〔标记〕与文件路径的对应关系如下。表中路径均相对于项目根目录；"
         "每个文件内的原始表格即为该数字的唯一来源，复核时按“摘要数与明细数同源”的规则整表重跑。"
         "本文件由 docs/论文框架/build_outline_docx.py 生成，数字均取自上述文件，未做二次加工。")

    rows = [
        ["〔0〕", "docs/阶段报告/阶段0_数据工程与协议冻结.md", "数据规模、对齐、划分、插值定标、真值诊断"],
        ["〔冻结〕", "docs/大纲阶段0_协议冻结.md", "协议条款与判据（含 eta 与 ZNT 处理）"],
        ["〔1〕", "docs/阶段报告/阶段1_输入变量消融.md", "V* 收敛全过程与全部对照臂读数"],
        ["〔2〕", "docs/阶段报告/阶段2_损失函数与物理约束.md", "L* 对比与散度约束机制分析"],
        ["〔3〕", "docs/阶段报告/阶段3_监督空间对比.md", "联合监督四臂、三种子重复、效应分解"],
        ["〔3c〕", "docs/阶段报告/阶段3c_架构对比_终评.md", "主指标、置信区间、切变、SwinIR"],
        ["〔3e〕", "docs/阶段报告/阶段3e_日变化与逐日稳健性.md", "日变化幅度、逐日结果、分层掩码"],
        ["〔3f〕", "docs/阶段报告/阶段3f_垂直增益剖面.md", "增益随高度衰减"],
        ["〔3g〕", "docs/阶段报告/阶段3g_EDM两步法与概率评估.md", "CRPS、spread、秩直方图"],
        ["〔3h〕", "docs/阶段报告/阶段3h_容量对照与种子稳健性.md", "容量对照、种子范围"],
        ["〔3i〕", "docs/阶段报告/阶段3i_T3.4_输入消融复核.md", "T3.4 复核两臂"],
        ["〔4a〕〔4b〕〔4c〕〔4d〕", "docs/阶段报告/阶段4*.md", "跨档位、T4.3 复核、技巧跨度曲线、多档联合"],
        ["〔5a〕", "docs/阶段报告/阶段5a_T5.1_时间降尺度.md", "时间增强全部读数"],
        ["〔6a〕", "docs/阶段报告/阶段6a_T6.2_粗端层抽稀.md", "2×/4× 抽稀结果"],
        ["〔6b〕", "docs/阶段报告/阶段6b_T6.1_跨参数化零样本.md", "四个迁移臂"],
        ["〔噪声〕", "docs/阶段3_多种子重复_噪声地板.md", "种子噪声地板 0.0082"],
        ["〔可行性〕", "docs/大纲可行性分析.md", "观测资料可得性（GHCNh / IGRA / 雷达）"],
        ["〔4e〕", "docs/阶段4e_四折CV_方案.md", "四折按日 CV 方案与冻结判据"],
        ["〔文献〕", "docs/论文总结/", "8 篇核心文献的逐篇总结与异同对照"],
        ["〔配置〕", "configs/深圳/phase3_arch、configs/深圳/phase4", "各实验臂的完整配置（含未建的联合监督回归臂）"],
    ]
    build_table(doc, ["标记", "文件路径", "内容"], rows,
                [3.3, 7.4, 5.3], font_size=8.0, pad=30)




def add_h1(doc, text):
    p = doc.add_paragraph()
    set_para_format(p, before=16, after=8, line=1.3, size=16, keep_with_next=True)
    p.paragraph_format.page_break_before = False
    run = p.add_run(text)
    set_font(run, cn=FONT_CN_HEAD, size=16, bold=True, color=RGBColor(0x1A, 0x1A, 0x1A))
    # 章标题下加一条细分隔线
    pPr = p._p.get_or_add_pPr()
    pbdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "8")
    bottom.set(qn("w:space"), "4")
    bottom.set(qn("w:color"), "999999")
    pbdr.append(bottom)
    pPr.append(pbdr)
    return p


def add_h2(doc, text):
    p = doc.add_paragraph()
    set_para_format(p, before=9, after=3, line=1.35, size=12, keep_with_next=True)
    run = p.add_run(text)
    set_font(run, cn=FONT_CN_HEAD, size=12, bold=True, color=RGBColor(0x22, 0x22, 0x22))
    return p


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------
def main():
    doc = Document()

    # 页面设置
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.4)
    sec.bottom_margin = Cm(2.4)
    sec.left_margin = Cm(2.5)
    sec.right_margin = Cm(2.5)
    sec.header_distance = Cm(1.4)
    sec.footer_distance = Cm(1.4)

    # 正文样式
    normal = doc.styles["Normal"]
    normal.font.name = FONT_EN
    normal.font.size = Pt(10.5)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), FONT_CN_BODY)

    # 页眉
    sec.different_first_page_header_footer = True
    hp = sec.header.paragraphs[0]
    set_para_format(hp, after=0, line=1.0, align=WD_ALIGN_PARAGRAPH.RIGHT)
    set_font(hp.add_run("硕士学位论文框架与完成进度　|　2026 年 11 月"), size=8.5,
             color=RGBColor(0x88, 0x88, 0x88))

    # 页脚页码
    fp = sec.footer.paragraphs[0]
    set_para_format(fp, after=0, line=1.0, align=WD_ALIGN_PARAGRAPH.CENTER)
    set_font(fp.add_run("— "), size=9)
    add_field(fp, "PAGE")
    set_font(fp.add_run(" —"), size=9)

    build_cover(doc)
    sec2 = doc.add_section(WD_SECTION.NEW_PAGE)
    sec2.different_first_page_header_footer = False
    build_body(doc)

    doc.save(OUT)
    print("saved:", OUT)
    print("size:", os.path.getsize(OUT), "bytes")


if __name__ == "__main__":
    main()
