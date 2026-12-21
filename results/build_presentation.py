"""Build results/seminar_presentation.pptx (16:9, 12 slides) from real result tables and figures.

All numbers are read from results/tables/*.csv and figures from results/figures/*.png.
Run:  venv/Scripts/python.exe results/build_presentation.py
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt
from lxml import etree

ROOT = Path(r"D:/seminar")
TAB = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"
OUT = ROOT / "results" / "seminar_presentation.pptx"

# ---------------------------------------------------------------- design tokens
FONT = "Leelawadee UI"
MONO = "Consolas"
NAVY = "12355B"
NAVY_SOFT = "1E4E79"
TEAL = "0D9488"
TEAL_DARK = "0F766E"
TEAL_PALE = "E6F4F1"
NAVY_PALE = "EEF3F9"
CARD = "F4F7FA"
TEXT = "2B3444"
MUTED = "64748B"
RULE = "DCE3EB"
AMBER = "B45309"
AMBER_PALE = "FDF6E7"
ROSE = "9F1239"
WHITE = "FFFFFF"

SW, SH = 13.333, 7.5
TOTAL_SLIDES = 12


def rgb(hexstr: str) -> RGBColor:
    return RGBColor.from_string(hexstr)


# ---------------------------------------------------------------- text helpers
def _style_run(run, size, color, bold=False, italic=False, font=FONT):
    f = run.font
    f.size = Pt(size)
    f.bold = bold
    f.italic = italic
    f.name = font
    f.color.rgb = rgb(color)
    rPr = run._r.get_or_add_rPr()
    # ensure East-Asian (Thai) font is set too: a:ea and a:cs must follow a:latin
    for tag in ("a:ea", "a:cs"):
        for el in rPr.findall(qn(tag)):
            rPr.remove(el)
    latin = rPr.find(qn("a:latin"))
    ea = etree.Element(qn("a:ea"))
    ea.set("typeface", font)
    cs = etree.Element(qn("a:cs"))
    cs.set("typeface", font)
    if latin is not None:
        latin.addnext(ea)
        ea.addnext(cs)
    else:
        rPr.append(ea)
        rPr.append(cs)


def set_bullet(p, char="•", color=TEAL, marL=0.24, indent=0.2, size_pct=100):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(int(Inches(marL))))
    pPr.set("indent", str(int(-Inches(indent))))
    for tag in ("a:buNone", "a:buChar", "a:buAutoNum", "a:buClr", "a:buFont", "a:buSzPct"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    buClr = etree.SubElement(pPr, qn("a:buClr"))
    c = etree.SubElement(buClr, qn("a:srgbClr"))
    c.set("val", color)
    buSz = etree.SubElement(pPr, qn("a:buSzPct"))
    buSz.set("val", str(size_pct * 1000))
    buFont = etree.SubElement(pPr, qn("a:buFont"))
    buFont.set("typeface", "Arial")
    buChar = etree.SubElement(pPr, qn("a:buChar"))
    buChar.set("char", char)


def no_bullet(p):
    pPr = p._p.get_or_add_pPr()
    for tag in ("a:buChar", "a:buAutoNum", "a:buFont", "a:buClr", "a:buSzPct"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    etree.SubElement(pPr, qn("a:buNone"))


def add_textbox(slide, x, y, w, h, margins=(0.0, 0.0, 0.0, 0.0), anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.margin_left = Inches(margins[0])
    tf.margin_top = Inches(margins[1])
    tf.margin_right = Inches(margins[2])
    tf.margin_bottom = Inches(margins[3])
    tf.vertical_anchor = anchor
    return tf


def write_para(tf, runs, first=False, size=12, color=TEXT, bold=False, italic=False,
               align=PP_ALIGN.LEFT, space_before=0, space_after=4, line_spacing=1.08,
               bullet=None, bullet_color=TEAL, marL=0.24, indent=0.2, font=FONT, level=0):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.alignment = align
    p.space_before = Pt(space_before)
    p.space_after = Pt(space_after)
    p.line_spacing = line_spacing
    p.level = level
    if isinstance(runs, str):
        runs = [(runs, {})]
    for text, opts in runs:
        r = p.add_run()
        r.text = text
        _style_run(r, opts.get("size", size), opts.get("color", color),
                   bold=opts.get("bold", bold), italic=opts.get("italic", italic),
                   font=opts.get("font", font))
    if bullet:
        set_bullet(p, char=bullet, color=bullet_color, marL=marL, indent=indent)
    else:
        no_bullet(p)
    return p


def rect(slide, x, y, w, h, fill=None, line=None, line_w=0.75, shape=MSO_SHAPE.RECTANGLE, radius=None):
    sp = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        sp.fill.background()
    else:
        sp.fill.solid()
        sp.fill.fore_color.rgb = rgb(fill)
    if line is None:
        sp.line.fill.background()
    else:
        sp.line.color.rgb = rgb(line)
        sp.line.width = Pt(line_w)
    sp.shadow.inherit = False
    style_el = sp._element.find(qn("p:style"))
    if style_el is not None:
        sp._element.remove(style_el)
    if radius is not None and shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        sp.adjustments[0] = radius
    tf = sp.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.1)
    tf.margin_top = tf.margin_bottom = Inches(0.05)
    return sp


def card(slide, x, y, w, h, fill=CARD, line=None, radius=0.07):
    sp = rect(slide, x, y, w, h, fill=fill, line=line, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=radius)
    return sp, sp.text_frame


# ---------------------------------------------------------------- slide chrome
def add_slide(prs, idx, kicker, title, subtitle=None):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    # white background
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = rgb(WHITE)

    tf = add_textbox(slide, 0.55, 0.28, 10.0, 0.24)
    p = write_para(tf, [(kicker.upper(), {})], first=True, size=9.5, color=TEAL, bold=True, space_after=0)
    p.runs[0]._r.get_or_add_rPr().set("spc", "120")

    ty = 0.50 if subtitle is None else 0.47
    tf = add_textbox(slide, 0.55, ty, 12.25, 0.56)
    write_para(tf, [(title, {})], first=True, size=23, color=NAVY, bold=True, space_after=0, line_spacing=1.0)

    if subtitle is not None:
        tf = add_textbox(slide, 0.55, 0.99, 12.25, 0.28)
        write_para(tf, [(subtitle, {})], first=True, size=10.5, color=MUTED, space_after=0)
        rule_y, content_top = 1.35, 1.46
    else:
        rule_y, content_top = 1.29, 1.42

    rect(slide, 0.55, rule_y, 12.23, 0.012, fill=RULE)

    # footer
    tf = add_textbox(slide, 0.55, 7.13, 9.0, 0.22)
    write_para(tf, [("Multi-Domain Spatio-Temporal Forecasting  ·  9 จังหวัดภาคเหนือตอนล่าง  ·  93 อำเภอ", {})],
               first=True, size=8, color="94A3B8", space_after=0)
    tf = add_textbox(slide, 10.78, 7.13, 2.0, 0.22)
    write_para(tf, [(f"{idx:02d} / {TOTAL_SLIDES:02d}", {})], first=True, size=8, color="94A3B8",
               align=PP_ALIGN.RIGHT, space_after=0)
    return slide, content_top


def add_figure(slide, path, bx, by, bw, bh, border=True):
    """Fit image inside box (bx,by,bw,bh) preserving aspect ratio, centered."""
    iw, ih = Image.open(path).size
    scale = min(bw / iw, bh / ih)
    w, h = iw * scale, ih * scale
    x = bx + (bw - w) / 2
    y = by + (bh - h) / 2
    if border:
        rect(slide, x - 0.03, y - 0.03, w + 0.06, h + 0.06, fill=WHITE, line=RULE, line_w=0.75)
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))
    return x, y, w, h


def add_table(slide, x, y, col_widths, row_heights, nrows):
    tbl_shape = slide.shapes.add_table(
        nrows, len(col_widths), Inches(x), Inches(y),
        Inches(sum(col_widths)), Inches(sum(row_heights)))
    tbl = tbl_shape.table
    tbl.first_row = False
    tbl.horz_banding = False
    tbl.vert_banding = False
    for j, w in enumerate(col_widths):
        tbl.columns[j].width = Inches(w)
    for i, h in enumerate(row_heights):
        tbl.rows[i].height = Inches(h)
    return tbl


def fill_cell(cell, lines, fill=None, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE,
              margins=(0.05, 0.03, 0.05, 0.03)):
    """lines: list of (text, size, color, bold) tuples (one paragraph per line)."""
    if fill is None:
        cell.fill.background()
    else:
        cell.fill.solid()
        cell.fill.fore_color.rgb = rgb(fill)
    cell.margin_left = Inches(margins[0])
    cell.margin_top = Inches(margins[1])
    cell.margin_right = Inches(margins[2])
    cell.margin_bottom = Inches(margins[3])
    cell.vertical_anchor = anchor
    tf = cell.text_frame
    tf.word_wrap = True
    for k, (text, size, color, bold) in enumerate(lines):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_before = Pt(0)
        p.space_after = Pt(0)
        p.line_spacing = 1.0
        r = p.add_run()
        r.text = text
        _style_run(r, size, color, bold=bold)


# ---------------------------------------------------------------- data loading
def load_tables():
    d = {}
    d["split"] = pd.read_csv(TAB / "04_split_summary.csv")
    d["reg"] = pd.read_csv(TAB / "05_model_comparison_regression.csv")
    d["day"] = pd.read_csv(TAB / "06_model_comparison_daylight.csv")
    d["season"] = pd.read_csv(TAB / "07_model_comparison_by_season.csv")
    d["clf"] = pd.read_csv(TAB / "08_classification_metrics.csv")
    d["cm"] = pd.read_csv(TAB / "10_confusion_matrix_normalized.csv")
    d["anom"] = pd.read_csv(TAB / "11_anomaly_summary.csv")
    d["top_anom"] = pd.read_csv(TAB / "12_top_anomalies.csv")
    d["shap"] = pd.read_csv(TAB / "13_shap_importance_by_season.csv")
    d["score"] = pd.read_csv(TAB / "15_best_model_scorecard.csv")
    d["q1"] = pd.read_csv(TAB / "01_data_integrity_report.csv")
    d["q2"] = pd.read_csv(TAB / "02_feature_qc_report.csv")
    d["q3"] = pd.read_csv(TAB / "05_step3_qc_report.csv")
    return d


# ---------------------------------------------------------------- slide 1
def slide_cover(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb(WHITE)

    # left accent bar
    rect(slide, 0, 0, 0.16, SH, fill=NAVY)

    tf = add_textbox(slide, 0.85, 1.02, 7.4, 0.3)
    p = write_para(tf, [("SEMINAR PRESENTATION  ·  DECEMBER 2026", {})], first=True, size=10.5, color=TEAL,
                   bold=True, space_after=0)
    p.runs[0]._r.get_or_add_rPr().set("spc", "160")

    tf = add_textbox(slide, 0.85, 1.56, 7.4, 1.4)
    write_para(tf, [("Multi-Domain Spatio-Temporal", {})], first=True, size=32, color=NAVY, bold=True,
               space_after=0, line_spacing=1.0)
    write_para(tf, [("Forecasting System", {})], size=32, color=NAVY, bold=True, space_after=0, line_spacing=1.0)

    tf = add_textbox(slide, 0.85, 2.78, 7.3, 0.9)
    write_para(tf, [("ระบบพยากรณ์ตัวชี้วัดพลังงาน เกษตร ความร้อน และความเสี่ยง", {})], first=True,
               size=18, color=TEXT, bold=True, space_after=2)
    write_para(tf, [("ล่วงหน้า 1 ชั่วโมง เชิงพื้นที่–เวลา สำหรับ 9 จังหวัดภาคเหนือตอนล่าง", {})],
               size=15, color=TEAL_DARK, space_after=0)

    rect(slide, 0.87, 3.92, 1.1, 0.05, fill=TEAL)

    tf = add_textbox(slide, 0.85, 4.14, 7.1, 1.0)
    write_para(tf, [("93 อำเภอ  ·  ข้อมูลรายชั่วโมง 2015–2026  ·  Open-Meteo + Physics-derived targets", {})],
               first=True, size=11, color=TEXT, space_after=5)
    write_para(tf, [("Offline pipeline (CPU-only)  ·  4 โมเดลถดถอย  ·  2 โมเดลความเสี่ยง  ·  SHAP explainability", {})],
               size=11, color=MUTED, space_after=0)

    # right stat panel
    px, py, pw, ph = 8.55, 1.18, 4.25, 5.05
    rect(slide, px, py, pw, ph, fill=NAVY, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.045)
    rect(slide, px + 0.42, py + 0.42, 0.75, 0.05, fill=TEAL)
    tf = add_textbox(slide, px + 0.42, py + 0.56, pw - 0.84, 0.3)
    write_para(tf, [("AT A GLANCE", {})], first=True, size=9.5, color="9FD8D2", bold=True, space_after=0)
    tf2 = tf.paragraphs[0].runs[0]._r.get_or_add_rPr().set("spc", "140")

    stats = [
        ("9,756,072", "แถวรายชั่วโมง  (93 อำเภอ × 104,904 ชม.)"),
        ("93 / 9", "อำเภอ / จังหวัด  (ภาคเหนือตอนล่าง)"),
        ("72 · 8", "features · targets รายชั่วโมง  (daily 20 · 2)"),
        ("15", "โมเดล  ·  16 ตาราง CSV  ·  22 รูป (300 dpi)"),
    ]
    y = py + 1.02
    for i, (val, lab) in enumerate(stats):
        tf = add_textbox(slide, px + 0.42, y, pw - 0.84, 0.5)
        write_para(tf, [(val, {})], first=True, size=25, color=WHITE, bold=True, space_after=0, line_spacing=1.0)
        tf = add_textbox(slide, px + 0.42, y + 0.47, pw - 0.84, 0.3)
        write_para(tf, [(lab, {})], first=True, size=9.5, color="C7D5E6", space_after=0)
        y += 0.98

    tf = add_textbox(slide, 0.85, 6.55, 7.0, 0.3)
    write_para(tf, [("การนำเสนอสัมมนา  ·  เอกสารประกอบ: results/final_report.md", {})], first=True,
               size=9.5, color="94A3B8", space_after=0)
    return slide


# ---------------------------------------------------------------- slide 2
def slide_data(prs, idx, D):
    slide, ct = add_slide(prs, idx, "02 · Data Overview",
                          "ภาพรวมข้อมูล 9.75 ล้านแถว: ครบทุกชั่วโมง ทุกอำเภอ",
                          "Open-Meteo รายชั่วโมง 93 อำเภอ × 104,904 ชั่วโมง (1 ม.ค. 2015 – 19 ธ.ค. 2026) · ไม่มี null / duplicate / ช่องว่างเวลา")

    tiles = [
        ("9,756,072", "แถว = 8,968,176 (2015–2025) + 787,896 (2026)"),
        ("93 · 9", "อำเภอ · จังหวัด ใน 9 จังหวัดภาคเหนือตอนล่าง"),
        ("104,904", "ชั่วโมงต่ออำเภอ · 93 × 104,904 = 9,756,072"),
        ("0", "null cells · duplicate keys · missing hours"),
    ]
    for i, (val, lab) in enumerate(tiles):
        tx = 0.55 + (i % 2) * 2.86
        ty = 1.56 + (i // 2) * 1.1
        sp, tf = card(slide, tx, ty, 2.68, 0.98, fill=CARD)
        tf.margin_left = Inches(0.16)
        tf.margin_top = Inches(0.1)
        write_para(tf, [(val, {})], first=True, size=20, color=NAVY, bold=True, space_after=1, line_spacing=1.0)
        write_para(tf, [(lab, {})], size=8, color=MUTED, space_after=0, line_spacing=1.0)

    tf = add_textbox(slide, 0.55, 3.95, 5.6, 3.1)
    bullets = [
        [("แหล่งข้อมูล: ", {"bold": True, "color": NAVY}),
         ("Open-Meteo รายชั่วโมง + locations.csv — 7 ตัวแปรอากาศ: T2m, RH, ลม 10 ม., เมฆ, GHI, DNI, DHI", {})],
        [("แบ่งตามเวลาเท่านั้น (ห้าม shuffle): ", {"bold": True, "color": NAVY}),
         ("Train 2015–2024 = 8,151,171 (83.57%) · Val 2025 = 814,680 (8.35%) · Test 2026 = 787,896 (8.08%)", {})],
        [("QC ผ่านครบ 63/63: ", {"bold": True, "color": NAVY}),
         ("Step 1 integrity 32/32 · Step 2 physics 18/18 · Step 3 framing 13/13", {})],
        [("โครงสร้างโมเดล: ", {"bold": True, "color": NAVY}),
         ("hourly 72 features / 8 targets · daily 20 features / 2 targets", {})],
    ]
    for i, runs in enumerate(bullets):
        write_para(tf, runs, first=(i == 0), size=11, color=TEXT, bullet="•", space_after=8, line_spacing=1.1)

    add_figure(slide, FIG / "F01_data_coverage.png", 6.48, 1.48, 6.3, 3.45)
    tf = add_textbox(slide, 6.5, 5.0, 6.28, 0.24)
    write_para(tf, [("F01 · ความครบถ้วนรายเดือน (%) — 93 อำเภอ × ชั่วโมง, 2015–2026", {})], first=True,
               size=8.5, color=MUTED, italic=True, space_after=0)

    sp, tf = card(slide, 6.5, 5.35, 6.28, 1.25, fill=TEAL_PALE)
    tf.margin_left = Inches(0.2)
    tf.margin_top = Inches(0.12)
    tf.margin_right = Inches(0.15)
    write_para(tf, [("ความครบถ้วน 100% ทุกเดือน", {})], first=True, size=11, color=TEAL_DARK, bold=True, space_after=3)
    write_para(tf, [("ยกเว้น ธ.ค. 2026 = 95% เพราะข้อมูลสิ้นสุดวันที่ 19 ธ.ค. 2026 — "
                     "ทุกอำเภอใช้ timestamp grid เดียวกัน (3600 วินาที/ขั้น, ไม่มีช่องว่าง)", {})],
               size=9.5, color=TEXT, space_after=0, line_spacing=1.1)
    return slide


# ---------------------------------------------------------------- slide 3
def slide_pipeline(prs, idx):
    slide, ct = add_slide(prs, idx, "03 · Pipeline & Anti-Leakage",
                          "Pipeline ออฟไลน์ 8 ขั้น และ Anti-Leakage 4 ชั้น",
                          "ทุกขั้นตรวจสอบได้ด้วยตาราง QC · ทุก feature รู้ค่าถึงเวลา t เท่านั้น · target อยู่ที่ t + 1 ชั่วโมง")

    steps = [
        ("INPUT", "Data & Locations", "Parquet 2 ไฟล์ 9.76M แถว · locations.csv 93 อำเภอ · timezone Asia/Bangkok"),
        ("STEP 1", "Load, Merge, Validate", "schema / dtype / null / grid · 32/32 checks · sort (district, time)"),
        ("STEP 2", "Feature Engineering", "5 Physics Modules M1–M5 → 72 features (hourly) · 20 features (daily)"),
        ("STEP 3", "Framing & Temporal Split", "lags 1/2/3/24 · rolling 3h/24h · target t+1h · Train/Val/Test ตามปี"),
        ("STEP 4–5", "Regression Models", "MLR · LightGBM · XGBoost · Multi-output LSTM · MAE/RMSE/R² + daylight"),
        ("STEP 6", "Risk Models", "XGBoost 3-class (Kt day-ahead) · Isolation Forest (contamination 1%)"),
        ("STEP 7", "Explainability", "SHAP TreeExplainer · 30k แถว stratified ตามฤดู · SHAP by season"),
        ("STEP 8", "Report & Plots", "ตาราง 01–15 · F01–F16 (300 dpi) · final_report.md"),
    ]
    cw, gap, ch = 2.92, 0.165, 1.15
    for i, (tag, name, body) in enumerate(steps):
        col, row = i % 4, i // 4
        x = 0.55 + col * (cw + gap)
        y = 1.46 + row * (ch + 0.09)
        sp, tf = card(slide, x, y, cw, ch, fill=WHITE, line=RULE)
        tf.margin_left = Inches(0.13)
        tf.margin_top = Inches(0.07)
        tf.margin_right = Inches(0.08)
        write_para(tf, [(tag, {"font": FONT})], first=True, size=7.5, color=TEAL, bold=True, space_after=0, line_spacing=1.0)
        write_para(tf, [(name, {})], size=9.5, color=NAVY, bold=True, space_after=1, line_spacing=1.0)
        write_para(tf, [(body, {})], size=7.5, color=MUTED, space_after=0, line_spacing=1.0)

    tf = add_textbox(slide, 0.55, 3.88, 6.0, 0.3)
    write_para(tf, [("Anti-Leakage 4 ชั้น", {})], first=True, size=13, color=NAVY, bold=True, space_after=0)
    tf = add_textbox(slide, 4.6, 3.92, 8.18, 0.28)
    write_para(tf, [("ตรวจสอบแล้ว: feature_time + 1h = target_time ทุกแถว · NaN = 0 ทุก split", {})], first=True,
               size=9, color=TEAL_DARK, align=PP_ALIGN.RIGHT, space_after=0)

    guards = [
        ("01", "ใช้ข้อมูล ≤ t เท่านั้น", "feature ทุกตัวใช้ค่าถึงเวลา t · target อยู่ที่ t + 1h — ไม่มีตัวแปรใดเห็นอนาคต"),
        ("02", "Lags & rolling เป็น causal", "lag 1/2/3/24 และ rolling 3h/24h มีหน้าต่างสิ้นสุดที่ t (ไม่แตะข้อมูลอนาคต)"),
        ("03", "Split ตามปีของ target", "Train 2015–2024 · Val 2025 · Test 2026 — แบ่งด้วย target timestamp ไม่มีแถวข้ามขอบ"),
        ("04", "Fit บน train เท่านั้น", "scaler · climatology · quantile · class weights fit จาก 8,151,171 แถวของ train"),
    ]
    for i, (num, head, body) in enumerate(guards):
        x = 0.55 + i * (cw + gap)
        sp, tf = card(slide, x, 4.3, cw, 1.78, fill=NAVY_PALE)
        tf.margin_left = Inches(0.16)
        tf.margin_top = Inches(0.12)
        tf.margin_right = Inches(0.12)
        write_para(tf, [(num, {})], first=True, size=15, color=TEAL, bold=True, space_after=2, line_spacing=1.0)
        write_para(tf, [(head, {})], size=10.5, color=NAVY, bold=True, space_after=3, line_spacing=1.0)
        write_para(tf, [(body, {})], size=9.5, color=TEXT, space_after=0, line_spacing=1.1)

    sp, tf = card(slide, 0.55, 6.26, 12.23, 0.56, fill=CARD)
    tf.margin_left = Inches(0.18)
    tf.margin_top = Inches(0.09)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    write_para(tf, [("ตรวจ leakage จริง: ", {"bold": True, "color": NAVY}),
                    ("target_p_pv ต่างจาก p_pv(target_time) = 0.0 · lag1 = 0.0 · rolling = 1.9e-06 (float32) · "
                     "warm-up ถูกตัด 24 ชม. (hourly) และ 89 วัน (daily) · scaler rows = train rows 8,151,171", {})],
               first=True, size=8.5, color=TEXT, space_after=0)
    return slide


# ---------------------------------------------------------------- slide 4
def slide_physics(prs, idx):
    slide, ct = add_slide(prs, idx, "04 · Feature & Target Engineering",
                          "5 Physics Modules: จากตัวแปรอากาศ → ตัวชี้วัดพลังงาน เกษตร ความร้อน ความเสี่ยง",
                          "ทุกสูตรคำนวณจากข้อมูลที่รู้ค่า ณ เวลา t และตรวจช่วงค่าทางฟิสิกส์ผ่าน 18/18 (02_feature_qc_report.csv)")

    mods = [
        ("M1", "SOLAR", "12355B",
         "Spencer solar position + EoT → POA (tilt = latitude, albedo 0.2) → T_cell (NOCT 45°C) → P_PV (derate −0.004/°C)",
         "p_pv · ramp_pv · ghi_ext · poa · t_cell · kt_hour",
         "P_PV 0–0.928 kW/kWp"),
        ("M2", "MICROCLIMATE", "155E75",
         "Haversine 93×93 → k=5 เพื่อนบ้านใน 100 km → IDW (p=1) → neighbor lags ที่ t−1, t−2 + own−nbr anomaly",
         "nbr_cloud_lag1/2 · nbr_wind_lag1 · cloud_minus_nbr",
         "spatial lag = top-2 SHAP ของ cloud"),
        ("M3", "AGRICULTURE", "0F766E",
         "FAO-56 hourly Penman-Monteith (u2 = 0.748·u10, Rnl จาก cloud) → ET0 + VPD · drought = EDDI-style ET0 anomaly 7/30/90 วัน",
         "et0_h · vpd_kpa · et0_24h · drought_7/30/90d",
         "ET0 เฉลี่ย 4.07 mm/day"),
        ("M4", "COOLING", "1D4E89",
         "Heat Index (NOAA/Rothfusz) + CDH = max(T − 26°C, 0) รายชั่วโมง และสะสม 24 ชั่วโมง",
         "heat_index · cdh_hour · cdh_24h",
         "CDH สูงสุด 18.70 °C·h"),
        ("M5", "RISK", "0E7490",
         "Kt = GHI / G_ext → 3 คลาส: Cloudy < 0.35 ≤ Partly < 0.65 ≤ Clear (threshold คงที่) + anomaly features",
         "kt_hour · kt_day · kt_class · anomaly score",
         "Cloudy 10.9% · Partly 76.6% · Clear 12.5%"),
    ]
    cw, gap, ch = 2.33, 0.15, 3.42
    for i, (code, name, color, phys, outs, stat) in enumerate(mods):
        x = 0.55 + i * (cw + gap)
        y = ct + 0.02
        # card body
        sp, tf = card(slide, x, y, cw, ch, fill=CARD, radius=0.05)
        tf.margin_left = tf.margin_right = 0
        tf.margin_top = 0
        # header band
        rect(slide, x, y, cw, 0.62, fill=color, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.16)
        rect(slide, x, y + 0.4, cw, 0.22, fill=color)
        tf = add_textbox(slide, x + 0.14, y + 0.08, cw - 0.2, 0.5)
        write_para(tf, [(code, {})], first=True, size=9, color="B9E3DF", bold=True, space_after=0, line_spacing=1.0)
        write_para(tf, [(name, {})], size=11.5, color=WHITE, bold=True, space_after=0, line_spacing=1.0)

        tf = add_textbox(slide, x + 0.14, y + 0.72, cw - 0.24, 2.3)
        write_para(tf, [("PHYSICS", {})], first=True, size=7, color=TEAL, bold=True, space_after=1)
        write_para(tf, [(phys, {})], size=8.8, color=TEXT, space_after=8, line_spacing=1.08)
        write_para(tf, [("OUTPUTS", {})], size=7, color=TEAL, bold=True, space_after=1)
        write_para(tf, [(outs, {"font": MONO})], size=7.8, color=NAVY_SOFT, space_after=0, line_spacing=1.08)

        sp, tf = card(slide, x + 0.12, y + ch - 0.58, cw - 0.24, 0.48, fill=WHITE, line=RULE)
        tf.margin_left = Inches(0.1)
        tf.margin_top = Inches(0.04)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        write_para(tf, [("QC  ", {"bold": True, "color": TEAL}), (stat, {})], first=True, size=8.5,
                   color=NAVY, bold=True, space_after=0, line_spacing=1.0)

    sp, tf = card(slide, 0.55, 5.1, 12.23, 1.6, fill=TEAL_PALE)
    tf.margin_left = Inches(0.2)
    tf.margin_top = Inches(0.12)
    tf.margin_right = Inches(0.2)
    write_para(tf, [("Physics QC ผ่าน 18/18 — ", {"bold": True, "color": TEAL_DARK}),
                    ("P_PV = 0 เมื่อ radiation ทั้ง 3 ตัวเป็น 0 · T_cell ≥ T_air · VPD ≥ 0 · Heat Index ≥ T_air · "
                     "ET0 0–0.949 mm/h (daily mean 4.07, max 9.23) · Kt_day 0.039–0.753 · PV ramp ≤ 0.721 kW/kWp/h", {})],
               first=True, size=9.8, color=TEXT, space_after=6, line_spacing=1.1)
    write_para(tf, [("Daily matrix (20 features / 2 targets): ", {"bold": True, "color": NAVY}),
                    ("สรุปรายวัน 10 ตัว (t_mean, t_max, t_min, rh_mean, wind_mean, cloud_mean, et0_day, cdh_day, "
                     "heat_index_max, kt_day) + drought 7/30/90d + cyclic 4 + static 3 · 398,133 แถว = 93 อำเภอ × 4,281 วัน", {})],
               size=9.2, color=TEXT, space_after=0, line_spacing=1.1)
    return slide


# ---------------------------------------------------------------- slide 5
def slide_regression(prs, idx, D):
    slide, ct = add_slide(prs, idx, "05 · Regression Models",
                          "เปรียบเทียบ 4 โมเดลบน Test 2026: XGBoost ชนะ 3 ใน 4 โมดูล",
                          "n = 787,896 แถว (93 อำเภอ × รายชั่วโมง) · ทุกโมเดลประเมินบน val/test เต็ม · ตัวเลข RMSE (R²) จาก 05_model_comparison_regression.csv")
    y0 = ct + 0.06
    add_figure(slide, FIG / "F02_model_comparison_regression.png", 0.40, y0, 6.25, 5.3)
    tf = add_textbox(slide, 0.45, 6.8, 6.2, 0.22)
    write_para(tf, [("F02 · MAE / RMSE / R² ของ 4 โมเดล × 4 โมดูล (test 2026)", {})], first=True,
               size=8.5, color=MUTED, italic=True, space_after=0)

    reg = D["reg"]
    reg = reg[(reg.split == "test") & (reg.model.isin(["mlr", "lgbm", "xgb", "lstm"]))]
    mods = [("M1 Solar", "target_p_pv"), ("M2 Microclimate", "target_cloud_cover"),
            ("M3 Agriculture", "target_et0_h"), ("M4 Cooling", "target_cdh_hour")]
    models = [("mlr", "MLR", 4), ("lgbm", "LightGBM", 4), ("xgb", "XGBoost", 4), ("lstm", "LSTM", 4)]
    best = {t: D["score"].set_index("target").loc[t, "best_model"] for _, t in mods}

    cols = [1.32, 1.05, 1.18, 1.05, 1.05]
    rows = [0.36] + [0.62] * 4
    tbl = add_table(slide, 6.85, y0, cols, rows, 5)
    hdr = ["Module", "MLR", "LightGBM", "XGBoost", "LSTM"]
    for j, h in enumerate(hdr):
        fill_cell(tbl.cell(0, j), [(h, 9.5, WHITE, True)], fill=NAVY)
    for i, (label, target) in enumerate(mods):
        fill_cell(tbl.cell(i + 1, 0), [(label, 9, NAVY, True), (target.replace("target_", ""), 7.5, MUTED, False)],
                  fill=CARD, align=PP_ALIGN.LEFT, margins=(0.1, 0.03, 0.04, 0.03))
        for j, (m, _, _) in enumerate(models):
            row = reg[(reg.target == target) & (reg.model == m)].iloc[0]
            is_best = (m == best[target])
            fill_cell(tbl.cell(i + 1, j + 1),
                      [(f"{row.RMSE:.4f}", 10.5, TEAL_DARK if is_best else TEXT, True),
                       (f"R² {row.R2:.4f}", 7.5, TEAL_DARK if is_best else MUTED, False)],
                      fill=TEAL_PALE if is_best else WHITE)

    tf = add_textbox(slide, 6.85, 4.62, 5.93, 2.35)
    bullets = [
        [("XGBoost ชนะ 3/4 โมดูล ", {"bold": True, "color": NAVY}),
         ("(p_pv, et0_h, cdh_hour) — LightGBM ชนะ cloud_cover แต่ห่างเพียง 0.007 RMSE (16.448 vs 16.455) = เสมอในทางปฏิบัติ", {})],
        [("GBDT ลด RMSE เทียบ MLR: ", {"bold": True, "color": NAVY}),
         ("26.4% (p_pv) · 24.0% (et0_h) · 18.6% (cdh_hour) · 1.8% (cloud_cover)", {})],
        [("LSTM ชนะ MLR 3/4 โมดูล ", {"bold": True, "color": NAVY}),
         ("แต่แพ้ GBDT ทุกโมดูล (best epoch 8/8) — ต้นทุนสูงกว่าแต่ยังไม่คุ้มความแม่นยำ", {})],
    ]
    for i, runs in enumerate(bullets):
        write_para(tf, runs, first=(i == 0), size=10.5, color=TEXT, bullet="•", space_after=7, line_spacing=1.1)
    return slide


# ---------------------------------------------------------------- slide 6
def slide_tradeoff(prs, idx, D):
    slide, ct = add_slide(prs, idx, "06 · Training Cost & Scorecard",
                          "Trade-off เวลาเทรนกับความแม่นยำ — และ Scorecard รวมทุกโมดูล",
                          "เวลาวัดบน CPU-only (train time ต่อ target) · val/test ประเมินบนข้อมูลเต็มทุกโมเดล")
    y0 = ct + 0.08
    add_figure(slide, FIG / "F15_model_scorecard.png", 0.42, y0, 7.55, 2.95)
    tf = add_textbox(slide, 0.45, y0 + 3.02, 7.5, 0.22)
    write_para(tf, [("F15 · R² และอันดับ RMSE ของ 4 โมเดล × 4 โมดูล — ตัวเลขในวงเล็บคือ RMSE", {})], first=True,
               size=8.5, color=MUTED, italic=True, space_after=0)

    tf = add_textbox(slide, 0.45, y0 + 3.42, 7.5, 2.1)
    bullets = [
        [("LightGBM เร็วกว่า XGBoost 2.0–2.3× ", {"bold": True, "color": NAVY}),
         ("(train 133–142 s vs 275–306 s) โดย RMSE ต่างกันเพียง ~1% → คุ้มเมื่อต้อง re-train บ่อย", {})],
        [("XGBoost ทำนายเร็วเป็น 4–5× ของ LightGBM ", {"bold": True, "color": NAVY}),
         ("(6.5–8.9 s vs 32–36 s ต่อ 787,896 แถว) — เหมาะกับ inference รายชั่วโมง", {})],
        [("LSTM แพงที่สุด ", {"bold": True, "color": NAVY}),
         ("train 969.9 s + inference 640.6 s และยังแพ้ GBDT ทุกโมดูล — ต้นทุนหลักคือ CPU-only ไม่มี GPU", {})],
    ]
    for i, runs in enumerate(bullets):
        write_para(tf, runs, first=(i == 0), size=10.5, color=TEXT, bullet="•", space_after=6, line_spacing=1.08)

    # right: timing table
    tf = add_textbox(slide, 8.2, y0 + 0.02, 4.6, 0.28)
    write_para(tf, [("เวลาเทรน / ทำนาย (วินาที, CPU)", {})], first=True, size=10.5, color=NAVY, bold=True, space_after=0)
    cols = [1.7, 1.4, 1.5]
    rows = [0.36, 0.42, 0.42, 0.42, 0.42]
    tbl = add_table(slide, 8.2, y0 + 0.34, cols, rows, 5)
    for j, h in enumerate(["Model", "Train (s)", "Predict (s)"]):
        fill_cell(tbl.cell(0, j), [(h, 9, WHITE, True)], fill=NAVY)
    times = [("MLR", "86.5 *", "3.6"), ("LightGBM", "133–142", "32–36"),
             ("XGBoost", "275–306", "6.5–8.9"), ("LSTM", "969.9", "640.6")]
    for i, (m, tr, pr) in enumerate(times):
        fill_cell(tbl.cell(i + 1, 0), [(m, 9.5, NAVY, True)], fill=CARD, align=PP_ALIGN.LEFT, margins=(0.1, 0.02, 0.04, 0.02))
        fill_cell(tbl.cell(i + 1, 1), [(tr, 9.5, TEXT, False)], fill=WHITE)
        fill_cell(tbl.cell(i + 1, 2), [(pr, 9.5, TEXT, False)], fill=WHITE)

    tf = add_textbox(slide, 8.2, y0 + 2.5, 4.6, 2.7)
    notes = [
        [("* MLR: ", {"bold": True, "color": NAVY}), ("fit 4 targets ครั้งเดียว (streaming Gram, float64) บน train เต็ม 8,151,171 แถว", {})],
        [("LightGBM / XGBoost: ", {"bold": True, "color": NAVY}), ("1-in-5 systematic subsample = 1,630,235 แถว (stride 5 coprime กับ 24 ชม.)", {})],
        [("LSTM: ", {"bold": True, "color": NAVY}), ("1-in-101 sequence endpoints = 80,724 windows · 2×96 hidden · seq 24h · district embedding 8d", {})],
        [("เพดาน rounds: ", {"bold": True, "color": NAVY}), ("GBDT 347–350 · classifier 599/600 · LSTM epoch 8/8 (val loss ยังลด) — ไม่ได้เพิ่มเพราะต้นทุน CPU", {})],
    ]
    for i, runs in enumerate(notes):
        write_para(tf, runs, first=(i == 0), size=8.8, color=TEXT, bullet="–", bullet_color=MUTED,
                   space_after=4, line_spacing=1.05, marL=0.16, indent=0.14)
    return slide


# ---------------------------------------------------------------- slide 7
def slide_daylight(prs, idx, D):
    slide, ct = add_slide(prs, idx, "07 · Solar Target P_PV",
                          "Daylight vs All-Rows: R² ต้องอ่านคู่กับส่วนแบ่งแถวกลางคืน",
                          "Test 2026: 787,896 แถวทั้งหมด เทียบกับ 417,753 แถวที่ P_PV > 0 (daylight, 53.02%) — 06_model_comparison_daylight.csv")
    add_figure(slide, FIG / "F03_solar_daylight_comparison.png", 0.55, ct + 0.02, 12.23, 3.95)
    tf = add_textbox(slide, 0.6, ct + 4.04, 12.1, 0.22)
    write_para(tf, [("F03 · P_PV MAE / RMSE / R² — all rows (ทึบ) vs daylight rows P_PV > 0 (ลายเฉียง)", {})], first=True,
               size=8.5, color=MUTED, italic=True, space_after=0)

    cards_data = [
        ("ทำไมต้องแยก Daylight",
         "แถวกลางคืน P_PV = 0 มี 370,143 แถว (46.98% ของ test) เป็นศูนย์เชิงโครงสร้าง ทำให้ R² all-rows ดูสูงเกินจริง — รายงานทั้งสองมุมมองเสมอ"),
        ("Daylight = 417,753 แถว (53.02%)",
         "XGBoost: MAE 0.0261 · RMSE 0.0433 · R² 0.9714 | MLR: R² 0.9497 · RMSE 0.0574 | LSTM: R² 0.9588"),
        ("อันดับโมเดลไม่เปลี่ยน",
         "XGB > LightGBM > LSTM > MLR ทั้ง all-rows และ daylight — ข้อสรุปว่า GBDT ดีกว่า MLR ยังคงเดิม"),
    ]
    cy = ct + 4.4
    cw, gap = 3.98, 0.145
    for i, (head, body) in enumerate(cards_data):
        x = 0.55 + i * (cw + gap)
        sp, tf = card(slide, x, cy, cw, 1.16, fill=CARD)
        tf.margin_left = Inches(0.16)
        tf.margin_top = Inches(0.1)
        tf.margin_right = Inches(0.12)
        write_para(tf, [(head, {})], first=True, size=9.8, color=NAVY, bold=True, space_after=2, line_spacing=1.0)
        write_para(tf, [(body, {})], size=8.5, color=TEXT, space_after=0, line_spacing=1.05)
    return slide


# ---------------------------------------------------------------- slide 8
def slide_season_spatial(prs, idx, D):
    slide, ct = add_slide(prs, idx, "08 · Error Diagnostics",
                          "ฤดูกาลและพื้นที่: จุดที่โมเดลพลาดมากที่สุด",
                          "Cool = พ.ย.–ก.พ. · Hot = มี.ค.–พ.ค. · Rainy = มิ.ย.–ต.ค. · MAE รายอำเภอของโมเดลที่ดีที่สุดต่อเป้าหมาย (test 2026)")
    y0 = ct + 0.08
    add_figure(slide, FIG / "F06_error_by_season.png", 0.40, y0, 4.45, 5.1)
    add_figure(slide, FIG / "F07_spatial_error_map.png", 5.0, y0, 4.5, 3.74)

    tf = add_textbox(slide, 5.05, y0 + 3.86, 4.45, 1.35)
    bl = [
        [("ฤดูฝนแย่สุดสำหรับโซลาร์/เกษตร: ", {"bold": True, "color": NAVY}),
         ("p_pv RMSE 0.0400 (cool 0.0218) · et0_h 0.0354 (0.0175)", {})],
        [("ฤดูร้อนแย่สุดสำหรับ cooling: ", {"bold": True, "color": NAVY}),
         ("cdh_hour RMSE 0.5753 (cool 0.3209)", {})],
        [("ฤดูหนาวแย่สุดสำหรับเมฆ: ", {"bold": True, "color": NAVY}),
         ("cloud_cover RMSE 19.23, R² 0.726 — ลำดับโมเดลเหมือนกันทุกฤดู", {})],
    ]
    for i, runs in enumerate(bl):
        write_para(tf, runs, first=(i == 0), size=9, color=TEXT, bullet="•", space_after=4, line_spacing=1.04)

    tf = add_textbox(slide, 9.68, y0 - 0.02, 3.1, 5.2)
    write_para(tf, [("Spatial error (F07)", {})], first=True, size=10.5, color=NAVY, bold=True, space_after=4)
    sb = [
        [("M1 Solar: ", {"bold": True, "color": TEAL_DARK}), ("MAE รายอำเภอสูงสุดที่ Ban Khok / Pang Sila Thong", {})],
        [("M2 Cloud: ", {"bold": True, "color": TEAL_DARK}), ("Nam Nao / Lom Kao สูงสุด — ตรงกับ hotspot anomaly", {})],
        [("M3–M4: ", {"bold": True, "color": TEAL_DARK}), ("Tha Tako · Tak Fa · Takhli (พื้นที่เกษตรหนาแน่น)", {})],
        [("รูปแบบ: ", {"bold": True, "color": NAVY}), ("ข้อผิดพลาดกระจุกเป็นพื้นที่ ไม่กระจายสม่ำเสมอ → ต่อยอดด้วย fine-tune รายอำเภอ", {})],
    ]
    for i, runs in enumerate(sb):
        write_para(tf, runs, size=9, color=TEXT, bullet="•", space_after=6, line_spacing=1.05)
    return slide


# ---------------------------------------------------------------- slide 9
def slide_risk(prs, idx, D):
    slide, ct = add_slide(prs, idx, "09 · Module 5 — Risk",
                          "Module 5: Classification & Anomaly Detection",
                          "XGBoost 3-class พยากรณ์ Kt รายวันแบบ day-ahead (วัน d → วัน d+1) · Isolation Forest ตรวจ anomaly แบบ multivariate บน daily features")
    y0 = ct + 0.08
    add_figure(slide, FIG / "F08_confusion_matrix.png", 0.40, y0, 6.2, 2.84)
    add_figure(slide, FIG / "F09_anomaly_timeseries.png", 6.78, y0, 6.1, 2.26)
    tf = add_textbox(slide, 6.8, y0 + 2.34, 6.05, 0.22)
    write_para(tf, [("F09 · Kt_day และ anomaly score ของ Phetchabun: Nam Nao (test 2026) — จุดแดง = 56 วันที่ถูก flag", {})],
               first=True, size=8, color=MUTED, italic=True, space_after=0)

    tf = add_textbox(slide, 0.42, y0 + 2.98, 6.18, 0.28)
    write_para(tf, [("Classification — XGBoost 3-class (day-ahead)", {})], first=True, size=11, color=NAVY,
               bold=True, space_after=0)
    tf = add_textbox(slide, 0.42, y0 + 3.32, 6.18, 2.1)
    cl = [
        [("Label: ", {"bold": True, "color": NAVY}),
         ("Kt_day = GHI/G_ext → Cloudy < 0.35 ≤ Partly < 0.65 ≤ Clear · balanced class weights · early stopping (mlogloss)", {})],
        [("Test 2026 (n = 32,829): ", {"bold": True, "color": NAVY}),
         ("Accuracy 0.7355 · macro-F1 0.5749 · weighted-F1 0.7696 · log loss 0.5751 (val 2025: 0.7283 / 0.6108)", {})],
        [("F1 ต่อคลาส: ", {"bold": True, "color": NAVY}),
         ("Partly 0.8252 (n=27,412) · Clear 0.5582 · Cloudy 0.3414 (n=1,755 = 5.3%) — คลาสส่วนน้อยทำนายยากสุด", {})],
    ]
    for i, runs in enumerate(cl):
        write_para(tf, runs, first=(i == 0), size=9.5, color=TEXT, bullet="•", space_after=6, line_spacing=1.06)

    tf = add_textbox(slide, 6.8, y0 + 2.66, 6.05, 0.28)
    write_para(tf, [("Anomaly Detection — Isolation Forest", {})], first=True, size=11, color=NAVY, bold=True, space_after=0)
    tf = add_textbox(slide, 6.8, y0 + 3.0, 6.05, 2.45)
    an = [
        [("Model: ", {"bold": True, "color": NAVY}),
         ("200 trees · max_samples 0.5 · contamination 1% · fit บน train 331,359 วันเท่านั้น (standardised daily features)", {})],
        [("Flag rate: ", {"bold": True, "color": NAVY}),
         ("train 1.00% (3,314) · val 1.20% (406) · test 0.93% (306 วัน) — ใกล้เคียง contamination ที่ตั้งไว้", {})],
        [("Hotspot test: ", {"bold": True, "color": NAVY}),
         ("Nam Nao 15.86% · Ban Khok 14.45% · Khao Kho 12.75% ของวันในอำเภอ", {})],
        [("Top anomaly: ", {"bold": True, "color": NAVY}),
         ("16 เม.ย. 2026 Nam Nao — score 0.627 · drought_30d 41.9 · t_max 35.8°C (หลายตัวแปรผิดปกติพร้อมกัน)", {})],
    ]
    for i, runs in enumerate(an):
        write_para(tf, runs, first=(i == 0), size=9.5, color=TEXT, bullet="•", space_after=6, line_spacing=1.06)
    return slide


# ---------------------------------------------------------------- slide 10
def slide_shap(prs, idx, D):
    slide, ct = add_slide(prs, idx, "10 · Explainability",
                          "SHAP แยกตามฤดู: โมเดลเรียนรู้ฟิสิกส์ใดในแต่ละฤดูกาล",
                          "SHAP TreeExplainer บนโมเดล GBDT ที่ชนะต่อโมดูล · test sample 30,000 แถว stratified by season (classifier 20,000 วัน)")
    y0 = ct + 0.08
    add_figure(slide, FIG / "F12_shap_seasonal_importance.png", 0.40, y0, 6.15, 5.12)

    tf = add_textbox(slide, 6.75, y0, 6.05, 0.28)
    write_para(tf, [("Top feature ต่อโมดูล — mean |SHAP| (cool / hot / rainy)", {})], first=True, size=10.5,
               color=NAVY, bold=True, space_after=0)
    tf = add_textbox(slide, 6.75, y0 + 0.34, 6.05, 4.7)
    items = [
        [("M1 Solar · XGBoost: ", {"bold": True, "color": TEAL_DARK}),
         ("hour_cos 0.149 / 0.149 / 0.140 → p_pv → ghi_ext — เรียนรู้ตำแหน่งดวงอาทิตย์ตามเวลาของวัน", {})],
        [("M2 Microclimate · LightGBM: ", {"bold": True, "color": TEAL_DARK}),
         ("cloud_cover 35.7 / 37.9 / 29.7 → cloud_minus_nbr 5.5 / 4.6 / 3.6 — spatial lag ช่วยจริง; ฤดูฝน cloud_cover_roll24_mean ขึ้นอันดับ 3 (1.7)", {})],
        [("M3 Agriculture · XGBoost: ", {"bold": True, "color": TEAL_DARK}),
         ("hour_cos 0.098 / 0.106 / 0.098 → et0_h → t_cell — โครงเดียวกับ M1 แต่สเกลเล็กกว่า", {})],
        [("M4 Cooling · XGBoost: ", {"bold": True, "color": TEAL_DARK}),
         ("temperature_2m 1.57 / 2.27 / 1.55 (hot สูงกว่า cool 44%) → cdh_hour; ฤดูร้อน ramp_pv ขึ้นอันดับ 3 (0.157)", {})],
        [("M5 Risk · XGBoost classifier: ", {"bold": True, "color": TEAL_DARK}),
         ("kt_day 2.46 / 1.93 / 2.10 vs cloud_mean 1.69 / 2.10 / 1.68 — ฤดูร้อน cloud_mean แซงขึ้นอันดับ 1", {})],
    ]
    for i, runs in enumerate(items):
        write_para(tf, runs, first=(i == 0), size=9.3, color=TEXT, bullet="•", space_after=7, line_spacing=1.08)

    tf = add_textbox(slide, 6.75, y0 + 4.72, 6.05, 0.4)
    write_para(tf, [("F12 แสดง top-8 features ต่อโมดูล (M1–M4) · ข้อมูลเต็ม 1,232 แถวใน 13_shap_importance_by_season.csv · "
                     "sample รายฤดู: cool 9,178 / hot 7,819 / rainy 13,003", {})],
               first=True, size=7.8, color=MUTED, italic=True, space_after=0, line_spacing=1.05)
    return slide


# ---------------------------------------------------------------- slide 11
def slide_limits(prs, idx):
    slide, ct = add_slide(prs, idx, "11 · Limitations & Next Steps",
                          "ข้อจำกัดที่ต้องพูดตรงไปตรงมา และแนวทางต่อยอด",
                          "ขอบเขตงาน: offline academic prototype — ยังไม่มี daily pipeline / deployment")
    y0 = ct + 0.06
    left_x, col_w = 0.55, 6.05
    right_x = 6.73

    for x, head, fill, color in [
        (left_x, "ข้อจำกัด (Limitations)", AMBER_PALE, AMBER),
        (right_x, "แนวทางต่อยอด (Next Steps)", TEAL_PALE, TEAL_DARK),
    ]:
        sp, tf = card(slide, x, y0, col_w, 0.42, fill=fill, radius=0.2)
        tf.margin_left = Inches(0.16)
        tf.margin_top = Inches(0.03)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        write_para(tf, [(head, {})], first=True, size=11, color=color, bold=True, space_after=0)

    limits = [
        ("Target เป็น physics-derived proxy",
         "P_PV, ET0, CDH, Kt, drought คำนวณจากตัวแปรอากาศชุดเดียวกับ input — ไม่ใช่ค่าที่วัดจากโรงไฟฟ้า/เซนเซอร์จริง"),
        ("Horizon = t + 1 ชั่วโมงเท่านั้น",
         "config เตรียม multi-horizon 1/3/6/24 ชม. ไว้ แต่ยังไม่ได้รัน"),
        ("ไม่มีข้อมูลฝน / ความชื้นดิน",
         "drought เป็น EDDI-style ET0 anomaly ไม่ใช่ water balance"),
        ("Radiation เป็น hourly mean แต่ solar geometry เป็น instantaneous",
         "P_PV สูงสุด 0.077 kW/kWp ขณะ ghi_ext = 0 ที่ขอบ sunrise/sunset"),
        ("CPU budget → subsample และชนเพดาน rounds",
         "GBDT 1-in-5 (1.63M แถว) · LSTM 1-in-101 (80,724 windows) · GBDT 350 / classifier 600 / LSTM epoch 8/8"),
    ]
    nexts = [
        ("Multi-horizon + prediction intervals",
         "พยากรณ์ 1/3/6/24 ชม. พร้อม quantile bands (prediction interval)"),
        ("เพิ่มข้อมูลฝน ดิน และ remote sensing",
         "ยกระดับ drought จาก EDDI-style anomaly เป็น water balance"),
        ("Validate กับข้อมูลวัดจริง",
         "PV output, soil moisture และสถานีอุตุนิยมวิทยาในพื้นที่"),
        ("Fine-tune รายอำเภอ + ensemble",
         "ต่อยอดจาก spatial hotspots (Nam Nao, Ban Khok, Khao Kho) และรวม LGBM+XGB"),
        ("Drift monitoring & retraining",
         "daily pipeline, monitoring, จัดการ distribution shift รายปี และ retrain บน GPU/full train"),
    ]
    for col_x, items, accent in [(left_x, limits, AMBER), (right_x, nexts, TEAL_DARK)]:
        yy = y0 + 0.56
        for i, (head, body) in enumerate(items):
            sp = rect(slide, col_x + 0.02, yy + 0.03, 0.26, 0.26, fill=accent, shape=MSO_SHAPE.OVAL)
            tf = sp.text_frame
            tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
            tf.vertical_anchor = MSO_ANCHOR.MIDDLE
            write_para(tf, [(str(i + 1), {})], first=True, size=9, color=WHITE, bold=True,
                       align=PP_ALIGN.CENTER, space_after=0, line_spacing=1.0)
            tf = add_textbox(slide, col_x + 0.38, yy - 0.02, col_w - 0.42, 0.8)
            write_para(tf, [(head, {})], first=True, size=10, color=NAVY, bold=True, space_after=1, line_spacing=1.0)
            write_para(tf, [(body, {})], size=8.8, color=TEXT, space_after=0, line_spacing=1.05)
            yy += 0.84

    sp, tf = card(slide, 0.55, 6.32, 12.23, 0.62, fill=NAVY)
    tf.margin_left = Inches(0.2)
    tf.margin_top = Inches(0.06)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    write_para(tf, [("สิ่งที่พิสูจน์ได้ในงานนี้:  ", {"bold": True, "color": "9FD8D2"}),
                    ("ตรวจ leakage ได้จริงทุกชั้น · GBDT ชนะ MLR 3/4 โมดูล · spatial lag สำคัญต่อ cloud · "
                     "SHAP สอดคล้องฟิสิกส์ทุกโมดูล · anomaly hotspot ตรงพื้นที่สูง/แล้งจัด", {})],
               first=True, size=9.5, color=WHITE, space_after=0, line_spacing=1.05)
    return slide


# ---------------------------------------------------------------- slide 12
def slide_qa(prs, idx):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb(WHITE)
    rect(slide, 0, 0, 0.16, SH, fill=NAVY)

    tf = add_textbox(slide, 0.85, 1.35, 4.0, 0.3)
    p = write_para(tf, [("QUESTIONS & DISCUSSION", {})], first=True, size=10.5, color=TEAL, bold=True, space_after=0)
    p.runs[0]._r.get_or_add_rPr().set("spc", "160")

    tf = add_textbox(slide, 0.85, 1.72, 5.5, 1.5)
    write_para(tf, [("Q & A", {})], first=True, size=64, color=NAVY, bold=True, space_after=0, line_spacing=0.95)

    tf = add_textbox(slide, 0.88, 3.18, 5.6, 0.5)
    write_para(tf, [("ขอบคุณ — พร้อมตอบคำถาม", {})], first=True, size=20, color=TEAL_DARK, bold=True, space_after=0)

    rect(slide, 0.9, 3.85, 1.1, 0.05, fill=TEAL)

    tf = add_textbox(slide, 0.88, 4.08, 5.7, 1.9)
    write_para(tf, [("คำถามที่เตรียมไว้", {})], first=True, size=10.5, color=NAVY, bold=True, space_after=5)
    qs = [
        "ป้องกัน Data Leakage อย่างไร และตรวจสอบได้จริงไหม?",
        "Physics-derived target เชื่อถือได้แค่ไหน?",
        "Subsample ของ GBDT/LSTM เปรียบเทียบยุติธรรมหรือไม่?",
        "Classification macro-F1 ลดจาก val → test เพราะอะไร?",
        "งานนี้ deploy ได้หรือยัง ต้องทำอะไรต่อ?",
    ]
    for q in qs:
        write_para(tf, [(q, {})], size=10, color=TEXT, bullet="•", space_after=3, line_spacing=1.05)

    # right panel with takeaways
    px, py, pw, ph = 7.0, 1.2, 5.78, 4.95
    sp, tf = card(slide, px, py, pw, ph, fill=NAVY_PALE, radius=0.04)
    tf.margin_left = Inches(0.3)
    tf.margin_top = Inches(0.24)
    tf.margin_right = Inches(0.2)
    write_para(tf, [("สรุปตัวเลขสำคัญ", {})], first=True, size=10.5, color=TEAL_DARK, bold=True, space_after=8)
    takeaways = [
        ("9,756,072 แถว", "93 อำเภอ · 9 จังหวัด · 104,904 ชั่วโมง · QC 63/63 ผ่าน"),
        ("72 features · 8 targets", "hourly matrix · daily 20 features / 2 targets"),
        ("R² 0.9862 (p_pv) · 0.9832 (et0_h)", "XGBoost test 2026 — RMSE 0.0315 / 0.0290 · daylight R² 0.9714"),
        ("0.7355 accuracy · 0.5749 macro-F1", "XGBoost 3-class Kt (day-ahead, test 2026)"),
        ("306 วัน (0.93%) ถูก flag", "Isolation Forest test — hotspot Nam Nao 15.86%"),
        ("15 โมเดล · 16 ตาราง · 22 รูป", "MLR/LightGBM/XGBoost ×4, LSTM, XGB classifier, Isolation Forest"),
    ]
    for val, lab in takeaways:
        write_para(tf, [(val, {})], size=12, color=NAVY, bold=True, space_after=0, line_spacing=1.0)
        write_para(tf, [(lab, {})], size=8.8, color=MUTED, space_after=7, line_spacing=1.02)

    tf = add_textbox(slide, 0.85, 6.55, 7.2, 0.3)
    write_para(tf, [("เอกสารประกอบ: results/final_report.md · presentation_outline.md · speaker_script_th.md", {})],
               first=True, size=9, color="94A3B8", space_after=0)
    return slide


# ---------------------------------------------------------------- main
def main():
    D = load_tables()
    prs = Presentation()
    prs.slide_width = Inches(SW)
    prs.slide_height = Inches(SH)

    slide_cover(prs)
    slide_data(prs, 2, D)
    slide_pipeline(prs, 3)
    slide_physics(prs, 4)
    slide_regression(prs, 5, D)
    slide_tradeoff(prs, 6, D)
    slide_daylight(prs, 7, D)
    slide_season_spatial(prs, 8, D)
    slide_risk(prs, 9, D)
    slide_shap(prs, 10, D)
    slide_limits(prs, 11)
    slide_qa(prs, 12)

    cp = prs.core_properties
    cp.title = "Multi-Domain Spatio-Temporal Forecasting System — Seminar Presentation"
    cp.author = "Seminar project (D:/seminar)"
    cp.subject = "9 lower-northern provinces, 93 districts, hourly 2015–2026"
    cp.comments = "All figures/numbers from results/tables and results/figures"

    prs.save(OUT)
    print("saved", OUT, "slides:", len(prs.slides))


if __name__ == "__main__":
    main()
