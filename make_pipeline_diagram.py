#!/usr/bin/env python3
"""สร้างแผนภาพ Pipeline ของโปรเจกต์เป็นไฟล์ PNG ขนาด 16:9 ความละเอียด 300 dpi
สำหรับใส่ในสไลด์พรีเซนต์ -> results/pipeline_diagram.png

แผนภาพแสดง 6 ขั้นตอน:
  GitHub Actions Triggers -> Data Sources (read-only) -> Preprocessing & Temporal Split
  -> Model Training & Evaluation (Full-set + Daytime-only) -> Output Artifacts (results/)
  -> Auto Commit & Push ไปยัง branch exp/model-comparison (แยกจาก main)

รัน:  python make_pipeline_diagram.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parent
OUT_PATH = ROOT / "results" / "pipeline_diagram.png"

FIG_W, FIG_H, DPI = 16.0, 9.0, 300

SANS = "DejaVu Sans"
MONO = "DejaVu Sans Mono"

# --------------------------------------------------------------------------- #
# สี (theme สว่างสะอาด สำหรับสไลด์)
# --------------------------------------------------------------------------- #
BG = "#F4F6FB"
INK = "#0F172A"
MUTED = "#5B6B82"
EDGE = "#E2E8F0"
SUBTLE = "#F1F5F9"
SHADOW = "#CFD8E6"

TRIGGER = "#4F46E5"  # indigo
DATA = "#2563EB"  # blue
PREP = "#7C3AED"  # violet
TRAIN = "#0D9488"  # teal
ARTIFACT = "#D97706"  # amber
COMMIT = "#DB2777"  # pink
SPLIT_TRAIN = "#2563EB"
SPLIT_VAL = "#D97706"
SPLIT_TEST = "#059669"

ARROW = "#475569"


def mix(color: str, target: str, t: float) -> tuple[float, float, float]:
    """ผสมสี: t=0 -> color, t=1 -> target"""
    c = np.asarray(to_rgb(color))
    tgt = np.asarray(to_rgb(target))
    return tuple(float(v) for v in c * (1.0 - t) + tgt * t)


def light(color: str, t: float = 0.9) -> tuple[float, float, float]:
    return mix(color, "#FFFFFF", t)


def dark(color: str, t: float = 0.3) -> tuple[float, float, float]:
    return mix(color, "#000000", t)


# --------------------------------------------------------------------------- #
# Primitive helpers (พิกัด=data units โดย 1 unit = 1 นิ้ว)
# --------------------------------------------------------------------------- #
def T(
    ax,
    x,
    y,
    s,
    size=9.0,
    color=INK,
    weight="normal",
    family=SANS,
    ha="left",
    va="center",
    z=6,
    linespacing=1.1,
    style="normal",
    rotation=0,
):
    return ax.text(
        x,
        y,
        s,
        fontsize=size,
        color=color,
        fontweight=weight,
        fontfamily=family,
        ha=ha,
        va=va,
        zorder=z,
        linespacing=linespacing,
        fontstyle=style,
        rotation=rotation,
    )


def rbox(ax, x, y, w, h, *, face, edge="none", lw=1.0, r=0.09, z=3, ls="-"):
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=face,
        edgecolor=edge,
        linewidth=lw,
        linestyle=ls,
        zorder=z,
    )
    ax.add_patch(p)
    return p


def shadow_card(ax, x, y, w, h, r=0.14):
    ax.add_patch(
        FancyBboxPatch(
            (x + 0.03, y - 0.05),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={r}",
            linewidth=0,
            facecolor=SHADOW,
            alpha=0.55,
            zorder=1,
        )
    )


def draw_card(ax, x, y, w, h, accent, r=0.14):
    """การ์ดสีขาวมุมโค้ง + แถบสี accent ด้านบน"""
    shadow_card(ax, x, y, w, h, r)
    body = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        linewidth=1.0,
        edgecolor=EDGE,
        facecolor="white",
        zorder=2,
    )
    ax.add_patch(body)
    band = Rectangle((x, y + h - 0.13), w, 0.13, facecolor=accent, edgecolor="none", zorder=3)
    band.set_clip_path(body)
    ax.add_patch(band)
    return body


def pill(
    ax,
    x,
    y,
    text,
    *,
    size=8.0,
    fg="white",
    bg=TRIGGER,
    edge=None,
    mono=False,
    h=0.26,
    pad_x=0.13,
    align="left",
    weight="bold",
    z=5,
):
    """ป้ายมุมโค้ง (pill) คำนวณความกว้างจากจำนวนตัวอักษรโดยประมาณ"""
    char_w = (0.0084 if mono else 0.0077) * size
    w = len(text) * char_w + 2 * pad_x
    if align == "right":
        x = x - w
    rbox(
        ax,
        x,
        y - h / 2,
        w,
        h,
        face=bg,
        edge=edge if edge else "none",
        lw=1.0 if edge else 0.0,
        r=h / 2,
        z=z,
    )
    T(
        ax,
        x + w / 2,
        y - 0.004,
        text,
        size=size,
        color=fg,
        weight=weight,
        family=MONO if mono else SANS,
        ha="center",
        z=z + 1,
    )
    return x, w


def draw_header(ax, x, y, w, h, accent, num, title, *, tag=None, tag_fg=None, tag_bg=None):
    """หัวการ์ด: วงกลมหมายเลข + ชื่อขั้นตอน (+ ป้ายกำกับ optional) คืนค่า content_top"""
    two_lines = isinstance(title, (list, tuple))
    cy = y + h - (0.44 if two_lines else 0.47)
    text = "\n".join(title) if two_lines else title
    T(ax, x + 0.62, cy - 0.01, text, size=11.6, weight="bold", color=INK, linespacing=1.06)

    ax.add_patch(Circle((x + 0.35, cy), 0.135, facecolor=accent, edgecolor="none", zorder=5))
    T(ax, x + 0.35, cy - 0.006, str(num), size=9.6, weight="bold", color="white", ha="center")

    if tag:
        pill(
            ax,
            x + w - 0.14,
            cy,
            tag,
            size=7.4,
            fg=tag_fg or accent,
            bg=tag_bg or light(accent, 0.88),
            h=0.245,
            pad_x=0.11,
            align="right",
        )
    return y + h - (1.04 if two_lines else 0.82)


def arrow(ax, p1, p2, color=ARROW, lw=2.3, ms=20, ls="-", style="-|>", z=7, rad=0.0, alpha=1.0):
    ax.add_patch(
        FancyArrowPatch(
            p1,
            p2,
            arrowstyle=style,
            mutation_scale=ms,
            linewidth=lw,
            linestyle=ls,
            color=color,
            alpha=alpha,
            shrinkA=0,
            shrinkB=0,
            connectionstyle=f"arc3,rad={rad}",
            zorder=z,
            capstyle="round",
            joinstyle="round",
        )
    )


def stack_arrow(ax, x_right, x_left_next, yy):
    arrow(ax, (x_right + 0.05, yy), (x_left_next - 0.05, yy), lw=2.4, ms=21)


# --------------------------------------------------------------------------- #
# การ์ดทั้ง 6 ส่วน
# --------------------------------------------------------------------------- #
def card_triggers(ax, x, y, w, h, accent):
    shadow_card(ax, x, y, w, h, r=0.14)
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.14",
            facecolor=accent,
            edgecolor="none",
            linewidth=0,
            zorder=2,
        )
    )
    T(ax, x + 0.24, y + h - 0.34, "GitHub Actions Triggers", size=12.0, weight="bold", color="white")
    T(
        ax,
        x + w - 0.22,
        y + h - 0.35,
        ".github/workflows/",
        size=7.8,
        family=MONO,
        color="#C7D2FE",
        ha="right",
    )

    py = y + h - 0.74
    _, w1 = pill(
        ax, x + 0.24, py, "Schedule · cron 00:20 UTC", size=8.0, fg=TRIGGER, bg="white", h=0.29, pad_x=0.12
    )
    pill(
        ax,
        x + 0.24 + w1 + 0.10,
        py,
        "workflow_dispatch · manual",
        size=8.0,
        fg=TRIGGER,
        bg="white",
        h=0.29,
        pad_x=0.12,
    )
    T(
        ax,
        x + 0.25,
        y + 0.19,
        "Refreshes data/ from Open-Meteo, then runs compare_models.py",
        size=7.8,
        color="#E0E7FF",
    )


def card_data(ax, x, y, w, h, accent, num):
    draw_card(ax, x, y, w, h, accent)
    ct = draw_header(
        ax, x, y, w, h, accent, num, "Data Sources", tag="READ-ONLY", tag_fg=dark(accent, 0.2), tag_bg=light(accent, 0.88)
    )
    bx, bw = x + 0.14, w - 0.28
    tx = bx + 0.12
    items = [
        (
            "historical_2015_2025.parquet",
            "8,968,176 rows · 2015–2025",
            "9 provinces · 93 districts · 96,432 h",
        ),
        (
            "historical_2026_present.parquet",
            "787,896 rows · 1 Jan – 19 Dec 2026",
            "8,472 hours · 93 districts · Test Set",
        ),
        ("locations.csv", "93 districts · 7 columns", "province, district, lat, lon, elevation"),
    ]
    cy = ct
    for fname, l1, l2 in items:
        bh = 1.12
        rbox(ax, bx, cy - bh, bw, bh, face=light(accent, 0.93), edge=light(accent, 0.80))
        T(ax, tx, cy - 0.27, fname, size=8.5, weight="bold", family=MONO, color=dark(accent, 0.35))
        T(ax, tx, cy - 0.59, l1, size=8.7, color=INK)
        T(ax, tx, cy - 0.87, l2, size=8.0, color=MUTED)
        cy -= bh + 0.11

    nh = 0.80
    ny = cy - 0.18
    rbox(ax, bx, ny - nh, bw, nh, face="white", edge=light(accent, 0.70), lw=1.1)
    T(ax, tx, ny - 0.26, "0 missing values · full panel", size=8.6, weight="bold", color=dark(accent, 0.25))
    T(ax, tx, ny - 0.52, "Pipeline never writes to data/", size=8.1, color=MUTED)


def card_prep(ax, x, y, w, h, accent, num):
    draw_card(ax, x, y, w, h, accent)
    ct = draw_header(ax, x, y, w, h, accent, num, ["Preprocessing &", "Temporal Split"])
    bx, bw = x + 0.14, w - 0.28
    tx = bx + 0.12

    cy = ct
    lead_h = 0.58
    rbox(ax, bx, cy - lead_h, bw, lead_h, face=light(accent, 0.92), edge=light(accent, 0.78))
    T(ax, tx, cy - 0.21, "Concatenate 2 Parquet files", size=8.9, weight="bold", color=dark(accent, 0.35))
    T(ax, tx, cy - 0.43, "9,756,072 hourly rows · no shuffle", size=8.1, color=MUTED)
    cy -= lead_h + 0.10

    fh = 1.16
    rbox(ax, bx, cy - fh, bw, fh, face=SUBTLE, edge=EDGE)
    T(ax, tx, cy - 0.22, "13 shared features", size=8.7, weight="bold", color=INK)
    T(ax, tx, cy - 0.47, "time: hour, month, hour/doy sin-cos", size=7.9, color=INK)
    T(ax, tx, cy - 0.69, "weather: temp, humidity, wind, cloud", size=7.9, color=INK)
    T(ax, tx, cy - 0.91, "location: lat, lon, elevation", size=7.9, color=INK)
    cy -= fh + 0.10

    lh = 0.62
    rbox(ax, bx, cy - lh, bw, lh, face="#FEF2F2", edge="#FECACA")
    T(ax, tx, cy - 0.22, "Excluded — data leakage", size=8.3, weight="bold", color="#B91C1C")
    T(ax, tx, cy - 0.44, "DNI + diffuse (target components)", size=7.9, color="#B91C1C")
    cy -= lh + 0.14

    T(ax, tx, cy - 0.08, "Temporal split (no shuffle)", size=8.7, weight="bold", color=INK)
    cy -= 0.22

    rows = [
        ("TRAIN · 2015–2024", "8,153,496 rows · 83.6% · training", SPLIT_TRAIN),
        ("VALIDATION · 2025", "814,680 rows · 8.4% · early stopping", SPLIT_VAL),
        ("TEST · 2026 (1 Jan – 19 Dec)", "787,896 rows · 8.1% · held out", SPLIT_TEST),
    ]
    rh, rgap = 0.58, 0.07
    for label, sub, col in rows:
        rbox(ax, bx, cy - rh, bw, rh, face=light(col, 0.92), edge=light(col, 0.78))
        rbox(ax, bx + 0.09, cy - rh + 0.13, 0.055, rh - 0.26, face=col, r=0.027, z=4)
        T(ax, bx + 0.23, cy - 0.19, label, size=8.7, weight="bold", color=dark(col, 0.30))
        T(ax, bx + 0.23, cy - 0.41, sub, size=7.9, color=dark(col, 0.10))
        cy -= rh + rgap


def card_train(ax, x, y, w, h, accent, num):
    draw_card(ax, x, y, w, h, accent)
    ct = draw_header(ax, x, y, w, h, accent, num, ["Model Training &", "Evaluation"])
    bx, bw = x + 0.14, w - 0.28
    tx = bx + 0.12

    T(ax, tx, ct - 0.09, "Same 13 features · same seed 42", size=7.9, color=MUTED)
    T(ax, tx, ct - 0.28, "Early stopping uses Validation 2025", size=7.9, color=MUTED)
    cy = ct - 0.46

    models = [
        ("Multiple Linear Regression", "Baseline · ordinary least squares", "#8A94A6"),
        ("LightGBM Regressor", "GBDT · 127 leaves · lr 0.05", "#2F6FDB"),
        ("XGBoost Regressor", "GBDT hist · depth 8 · eta 0.05", "#E07B39"),
    ]
    mh, mgap = 0.62, 0.08
    for name, sub, col in models:
        rbox(ax, bx, cy - mh, bw, mh, face=light(col, 0.94), edge=light(col, 0.78))
        ax.add_patch(Circle((bx + 0.19, cy - 0.31), 0.055, facecolor=col, edgecolor="none", zorder=4))
        T(ax, bx + 0.33, cy - 0.21, name, size=8.8, weight="bold", color=INK)
        T(ax, bx + 0.33, cy - 0.43, sub, size=7.9, color=MUTED)
        cy -= mh + mgap

    cy -= 0.07
    T(ax, tx, cy - 0.08, "Evaluate on Test 2026", size=8.6, weight="bold", color=INK)
    cy -= 0.25

    eh = 0.62
    rbox(ax, bx, cy - eh, bw, eh, face="#ECFDF5", edge="#A7F3D0")
    T(ax, tx, cy - 0.21, "Full test set — 787,896 rows", size=8.3, weight="bold", color="#065F46")
    T(ax, tx, cy - 0.44, "Daytime only — 417,753 rows · 53%", size=8.3, weight="bold", color="#065F46")
    cy -= eh + 0.04

    T(ax, tx, cy - 0.11, "Metrics: MAE · RMSE · R²", size=7.8, color=MUTED)
    T(ax, tx, cy - 0.29, "daytime = shortwave_radiation > 0", size=7.8, color=MUTED)
    cy -= 0.42

    wh = 0.86
    rbox(ax, bx, cy - wh, bw, wh, face=light(accent, 0.90), edge=light(accent, 0.62), lw=1.2)
    T(ax, tx, cy - 0.22, "Best: XGBoost Regressor", size=9.0, weight="bold", color=dark(accent, 0.35))
    T(ax, tx, cy - 0.45, "Full:  RMSE 47.36 · R² 0.9740", size=8.2, color=INK)
    T(ax, tx, cy - 0.67, "Daytime: RMSE 65.03 · R² 0.9471", size=8.2, color=INK)


def card_outputs(ax, x, y, w, h, accent, num):
    draw_card(ax, x, y, w, h, accent)
    ct = draw_header(ax, x, y, w, h, accent, num, "Output Artifacts")
    bx, bw = x + 0.14, w - 0.28
    tx = bx + 0.12

    chip_h = 0.44
    rbox(ax, bx, ct - chip_h, bw, chip_h, face=light(accent, 0.90), edge=light(accent, 0.72))
    T(ax, tx, ct - 0.225, "results/", size=9.2, weight="bold", family=MONO, color=dark(accent, 0.35))
    T(ax, bx + bw - 0.12, ct - 0.225, "output folder", size=7.8, color=MUTED, ha="right")
    cy = ct - chip_h - 0.08

    files = [
        ("data_summary.txt", "schema · missing values · completeness"),
        ("model_comparison.csv", "full test set: MAE · RMSE · R²"),
        ("model_comparison_daytime.csv", "daytime only: MAE · RMSE · R²"),
        ("model_comparison_bar.png", "3-panel grouped bars · 300 dpi"),
        ("prediction_vs_actual.png", "168 h actual vs predicted · 300 dpi"),
        ("run_log.txt", "full console log of the run"),
    ]
    fh, fgap = 0.62, 0.07
    for fname, desc in files:
        rbox(ax, bx, cy - fh, bw, fh, face=SUBTLE, edge=EDGE)
        T(ax, tx, cy - 0.20, fname, size=8.5, weight="bold", family=MONO, color=INK)
        T(ax, tx, cy - 0.42, desc, size=7.8, color=MUTED)
        cy -= fh + fgap

    T(ax, tx, cy - 0.22, "Rebuilt by compare_models.py each run", size=7.8, color=dark(accent, 0.10))


def card_commit(ax, x, y, w, h, accent, num):
    draw_card(ax, x, y, w, h, accent)
    ct = draw_header(ax, x, y, w, h, accent, num, "Auto Commit & Push")
    bx, bw = x + 0.14, w - 0.28
    tx = bx + 0.12

    T(ax, tx, ct - 0.10, "On a successful run (actions bot):", size=7.9, color=MUTED)
    cy = ct - 0.26

    steps = [
        ("git add results/", "stages CSV, PNG and log"),
        ("git commit", "message: \"Update model results\""),
        ("git push origin", "target: exp/model-comparison"),
    ]
    sh, sgap = 0.60, 0.08
    for i, (cmd, desc) in enumerate(steps, 1):
        rbox(ax, bx, cy - sh, bw, sh, face=SUBTLE, edge=EDGE)
        ax.add_patch(Circle((bx + 0.21, cy - 0.30), 0.095, facecolor=light(accent, 0.72), edgecolor="none", zorder=4))
        T(ax, bx + 0.21, cy - 0.304, str(i), size=7.8, weight="bold", color=dark(accent, 0.40), ha="center")
        T(ax, bx + 0.38, cy - 0.21, cmd, size=8.5, weight="bold", family=MONO, color=INK)
        T(ax, bx + 0.38, cy - 0.43, desc, size=7.8, color=MUTED)
        cy -= sh + sgap

    cy -= 0.05
    bh = 0.88
    rbox(ax, bx, cy - bh, bw, bh, face=light(accent, 0.92), edge=light(accent, 0.68), lw=1.1)
    pill(ax, bx + 0.12, cy - 0.27, "exp/model-comparison", size=7.8, fg="white", bg=accent, h=0.28)
    pill(ax, bx + bw - 0.12, cy - 0.27, "main", size=7.8, fg="#475569", bg="white", edge="#94A3B8", h=0.28, align="right")
    T(ax, bx + 0.12, cy - 0.60, "Committed to the experiment branch", size=7.7, color=dark(accent, 0.18))
    T(ax, bx + 0.12, cy - 0.77, "— main stays untouched", size=7.7, color=dark(accent, 0.18))
    cy -= bh + 0.12

    # git branch glyph: main (grey) + exp/model-comparison (pink)
    y_main = cy - 0.50
    y_exp = cy - 0.16
    x0, x1 = bx + 0.05, bx + bw - 0.05
    ax.add_patch(Circle((x0, y_main), 0.045, facecolor="white", edgecolor="#94A3B8", linewidth=1.8, zorder=8))
    ax.plot([x0, x1], [y_main, y_main], color="#94A3B8", lw=2.4, zorder=7, solid_capstyle="round")
    for dx in (0.55, 1.05):
        ax.add_patch(Circle((x0 + dx, y_main), 0.045, facecolor="white", edgecolor="#94A3B8", linewidth=1.8, zorder=8))
    arrow(ax, (x0 + 0.55, y_main), (x0 + 1.00, y_exp), color=accent, lw=2.3, style="-", rad=-0.45)
    arrow(ax, (x0 + 1.00, y_exp), (x1, y_exp), color=accent, lw=2.4, ms=16)
    for dx in (1.25, 1.70):
        ax.add_patch(Circle((x0 + dx, y_exp), 0.045, facecolor="white", edgecolor=accent, linewidth=1.8, zorder=8))
    T(ax, x0, y_main - 0.17, "main", size=7.8, color=MUTED)
    T(ax, x0 + 1.02, y_exp + 0.17, "exp/model-comparison", size=7.9, weight="bold", color=dark(accent, 0.12))

    ny = cy - 0.90
    nh = 0.62
    rbox(ax, bx, ny - nh, bw, nh, face=SUBTLE, edge=EDGE)
    T(ax, bx + 0.12, ny - 0.21, "Isolated experiment branch:", size=7.8, weight="bold", color=INK)
    T(ax, bx + 0.12, ny - 0.41, "merge to main only via Pull Request", size=7.8, color=MUTED)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def build_figure():
    """วาดแผนภาพทั้งหมดและคืนค่า (fig, layout)"""
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=DPI, facecolor=BG)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, FIG_W)
    ax.set_ylim(0, FIG_H)
    ax.set_facecolor(BG)
    ax.axis("off")

    margin = 0.35
    card_gap = 0.34
    card_w = (FIG_W - 2 * margin - 4 * card_gap) / 5.0
    card_y = 0.70
    card_h = 5.95
    card_top = card_y + card_h
    card_x = [margin + i * (card_w + card_gap) for i in range(5)]
    card_mid_y = card_y + card_h / 2.0

    # --- หัวเรื่อง ---
    T(
        ax,
        margin,
        8.72,
        "Solar Radiation Forecasting — Model Comparison Pipeline",
        size=19.5,
        weight="bold",
        color=INK,
    )
    T(
        ax,
        margin,
        8.40,
        "Temporal benchmark of three models on 9.76M hourly rows · 93 districts · 13 features · "
        "reproducible from GitHub Actions",
        size=10.2,
        color=MUTED,
    )

    # --- Triggers ---
    trig_x, trig_y, trig_w, trig_h = margin, 7.04, 4.35, 1.18
    card_triggers(ax, trig_x, trig_y, trig_w, trig_h, TRIGGER)
    arrow(
        ax,
        (card_x[0] + card_w / 2.0, trig_y),
        (card_x[0] + card_w / 2.0, card_top + 0.03),
        color=TRIGGER,
        lw=2.6,
        ms=21,
    )

    # --- การ์ดหลัก 5 ใบ ---
    card_data(ax, card_x[0], card_y, card_w, card_h, DATA, 1)
    card_prep(ax, card_x[1], card_y, card_w, card_h, PREP, 2)
    card_train(ax, card_x[2], card_y, card_w, card_h, TRAIN, 3)
    card_outputs(ax, card_x[3], card_y, card_w, card_h, ARTIFACT, 4)
    card_commit(ax, card_x[4], card_y, card_w, card_h, COMMIT, 5)

    for i in range(4):
        stack_arrow(ax, card_x[i] + card_w, card_x[i + 1], card_mid_y)

    # --- footer ---
    ax.plot([margin, FIG_W - margin], [0.53, 0.53], color="#D9E0EA", lw=1.0, zorder=1)
    T(
        ax,
        FIG_W / 2.0,
        0.31,
        "Data: Open-Meteo Historical Weather API (Asia/Bangkok, UTC+7)  ·  Benchmark: compare_models.py  ·  "
        "Diagram: make_pipeline_diagram.py  ·  Artifacts: results/  ·  Branch: exp/model-comparison (isolated from main)",
        size=7.9,
        color=MUTED,
        ha="center",
    )

    layout = {
        "cards": [(x, card_y, x + card_w, card_top) for x in card_x],
        "triggers": (trig_x, trig_y, trig_x + trig_w, trig_y + trig_h),
    }
    return fig, layout


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    fig, _ = build_figure()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=DPI, facecolor=BG)
    plt.close(fig)
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
