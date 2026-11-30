#!/usr/bin/env python3
"""Generate visual diagnostic figures for the 5 root causes in 3DGS_VLM_QA_Report.md
directly from real Live3DGSAvatar renders and RGBA GT frames.
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib import font_manager
import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import region_and_temporal_metrics as rtm

# ---------------------------------------------------------------------------
# Paths & Font setup
# ---------------------------------------------------------------------------
RUNS = Path("/home/lakeside/Documents/3DAvatar/runs")
GT_DIR = RUNS / "capture-3d/datasets/test/images"
COVERAGE_CSV = RUNS / "capture-3d/datasets/test/coverage.csv"
SWEEP_GEOM_CSV = RUNS / "github-reference/sweep-geometry.csv"
REAL_EVAL_JSON = Path("/home/lakeside/Documents/3DQA/qa_exploration/real_eval_results.json")

MODELS = {
    "no_spill": RUNS / "github-reference/renders/no_spill",
    "repo_base": RUNS / "github-reference/renders/repo_base",
    "none_real": RUNS / "github-reference/renders/none",
    "syncfix": RUNS / "github-reference/renders/syncfix",
    "paired": RUNS / "github-reference/renders/paired",
    "short_C": RUNS / "capture-3d/renders/C",
}

MODEL_LABELS = {
    "no_spill": "no_spill\n(关轮廓约束·较糊)",
    "repo_base": "repo_base\n(默认+nv_spill·最干净)",
    "none_real": "none_real\n(纯真实续训·锐利)",
    "syncfix": "syncfix\n(默认SyncFix·锐利+干净)",
    "paired": "paired_syncfix\n(短预算SyncFix·糊+外溢)",
    "short_C": "short_C_mgt\n(短预算眼口MGT·较糊)",
}

OUT_DIR = Path("/home/lakeside/Documents/3DQA/qa_exploration/figures")
ART_DIR = Path("/home/lakeside/.gemini/antigravity/brain/af2f57c9-4c1e-47c1-88f4-e1d45a44c189")
OUT_DIR.mkdir(parents=True, exist_ok=True)
ART_DIR.mkdir(parents=True, exist_ok=True)

# Register CJK font cleanly
FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
]
for fp in FONT_CANDIDATES:
    if Path(fp).exists():
        font_manager.fontManager.addfont(fp)
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "#0F172A"
plt.rcParams["axes.facecolor"] = "#1E293B"
plt.rcParams["text.color"] = "#F8FAFC"
plt.rcParams["axes.labelcolor"] = "#E2E8F0"
plt.rcParams["xtick.color"] = "#CBD5E1"
plt.rcParams["ytick.color"] = "#CBD5E1"
plt.rcParams["axes.edgecolor"] = "#475569"


def save_fig(fig: plt.Figure, filename: str) -> Path:
    p = OUT_DIR / filename
    fig.savefig(p, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    shutil.copy2(p, ART_DIR / filename)
    print(f"[saved] {p}  (and copied to artifact dir)")
    return p


def load_frame(model: str, fid: int) -> np.ndarray:
    rgb, _ = rtm.load_rgb_and_alpha(MODELS[model] / f"{fid:05d}.png")
    return rgb


def load_gt(fid: int) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray], np.ndarray]:
    rgb, a = rtm.load_rgb_and_alpha(GT_DIR / f"{fid:05d}.png")
    zones = rtm.build_spatial_zones(a)
    gt_hard = rtm.composite_on_bg(rgb, a, hard_threshold=250.0 / 255.0)
    return rgb, a, zones, gt_hard


def face_bbox(mask: np.ndarray, pad: int = 24) -> Tuple[int, int, int, int]:
    ys, xs = np.where(mask)
    h, w = mask.shape
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h, int(ys.max()) + pad)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(w, int(xs.max()) + pad)
    # make square
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    half = max(y1 - y0, x1 - x0) // 2
    y0, y1 = max(0, cy - half), min(h, cy + half)
    x0, x1 = max(0, cx - half), min(w, cx + half)
    return y0, y1, x0, x1


def shift_image(img: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Shift pred so that shifted[y, x] aligns with gt[y, x] matching shift_tolerant_psnr."""
    h, w = img.shape[:2]
    out = np.zeros_like(img)
    y0_p, y1_p = max(0, dy), min(h, h + dy)
    x0_p, x1_p = max(0, dx), min(w, w + dx)
    y0_g, y1_g = max(0, -dy), min(h, h - dy)
    x0_g, x1_g = max(0, -dx), min(w, w - dx)
    out[y0_g:y1_g, x0_g:x1_g] = img[y0_p:y1_p, x0_p:x1_p]
    return out


def u8(img: np.ndarray) -> np.ndarray:
    return np.clip(img, 0, 255).astype(np.uint8)


def load_coverage() -> Dict[int, dict]:
    cov = {}
    with open(COVERAGE_CSV) as f:
        for row in csv.DictReader(f):
            cov[int(row["local_id"])] = row
    return cov


# ---------------------------------------------------------------------------
# Figure 0: Executive Overview Dashboard (100-frame real data from real_eval_results.json)
# ---------------------------------------------------------------------------
def build_fig0_overview() -> None:
    data = json.loads(REAL_EVAL_JSON.read_text())["summaries"]
    order = ["no_spill", "paired_syncfix", "short_C_mgt", "repo_base", "syncfix", "none_real"]
    by_m = {d["method"]: d for d in data}
    rows = [by_m[m] for m in order]
    short_names = ["no_spill\n(糊·无约束)", "paired\n(糊·重外溢)", "short_C\n(糊·MGT)", "repo_base\n(锐·最干净)", "syncfix\n(锐·干净)", "none_real\n(锐·中外溢)"]
    colors = ["#64748B", "#94A3B8", "#A78BFA", "#10B981", "#38BDF8", "#F59E0B"]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5))
    fig.suptitle(
        "总览：Live3DGSAvatar 6 组真实模型（100 帧动态段）——为何 PSNR/SSIM 拉不开甚至倒挂，但实际观感显著提升",
        fontsize=15.5, fontweight="bold", y=0.98, color="#F8FAFC",
    )

    # Panel A: PSNR(250) vs FG-PSNR vs Shift-PSNR
    ax = axes[0, 0]
    x = np.arange(len(rows))
    w = 0.26
    p250 = [r["psnr_masked_250_db"] for r in rows]
    fgp = [r["fg_eroded_psnr_db"] for r in rows]
    shp = [r["fg_shift_tolerant_psnr_db"] for r in rows]
    b1 = ax.bar(x - w, p250, w, label="传统 PSNR(α>250) — 被4px边界与偏移绑架", color="#EF4444", alpha=0.88)
    b2 = ax.bar(x, fgp, w, label="腐蚀4px前景 FG-PSNR — 剥离边界错位", color="#38BDF8", alpha=0.90)
    b3 = ax.bar(x + w, shp, w, label="±2px 微偏移容忍 Shift-PSNR — 剥离微偏移", color="#10B981", alpha=0.92)
    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5, color="#E2E8F0")
    ax.set_ylim(23.2, 29.5)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=8.8)
    ax.set_ylabel("PSNR (dB) ↑")
    ax.set_title("A. 根因一 & 根因三：剥离 4px 边界与 ±2px 微偏移后排序反转", fontsize=11, fontweight="bold", pad=8)
    ax.annotate(
        "repo_base 在 PSNR(250) 落后\nshort_C/paired，腐蚀+对齐后反超 +1.1 dB！",
        xy=(3 + w, 28.07), xytext=(0.45, 28.6),
        arrowprops=dict(arrowstyle="->", color="#10B981", lw=1.6),
        fontsize=8.5, color="#A7F3D0", bbox=dict(boxstyle="round,pad=0.3", fc="#064E3B", ec="#10B981", lw=1),
    )
    ax.legend(fontsize=8, loc="lower right", framealpha=0.85, facecolor="#0F172A")
    ax.grid(axis="y", alpha=0.2)

    # Panel B: SharpRatio vs Delta Align
    ax = axes[0, 1]
    sharps = [r["fg_sharpness_ratio"] for r in rows]
    dalign = [r["alignment_psnr_gain_db"] for r in rows]
    hfs = [r["fg_hf_laplacian_ratio"] * 100 for r in rows]
    # Explicit per-point annotation offsets in points (no overlap!)
    # order: no_spill, paired_syncfix, short_C_mgt, repo_base, syncfix, none_real
    b_offsets = [
        (10, -6, "left"),     # no_spill
        (12, -16, "left"),    # paired_syncfix
        (12, 8, "left"),      # short_C_mgt
        (-12, -22, "right"),  # repo_base
        (-12, 10, "right"),   # syncfix
        (-10, 12, "right"),   # none_real
    ]
    for i, r in enumerate(rows):
        ax.scatter(sharps[i], dalign[i], s=hfs[i] * 8, color=colors[i], edgecolor="#FFFFFF", linewidth=1.3, zorder=4)
        ox, oy, ha = b_offsets[i]
        ax.annotate(
            f"{r['method']} (HF={hfs[i]:.1f}%)",
            xy=(sharps[i], dalign[i]), xytext=(ox, oy), textcoords="offset points",
            ha=ha, va="center", fontsize=8.1, color="#F8FAFC",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.8, alpha=0.7),
        )
    # Linear fit line
    z = np.polyfit(sharps, dalign, 1)
    xs_line = np.linspace(0.53, 0.68, 50)
    ax.plot(xs_line, np.polyval(z, xs_line), "--", color="#F43F5E", lw=1.5, alpha=0.8, label="锐度越高 → 1-2px微偏移 PSNR 惩罚越重")
    ax.set_xlabel("前景梯度锐度保持率 SharpRatio (相对GT) ↑")
    ax.set_ylabel("±2px 微平移补偿增益 ΔAlign (dB)")
    ax.set_xlim(0.525, 0.705)
    ax.set_ylim(0.20, 0.73)
    ax.set_title("B. 根因一 & 根因二：锐利模型承受 2.5× 微偏移 MSE 惩罚（气泡大小=HF能量）", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(fontsize=8.2, loc="upper left", framealpha=0.85, facecolor="#0F172A")
    ax.grid(alpha=0.2)

    # Panel C: Free-space & Collar Haze vs PSNR(250)
    ax = axes[1, 0]
    free_c = [r["freespace_contamination_ratio"] * 100 for r in rows]
    collar_h = [r["collar_haze_ratio"] * 100 for r in rows]
    ax2 = ax.twinx()
    b_col = ax.bar(x - 0.18, collar_h, 0.34, label="边界环带外溢 CollarHaze% ↓", color="#F97316", alpha=0.85)
    b_free = ax2.bar(x + 0.18, free_c, 0.34, label="自由空间漂浮物 FreeContam% ↓ (黑底+掩膜完全看不见!)", color="#EC4899", alpha=0.90)
    for bar in b_col:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.2, f"{bar.get_height():.1f}%", ha="center", fontsize=7.8, color="#FDBA74")
    for bar in b_free:
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.008, f"{bar.get_height():.3f}%", ha="center", fontsize=7.5, color="#F9A8D4")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=8.8)
    ax.set_ylabel("边界环带薄雾外溢 CollarHaze (%) ↓", color="#FDBA74")
    ax2.set_ylabel("自由空间漂浮物 FreeContam (%) ↓", color="#F9A8D4")
    ax.set_ylim(0, 92)
    ax2.set_ylim(0, 0.38)
    ax.set_title("C. 根因三：黑底与 mask(250) 屏蔽了 3.3×~14× 的轮廓与自由空间干净度差距", fontsize=10.5, fontweight="bold", pad=8)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right", framealpha=0.85, facecolor="#0F172A")
    ax.grid(axis="y", alpha=0.2)

    # Panel D: Optical Flow Blur Trap (SharpRatio vs WarpL1)
    ax = axes[1, 1]
    warp = [r["temporal_flow_warp_l1_255"] for r in rows]
    swarp = [r["sweep_flow_warp_l1_255"] for r in rows]
    d_offsets = [
        (14, 24, "left"),     # no_spill
        (-12, -24, "left"),   # paired_syncfix
        (16, -2, "left"),     # short_C_mgt
        (-16, -16, "right"),  # repo_base
        (-12, -20, "right"),  # syncfix
        (-14, 16, "right"),   # none_real
    ]
    for i, r in enumerate(rows):
        ax.scatter(sharps[i], warp[i], s=140, color=colors[i], edgecolor="#FFFFFF", linewidth=1.3, zorder=4)
        ox, oy, ha = d_offsets[i]
        ax.annotate(
            f"{r['method']} (Sweep={swarp[i]:.2f})",
            xy=(sharps[i], warp[i]), xytext=(ox, oy), textcoords="offset points",
            ha=ha, va="center", fontsize=8.0, color="#F8FAFC",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.8, alpha=0.7),
        )
    ax.axvspan(0.525, 0.585, color="#EF4444", alpha=0.12)
    ax.text(0.530, 2.22, "模糊作弊区：\n糊脸抹平空间梯度\n→ 光流误差反而更低!", fontsize=8.8, color="#FCA5A5", fontweight="bold")
    ax.axvspan(0.615, 0.695, color="#10B981", alpha=0.12)
    ax.text(0.620, 1.85, "高锐度真实细节区：\n边缘清晰 → 光流重投影\n轻微错位即拉高 L1", fontsize=8.8, color="#6EE7B7", fontweight="bold")
    ax.set_xlabel("前景锐度保持率 SharpRatio ↑")
    ax.set_ylabel("光流扭曲误差 WarpL1 (/255) ↓ [越低看似越稳]")
    ax.set_xlim(0.525, 0.695)
    ax.set_ylim(1.79, 2.32)
    ax.set_title("D. 根因五：时序指标缺失 & 传统光流扭曲误差的“模糊作弊”陷阱", fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(alpha=0.2)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig(fig, "fig0_overview_psnr_paradox.png")


# ---------------------------------------------------------------------------
# Figure 1: Root Cause 1 — Micro-shift Double-Edge Penalty on Sharp Models
# ---------------------------------------------------------------------------
def build_fig1_rc1(cov: Dict[int, dict]) -> None:
    fid = 119  # yaw +16.4 deg: short_C PSNR250=25.61 beats repo_base 23.58 (-2.03dB) & syncfix 24.53 (-1.08dB), yet repo_base/syncfix much sharper and jump +1.29/+1.12 dB under 1-2px shift!
    gt_rgb, gt_a, zones, gt_hard = load_gt(fid)
    yaw = float(cov[fid]["yaw"])
    eye_box = json.loads(cov[fid]["eye_box"])  # [x0, y0, x1, y1]
    ex0, ey0, ex1, ey1 = eye_box
    # Expand eye box slightly to show glasses bridge + both eyes + rim
    ex0 = max(0, ex0 - 20)
    ex1 = min(512, ex1 + 20)
    ey0 = max(0, ey0 - 22)
    ey1 = min(512, ey1 + 26)
    fy0, fy1, fx0, fx1 = face_bbox(zones["mask_250"], pad=22)

    models_show = [
        ("short_C", "模糊模型 short_C_mgt\n(PSNR 最高，看似领先!)"),
        ("no_spill", "模糊基线 no_spill\n(边缘涂抹成灰带)"),
        ("repo_base", "锐利模型 repo_base\n(PSNR 垫底 -2.03 dB!)"),
        ("syncfix", "锐利模型 syncfix\n(PSNR 仍低 -1.08 dB!)"),
    ]

    fig = plt.figure(figsize=(18.5, 14.0))
    gs = fig.add_gridspec(4, 5, height_ratios=[1.15, 0.72, 0.78, 0.78], hspace=0.38, wspace=0.16)
    fig.suptitle(
        f"根因一实证（测试帧 #{fid:05d}, yaw={yaw:+.1f}°）：非刚性 1–2 px 微偏移对锐利边缘的“双边惩罚”效应",
        fontsize=15.5, fontweight="bold", y=0.985,
    )

    # Column 0: GT
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(u8(gt_hard[fy0:fy1, fx0:fx1]))
    rect = patches.Rectangle((ex0 - fx0, ey0 - fy0), ex1 - ex0, ey1 - ey0, lw=2, ec="#22D3EE", fc="none")
    ax.add_patch(rect)
    ax.set_title("实拍 GT (mask α>250)\n青框=高频镜框/眼周区域", fontsize=10, fontweight="bold", color="#22D3EE")
    ax.axis("off")

    ax = fig.add_subplot(gs[1, 0])
    ax.imshow(u8(gt_hard[ey0:ey1, ex0:ex1]))
    ax.set_title("GT 眼周与细金属镜框 (放大)\n宽 1–2 px 高对比度锐利边缘", fontsize=9.2, color="#22D3EE")
    ax.axis("off")

    # Panel at gs[2:4, 0]: mechanism explanation box + bar chart of frame 119
    ax_bar = fig.add_subplot(gs[2:, 0])
    m_keys = [m for m, _ in models_show]
    m_short = ["short_C\n(糊)", "no_spill\n(糊)", "repo_base\n(锐)", "syncfix\n(锐)"]
    stats = {}
    for m, _ in models_show:
        p = load_frame(m, fid)
        p250 = rtm.compute_psnr(p, gt_hard, zones["mask_250"])
        s250 = rtm.compute_ssim(p, gt_hard, zones["mask_250"], erode_eval=2)
        fgp = rtm.compute_psnr(p, gt_hard, zones["fg_eroded"])
        shp, sxy = rtm.shift_tolerant_psnr(p, gt_hard, zones["fg_eroded"], max_shift=2)
        sharp = rtm.gradient_sharpness(p, zones["fg_eroded"]) / rtm.gradient_sharpness(gt_hard, zones["fg_eroded"])
        # Eye-box shift gain
        eye_mask = np.zeros_like(zones["fg_eroded"])
        eye_mask[ey0:ey1, ex0:ex1] = zones["fg_eroded"][ey0:ey1, ex0:ex1]
        ep0 = rtm.compute_psnr(p, gt_hard, eye_mask)
        eps, exy = rtm.shift_tolerant_psnr(p, gt_hard, eye_mask, max_shift=2)
        stats[m] = dict(p=p, p250=p250, s250=s250, fgp=fgp, shp=shp, sxy=sxy, sharp=sharp, ep0=ep0, eps=eps, exy=exy)

    x = np.arange(4)
    bw = 0.34
    ax_bar.bar(x - bw/2, [stats[m]["ep0"] for m in m_keys], bw, color="#EF4444", label="眼周 0px 未对齐 PSNR")
    ax_bar.bar(x + bw/2, [stats[m]["eps"] for m in m_keys], bw, color="#10B981", label="眼周 ±2px 对齐后 PSNR")
    for i, m in enumerate(m_keys):
        d = stats[m]["eps"] - stats[m]["ep0"]
        ax_bar.text(i + bw/2, stats[m]["eps"] + 0.12, f"+{d:.2f}dB", ha="center", fontsize=8.2, color="#6EE7B7", fontweight="bold")
        ax_bar.text(i - bw/2, stats[m]["ep0"] + 0.12, f"{stats[m]['ep0']:.1f}", ha="center", fontsize=7.8, color="#FCA5A5")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(m_short, fontsize=8.5)
    ax_bar.set_ylim(20.5, 28.5)
    ax_bar.set_ylabel("眼周局部 PSNR (dB) ↑")
    ax_bar.set_title("眼周镜框：微平移 1–2 px\n锐利模型回血量是模糊基线 2–3×！", fontsize=9.8, fontweight="bold")
    ax_bar.legend(fontsize=7.8, loc="lower right", framealpha=0.9, facecolor="#0F172A")
    ax_bar.grid(axis="y", alpha=0.2)

    # Columns 1..4: models
    for col, (m, title_str) in enumerate(models_show, start=1):
        st = stats[m]
        p = st["p"]
        # Row 0: full face render
        ax = fig.add_subplot(gs[0, col])
        ax.imshow(u8(p[fy0:fy1, fx0:fx1]))
        rect = patches.Rectangle((ex0 - fx0, ey0 - fy0), ex1 - ex0, ey1 - ey0, lw=2, ec="#22D3EE", fc="none")
        ax.add_patch(rect)
        tcolor = "#FCA5A5" if col <= 2 else "#6EE7B7"
        ax.set_title(
            f"{title_str}\nPSNR(250)={st['p250']:.2f} | SSIM={st['s250']:.3f}\nSharp={st['sharp']:.2f}",
            fontsize=8.5, fontweight="bold", color=tcolor,
        )
        ax.axis("off")

        # Row 1: zoomed eye + glasses
        ax = fig.add_subplot(gs[1, col])
        ax.imshow(u8(p[ey0:ey1, ex0:ex1]))
        ax.set_title(
            f"眼周放大：FG={st['fgp']:.2f} → Shift={st['shp']:.2f}\n(全脸微偏移回血 {st['shp']-st['fgp']:+.2f} dB)",
            fontsize=8.2, color="#E2E8F0",
        )
        ax.axis("off")

        # Row 2: 0px pixel error heatmap inside eye box
        err0 = np.abs(p - gt_hard).mean(axis=-1) * zones["fg_eroded"]
        ax = fig.add_subplot(gs[2, col])
        ax.imshow(err0[ey0:ey1, ex0:ex1], cmap="inferno", vmin=0, vmax=45)
        ax.set_title(
            f"未对齐误差 |Pred−GT| (0px)\n眼周 PSNR={st['ep0']:.2f} dB（锐利镜框亮起双边误差带!）" if col >= 3
            else f"未对齐误差 |Pred−GT| (0px)\n眼周 PSNR={st['ep0']:.2f} dB（糊成灰带反而不显尖峰）",
            fontsize=8.1, color="#FDE68A" if col >= 3 else "#CBD5E1",
        )
        ax.axis("off")

        # Row 3: Shifted optimal (±2px) error heatmap inside eye box
        dy, dx = st["exy"]
        p_shifted = shift_image(p, dy, dx)
        errs = np.abs(p_shifted - gt_hard).mean(axis=-1) * zones["fg_eroded"]
        ax = fig.add_subplot(gs[3, col])
        ax.imshow(errs[ey0:ey1, ex0:ex1], cmap="inferno", vmin=0, vmax=45)
        ax.set_title(
            f"仅平移 ({dy:+d},{dx:+d})px 后误差\n眼周 PSNR={st['eps']:.2f} dB (回血 +{st['eps']-st['ep0']:.2f} dB!)",
            fontsize=8.3, color="#6EE7B7" if col >= 3 else "#94A3B8",
        )
        ax.axis("off")

    fig.text(
        0.5, 0.012,
        "结论：单目跟踪在转头时存在 1–2 px 投影偏移。锐利模型（repo_base / syncfix）因镜框与眼睑清晰，偏移 1–2 px 会同时在旧位缺边、新位多边（第 3 行双边亮纹），\n"
        "导致传统 PSNR(250) 暴跌至低于模糊模型 1~2 dB；只需容忍 1–2 px 微平移（第 4 行），双边误差瞬间消失，锐利模型眼周与全脸 PSNR 立刻反超！",
        ha="center", fontsize=10, color="#FDE68A",
        bbox=dict(boxstyle="round,pad=0.45", fc="#1E293B", ec="#F59E0B", lw=1.2),
    )
    save_fig(fig, "fig1_rc1_micro_shift_penalty.png")


# ---------------------------------------------------------------------------
# Figure 2: Root Cause 2 — High-Frequency / Generative Prior vs Smooth Mean MSE Paradox
# ---------------------------------------------------------------------------
def build_fig2_rc2(cov: Dict[int, dict]) -> None:
    fid = 134  # yaw -3.3: short_C WINS BOTH PSNR(30.03) AND SSIM(0.911) over syncfix(29.81, 0.907) & none_real(29.95, 0.904), yet HF-Lap is 0.41 vs 0.55 & 0.63!
    gt_rgb, gt_a, zones, gt_hard = load_gt(fid)
    yaw = float(cov[fid]["yaw"])
    eye_box = json.loads(cov[fid]["eye_box"])
    ex0, ey0, ex1, ey1 = eye_box
    ex0, ex1 = max(0, ex0 - 15), min(512, ex1 + 15)
    ey0, ey1 = max(0, ey0 - 20), min(512, ey1 + 35)
    fy0, fy1, fx0, fx1 = face_bbox(zones["mask_250"], pad=20)

    # Pick a horizontal scanline crossing the dark glasses rims & bridge & pupils (max Laplacian row in GT eye box)
    gt_grey = gt_hard.mean(axis=-1)
    gt_lap = np.abs(cv2.Laplacian(gt_grey.astype(np.float32), cv2.CV_32F, ksize=3))
    row_energy = gt_lap[ey0 + 12 : ey1 - 12, ex0:ex1].mean(axis=1)
    scan_y = ey0 + 12 + int(np.argmax(row_energy))

    models_show = [
        ("short_C", "过平滑基线 short_C_mgt\n[PSNR & SSIM 双第一!]"),
        ("syncfix", "高频先验 syncfix\n[PSNR↓ SSIM↓ 但细节更锐]"),
        ("none_real", "高细节 none_real\n[PSNR↓ SSIM↓ 但纹理最实]"),
    ]

    fig = plt.figure(figsize=(17.5, 13.4))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.05, 0.88, 0.95], hspace=0.35, wspace=0.28)
    fig.suptitle(
        f"根因二实证（测试帧 #{fid:05d}, yaw={yaw:+.1f}°）：高频细节 vs 条件均值平滑的“感知-失真 MSE 悖论”",
        fontsize=15.5, fontweight="bold", y=0.985,
    )

    gt_hf_val = rtm.high_freq_energy(gt_hard, zones["fg_eroded"])
    gt_sh_val = rtm.gradient_sharpness(gt_hard, zones["fg_eroded"])

    # Column 0: GT
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(u8(gt_hard[ey0:ey1, ex0:ex1]))
    ax.axhline(scan_y - ey0, color="#22D3EE", ls="--", lw=1.6)
    ax.set_title("实拍 GT 眼周与镜框放大\n(青虚线=1D 亮度剖面采样行)\nHF高频能量 = 100% | Sharp = 1.00", fontsize=9.3, fontweight="bold", color="#22D3EE")
    ax.axis("off")

    ax = fig.add_subplot(gs[1, 0])
    ax.imshow(gt_lap[ey0:ey1, ex0:ex1], cmap="magma", vmin=0, vmax=60)
    ax.set_title("GT 拉普拉斯高频能量图 |∇²I|\n镜框、睫毛、鼻托高光能量极强", fontsize=9.2, color="#22D3EE")
    ax.axis("off")

    preds = {}
    for col, (m, lbl) in enumerate(models_show, start=1):
        p = load_frame(m, fid)
        preds[m] = p
        p250 = rtm.compute_psnr(p, gt_hard, zones["mask_250"])
        s250 = rtm.compute_ssim(p, gt_hard, zones["mask_250"], erode_eval=2)
        sh = rtm.gradient_sharpness(p, zones["fg_eroded"]) / gt_sh_val
        hf = rtm.high_freq_energy(p, zones["fg_eroded"]) / gt_hf_val

        ax = fig.add_subplot(gs[0, col])
        ax.imshow(u8(p[ey0:ey1, ex0:ex1]))
        ax.axhline(scan_y - ey0, color="#22D3EE", ls="--", lw=1.4, alpha=0.85)
        tcol = "#FCA5A5" if col == 1 else "#6EE7B7"
        ax.set_title(
            f"{lbl}\nPSNR(250)={p250:.2f} | SSIM={s250:.3f}\nSharp={sh:.2f} | HF高频={hf*100:.1f}%",
            fontsize=9.2, fontweight="bold", color=tcol,
        )
        ax.axis("off")

        p_lap = np.abs(cv2.Laplacian(p.mean(axis=-1).astype(np.float32), cv2.CV_32F, ksize=3))
        ax = fig.add_subplot(gs[1, col])
        ax.imshow(p_lap[ey0:ey1, ex0:ex1], cmap="magma", vmin=0, vmax=60)
        delta_hf = (hf / (rtm.high_freq_energy(preds["short_C"], zones["fg_eroded"]) / gt_hf_val) - 1.0) * 100
        sub_txt = "高频严重坍塌（仅保留 41%，抹平取均值）" if col == 1 else f"高频能量较 short_C 提升 +{delta_hf:.0f}%！"
        ax.set_title(f"高频能量图 |∇²I| (相对GT {hf*100:.1f}%)\n{sub_txt}", fontsize=8.9, color=tcol)
        ax.axis("off")

    # Row 2 Left (cols 0..2): 1D intensity profile across glasses & eye
    ax_p = fig.add_subplot(gs[2, 0:3])
    xs = np.arange(ex0, ex1)
    ax_p.plot(xs, gt_grey[scan_y, ex0:ex1], color="#22D3EE", lw=2.3, label="实拍 GT（锐利镜框深谷 + 皮肤/镜片高光峰）")
    ax_p.plot(xs, preds["short_C"].mean(-1)[scan_y, ex0:ex1], color="#F87171", lw=2.0, ls="--", label="模糊 short_C（PSNR 30.03 最高！但峰谷完全被拉平→条件均值）")
    ax_p.plot(xs, preds["syncfix"].mean(-1)[scan_y, ex0:ex1], color="#38BDF8", lw=2.0, label="锐利 syncfix（PSNR 29.81 略低，但明显重建了镜框深谷与对比度）")
    ax_p.plot(xs, preds["none_real"].mean(-1)[scan_y, ex0:ex1], color="#10B981", lw=1.8, alpha=0.9, label="高细节 none_real（PSNR 29.95 略低，峰谷最贴近 GT 结构）")
    ax_p.set_xlabel("横向像素坐标 X（青虚线剖面：横穿左右镜框、瞳孔与鼻梁）", fontsize=9.5)
    ax_p.set_ylabel("像素灰度亮度 (0–255)", fontsize=9.5)
    ax_p.set_title("1D 亮度剖面揭示 MSE 悖论：模糊模型输出“平缓均值”压低 L2 方差，锐利模型重建真实深谷却因微小相位/幅值差被 PSNR 惩罚", fontsize=10.2, fontweight="bold")
    ax_p.legend(fontsize=8.4, loc="lower right", framealpha=0.9, facecolor="#0F172A")
    ax_p.grid(alpha=0.22)

    # Row 2 Right (col 3): 100-frame HF-Laplacian vs PSNR summary bar
    ax_r = fig.add_subplot(gs[2, 3])
    data = json.loads(REAL_EVAL_JSON.read_text())["summaries"]
    by_m = {d["method"]: d for d in data}
    ms = ["short_C_mgt", "paired_syncfix", "no_spill", "syncfix", "repo_base", "none_real"]
    lbls = ["short_C", "paired", "no_spill", "syncfix", "repo_base", "none_real"]
    hf_vals = [by_m[m]["fg_hf_laplacian_ratio"] * 100 for m in ms]
    bar_cols = ["#F87171", "#F87171", "#FB923C", "#38BDF8", "#10B981", "#34D399"]
    bars = ax_r.barh(lbls, hf_vals, color=bar_cols, alpha=0.9)
    for b in bars:
        ax_r.text(b.get_width() + 0.8, b.get_y() + b.get_height()/2, f"{b.get_width():.1f}%", va="center", fontsize=8.8, color="#F8FAFC")
    ax_r.set_xlim(0, 48)
    ax_r.set_xlabel("100 帧平均高频能量保持率 HF-Lap (%) ↑")
    ax_r.set_title("全段高频能量对比\n(受 sh_degree=0 限制整体仅 25–38%)", fontsize=9.6, fontweight="bold")
    ax_r.grid(axis="x", alpha=0.2)

    fig.text(
        0.5, 0.012,
        "结论（Blau & Michaeli 感知-失真权衡）：在测试帧 #00134 上，模糊模型 short_C 同时拿下 PSNR(30.03) 与 SSIM(0.911) 双第一，\n"
        "但高频能量图与 1D 亮度剖面清楚表明它把镜框与瞳孔涂抹成了条件均值；而 syncfix/none_real 重建了清晰高频结构（+34%~+54% 高频能量），却因逐像素 L2 惩罚反而 PSNR/SSIM 更低。",
        ha="center", fontsize=9.8, color="#FDE68A",
        bbox=dict(boxstyle="round,pad=0.45", fc="#1E293B", ec="#F59E0B", lw=1.2),
    )
    save_fig(fig, "fig2_rc2_hf_mse_paradox.png")


# ---------------------------------------------------------------------------
# Figure 3: Root Cause 3 — Black-Bg Alpha Compositing & Hard-Mask Double Blindness
# ---------------------------------------------------------------------------
def build_fig3_rc3(cov: Dict[int, dict]) -> None:
    fid = 114  # yaw +22.1 (largest yaw in test set, exact frame of profile.png!)
    # Also compute erosion curve for fid=114 and fid=127!
    gt_rgb, gt_a, zones, gt_hard = load_gt(fid)
    yaw = float(cov[fid]["yaw"])
    fy0, fy1, fx0, fx1 = face_bbox(zones["mask_250"], pad=34)

    models_show = [
        ("paired", "paired_syncfix\n(重度薄雾漂浮 · 糊)"),
        ("none_real", "none_real\n(无轮廓约束 · 中度外溢)"),
        ("syncfix", "syncfix\n(SyncFix · 较干净)"),
        ("repo_base", "repo_base (+nv_spill)\n(轮廓最干净 · PSNR 垫底!)"),
    ]

    fig = plt.figure(figsize=(19.0, 14.4))
    gs = fig.add_gridspec(3, 5, height_ratios=[1.0, 1.0, 1.0], hspace=0.38, wspace=0.16)
    fig.suptitle(
        f"根因三实证（测试帧 #{fid:05d}, yaw={yaw:+.1f}°）：黑底合成 (I=C+Tb) 与硬掩膜 (α>127 vs α>250) 的“双重致盲”",
        fontsize=15.5, fontweight="bold", y=0.985,
    )

    # Column 0 Row 0: GT with 3-zone color visualization!
    zone_vis = u8(gt_hard.copy())
    # Overlay zones clearly: M_in (green tint border), M_collar (amber), M_free (dark purple grid)
    zone_map = np.zeros_like(gt_hard)
    zone_map[zones["fg_eroded"]] = [34, 197, 94]       # green: eroded interior
    zone_map[zones["collar"]] = [245, 158, 11]         # amber: 4px-6px boundary collar
    zone_map[zones["freespace"]] = [59, 130, 246]      # blue: dilated free space
    blend_zone = (0.48 * gt_hard + 0.52 * zone_map)

    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(u8(gt_hard[fy0:fy1, fx0:fx1]))
    ax.set_title("实拍 GT (黑底 α>250 评测口径)\n注意：黑底看不见暗色薄雾\n且 mask 外像素误差被直接置 0", fontsize=9.1, fontweight="bold", color="#22D3EE")
    ax.axis("off")

    ax = fig.add_subplot(gs[1, 0])
    ax.imshow(u8(blend_zone[fy0:fy1, fx0:fx1]))
    ax.set_title("三区空间解耦掩膜示意图\n绿=腐蚀4px前景 | 橙=边界环带\n蓝=膨胀6px外自由空间", fontsize=9.1, fontweight="bold", color="#FDE68A")
    ax.axis("off")

    # Col 0 Row 2: Erosion sensitivity curve on frame 114 (and 127 dashed)
    ax_er = fig.add_subplot(gs[2, 0])
    erodes = [0, 1, 2, 3, 4, 5, 6]
    struct = ndimage.generate_binary_structure(2, 2)
    m_colors = {"paired": "#EC4899", "none_real": "#F59E0B", "syncfix": "#38BDF8", "repo_base": "#10B981"}
    preds = {}
    for m, _ in models_show:
        p = load_frame(m, fid)
        preds[m] = p
        curve = []
        for e in erodes:
            em = ndimage.binary_erosion(zones["mask_250"], structure=struct, iterations=e) if e > 0 else zones["mask_250"]
            curve.append(rtm.compute_psnr(p, gt_hard, em))
        ax_er.plot(erodes, curve, marker="o", lw=2.2, color=m_colors[m], label=f"{m} (0→4px: +{curve[4]-curve[0]:.2f}dB)")
    ax_er.axvline(4, color="#FFFFFF", ls="--", lw=1.2, alpha=0.7)
    ax_er.set_xlabel("向内腐蚀像素数 erode_px")
    ax_er.set_ylabel("前景 PSNR (dB) ↑")
    ax_er.set_title("仅腐蚀 4px 边界环带\nrepo_base 立刻暴涨 +2.0 dB 反超 paired!", fontsize=9.2, fontweight="bold")
    ax_er.legend(fontsize=7.3, loc="lower right", framealpha=0.9, facecolor="#0F172A")
    ax_er.grid(alpha=0.22)

    # Columns 1..4: Each model
    outside_250 = ~zones["mask_250"]
    free_mask = zones["freespace"]
    collar_out = zones["collar"] & outside_250
    for col, (m, lbl) in enumerate(models_show, start=1):
        p = preds[m]
        p250 = rtm.compute_psnr(p, gt_hard, zones["mask_250"])
        fgp = rtm.compute_psnr(p, gt_hard, zones["fg_eroded"])
        fs = rtm.compute_freespace_contamination(p, gt_hard, zones)
        free_pct = fs["freespace_contamination_ratio"] * 100
        col_pct = fs["collar_haze_ratio"] * 100

        # Row 0: Standard black-bg render (what looks almost identical on black!)
        ax = fig.add_subplot(gs[0, col])
        ax.imshow(u8(p[fy0:fy1, fx0:fx1]))
        tcol = "#FCA5A5" if col <= 2 else "#6EE7B7"
        ax.set_title(
            f"{lbl}\nPSNR(250)={p250:.2f} → FG(4px)={fgp:.2f}\n(腐蚀4px跃升 +{fgp-p250:.2f} dB)",
            fontsize=8.4, fontweight="bold", color=tcol,
        )
        ax.axis("off")

        # Row 1: Amplified Outside-Mask Spill & Simulated White-Bg Haze view!
        # Inside GT mask_250: show muted grayscale face; outside mask_250: amplify spilled brightness 6x and highlight collar vs free-space!
        # Also simulate white-bg visibility: pixels outside mask_250 with residual R > 4 create dark/dirty grey-brown halo on white bg!
        spill_mag = p.max(axis=-1)  # on black bg, residual outside mask_250
        # Build white-bg visualization where spill outside GT mask becomes unmistakable dark-gray/red dirty halo!
        vis_white = np.ones_like(p) * 245.0
        vis_white[zones["mask_250"]] = p[zones["mask_250"]]
        # Estimate translucent haze opacity outside GT mask (gamma boosted to expose dark low-alpha haze that black-bg hides)
        est_haze = np.clip((spill_mag / 55.0) ** 0.65, 0.0, 1.0)
        # In collar outside: dirty orange-brown smudge on white bg; in freespace: bright magenta floaters!
        halo_rgb = np.zeros_like(p)
        halo_rgb[collar_out] = np.array([180.0, 70.0, 30.0])     # dirty dark-brown/orange edge haze on white
        halo_rgb[free_mask] = np.array([220.0, 20.0, 140.0])     # unmistakable magenta free-space floaters
        out_m = outside_250 & (spill_mag > 4.0)
        alpha_vis = np.where(out_m, np.clip(est_haze * 0.95, 0.15, 0.95), 0.0)[..., None]
        vis_white = vis_white * (1.0 - alpha_vis) + halo_rgb * alpha_vis
        # Draw GT mask_250 crisp cyan contour
        contour = zones["mask_250"] ^ ndimage.binary_erosion(zones["mask_250"], iterations=1)
        vis_white[contour] = [0, 220, 255]

        ax = fig.add_subplot(gs[1, col])
        ax.imshow(u8(vis_white[fy0:fy1, fx0:fx1]))
        ax.set_title(
            f"白底/外溢显影（黑底看不见的脏光晕!）\n自由空间漂浮={free_pct:.3f}% | 环带外溢={col_pct:.1f}%",
            fontsize=8.7, fontweight="bold", color="#F9A8D4" if col <= 2 else "#6EE7B7",
        )
        ax.axis("off")

        # Row 2: Where did PSNR(250) error actually come from? Heatmap of |Pred - GT| inside mask_250!
        err_250 = np.abs(p - gt_hard).mean(axis=-1) * zones["mask_250"]
        border_4px = zones["mask_250"] & (~zones["fg_eroded"])
        border_mse = float(np.mean(((p - gt_hard) ** 2)[border_4px]))
        inner_mse = float(np.mean(((p - gt_hard) ** 2)[zones["fg_eroded"]]))
        border_share = float(np.sum(((p - gt_hard) ** 2)[border_4px]) / max(np.sum(((p - gt_hard) ** 2)[zones["mask_250"]]), 1e-6) * 100)

        ax = fig.add_subplot(gs[2, col])
        ax.imshow(err_250[fy0:fy1, fx0:fx1], cmap="hot", vmin=0, vmax=60)
        ax.set_title(
            f"PSNR(250) 误差分布：外圈4px环带\n贡献全脸 {border_share:.1f}% 总MSE!\n(环带MSE={border_mse:.0f} vs 脸内={inner_mse:.0f})",
            fontsize=8.1, color="#FDE68A",
        )
        ax.axis("off")

    fig.text(
        0.5, 0.010,
        "结论：第 1 行黑底下，paired/none_real 轮廓外暗色薄雾几乎隐身，且 mask(250) 直接忽略所有 mask 外区域；同时训练(α>127)与评测(α>250)的 4px 软边错位\n"
        "让干净收缩的 repo_base 在外圈 4px 环带吃下大量虚假 MSE（第 3 行亮边），导致 PSNR(250) 反而垫底！切换白底显影（第 2 行）可见 repo_base 漂浮物少 25 倍、轮廓干净度完胜。",
        ha="center", fontsize=9.8, color="#FDE68A",
        bbox=dict(boxstyle="round,pad=0.45", fc="#1E293B", ec="#F59E0B", lw=1.2),
    )
    save_fig(fig, "fig3_rc3_blackbg_mask_blindness.png")


# ---------------------------------------------------------------------------
# Figure 4: Root Cause 4 — Frontal-Skewed Test Set Hiding Large-Angle Divergence
# ---------------------------------------------------------------------------
def build_fig4_rc4(cov: Dict[int, dict]) -> None:
    yaws = np.array([abs(float(v["yaw"])) for v in cov.values()])
    n_front = int((yaws < 15.0).sum())
    n_mid = int(((yaws >= 15.0) & (yaws < 30.0)).sum())
    n_large = int((yaws >= 30.0).sum())

    # Load sweep-geometry.csv
    sw_rows = {}
    with open(SWEEP_GEOM_CSV) as f:
        for row in csv.DictReader(f):
            m = row["method"]
            sw_rows.setdefault(m, []).append((int(row["camera_yaw_offset"]), float(row["outside_fraction"]) * 100))

    fig = plt.figure(figsize=(18.5, 13.6))
    gs = fig.add_gridspec(3, 5, height_ratios=[1.0, 0.95, 1.12], hspace=0.38, wspace=0.22)
    fig.suptitle(
        "根因四实证：留出测试集 89.1% 为近正脸（0 帧 ≥30°），全局平均 PSNR 彻底淹没了大角度侧脸差距",
        fontsize=15.5, fontweight="bold", y=0.985,
    )

    # Top-left (cols 0..2): Test set |yaw| histogram
    ax_h = fig.add_subplot(gs[0, 0:3])
    bins = np.arange(0, 46, 2.5)
    ax_h.hist(yaws[yaws < 15], bins=bins, color="#38BDF8", alpha=0.85, edgecolor="#0F172A", label=f"近正脸 |yaw|<15°：{n_front} 帧 ({n_front/len(yaws)*100:.1f}%) — 淹没全局 PSNR")
    ax_h.hist(yaws[yaws >= 15], bins=bins, color="#F59E0B", alpha=0.92, edgecolor="#0F172A", label=f"轻侧脸 15°–22.1°：{n_mid} 帧 ({n_mid/len(yaws)*100:.1f}%)")
    ax_h.axvspan(30, 45, color="#EF4444", alpha=0.18, label=f"大角度 |yaw|≥30°：{n_large} 帧 (0.0%！留出集完全空白)")
    ax_h.axvline(15, color="#F59E0B", ls="--", lw=1.4)
    ax_h.axvline(30, color="#EF4444", ls="--", lw=1.6)
    ax_h.text(31.2, 65, "测试集无 ≥30° GT\n(biden 0帧 ≥20°,\nbala 91.9% <10°!)", fontsize=9.2, color="#FCA5A5", fontweight="bold")
    ax_h.set_xlabel("测试集头部偏航角绝对值 |yaw| (°)")
    ax_h.set_ylabel("帧数（总计 450 帧）")
    ax_h.set_title("A. 真实留出测试集视角严重偏斜：近 9 成正脸主导全局 PSNR/SSIM 均值", fontsize=10.8, fontweight="bold")
    ax_h.legend(fontsize=8.3, loc="upper center", framealpha=0.9, facecolor="#0F172A")
    ax_h.grid(axis="y", alpha=0.2)

    # Top-right (cols 3..4): Sweep outside_fraction vs camera_yaw_offset (-40 to +40)
    ax_s = fig.add_subplot(gs[0, 3:5])
    sw_styles = [
        ("paired", "#EC4899", "--", "paired_syncfix (糊·大角度重度外溢)"),
        ("none", "#F59E0B", "-.", "none_real (无约束·大角度外溢 5.66%)"),
        ("syncfix", "#38BDF8", "-", "syncfix (SyncFix·较干净)"),
        ("repo_base", "#10B981", "-", "repo_base (+nv_spill·大角度最干净 3.51%)"),
    ]
    for m, col, ls, lbl in sw_styles:
        pts = sorted(sw_rows[m])
        ax_s.plot([p[0] for p in pts], [p[1] for p in pts], color=col, ls=ls, marker="o", lw=2.2, label=lbl)
    ax_s.axvspan(-10, 10, color="#38BDF8", alpha=0.10)
    ax_s.text(-8.5, 5.1, "0° 正脸区\n差距极小", fontsize=8.2, color="#BAE6FD")
    ax_s.set_xlabel("虚拟相机偏航角 (°) [无 GT 无法算 PSNR]")
    ax_s.set_ylabel("面外漂浮像素占比 outside% ↓")
    ax_s.set_title("B. ±40° 连续转头：大角度外溢差距成倍拉大", fontsize=10.5, fontweight="bold")
    ax_s.legend(fontsize=7.6, loc="upper center", bbox_to_anchor=(0.5, 0.99), framealpha=0.88, facecolor="#0F172A")
    ax_s.grid(alpha=0.2)

    # Bottom 2 rows: Compare 0° (sweep/0000) vs +40° (sweep/0030) & -40° (sweep/0090) across 5 models!
    show_m = [
        ("no_spill", "no_spill\n(糊·关约束)"),
        ("paired", "paired_syncfix\n(糊·外溢 5.41%)"),
        ("none_real", "none_real\n(锐·外溢 5.66%)"),
        ("syncfix", "syncfix\n(锐·外溢 4.95%)"),
        ("repo_base", "repo_base\n(锐·最干净 3.51%)"),
    ]
    # Crop around face region in sweep frames (face sits roughly y=130..480, x=40..440)
    y0, y1, x0, x1 = 135, 480, 10, 410
    for col, (m, lbl) in enumerate(show_m):
        img0, _ = rtm.load_rgb_and_alpha(MODELS[m] / "sweep/0000.png")
        imgp, _ = rtm.load_rgb_and_alpha(MODELS[m] / "sweep/0030.png")   # +40 deg
        imgn, _ = rtm.load_rgb_and_alpha(MODELS[m] / "sweep/0090.png")   # -40 deg

        # Row 1: 0° Frontal (looks very similar across all models!)
        ax = fig.add_subplot(gs[1, col])
        ax.imshow(u8(img0[150:490, 75:415]))
        ax.set_title(f"{lbl}\n【0° 正脸】占测试集 ~90%，外观高度相似", fontsize=8.8, fontweight="bold", color="#BAE6FD")
        ax.axis("off")

        # Row 2: Side-by-side composite of +40° (left half) and -40° (right half) with gamma-amplified outer spike glow!
        # Put +40° & -40° side by side inside one wide tile so both large angles are crystal clear
        c_p = imgp[150:475, 5:330]
        c_n = imgn[140:465, 130:455]
        # Boost very faint dark needle/haze slightly on background while preserving face tones
        def boost_spikes(im: np.ndarray) -> np.ndarray:
            out = im.copy()
            # highlight faint background spikes (3 < max < 45) with subtle magenta glow so spikes/haze pop
            mx = im.max(axis=-1)
            faint = (mx > 3.5) & (mx < 38.0)
            out[faint, 0] = np.clip(out[faint, 0] * 2.8 + 40, 0, 255)
            out[faint, 2] = np.clip(out[faint, 2] * 2.5 + 35, 0, 255)
            return out

        pair_tile = np.concatenate([boost_spikes(c_p), np.full((325, 4, 3), 80.0), boost_spikes(c_n)], axis=1)
        ax = fig.add_subplot(gs[2, col])
        ax.imshow(u8(pair_tile))
        tcol = "#6EE7B7" if col >= 3 else "#FCA5A5"
        ax.set_title("【+40° 左 | −40° 右】测试集 0 帧覆盖!\n紫红高亮=边缘针状外溢与薄雾拖尾", fontsize=8.5, fontweight="bold", color=tcol)
        ax.axis("off")

    fig.text(
        0.5, 0.010,
        "结论：在占测试集近 90% 的 0° 正脸视角（中行）下，各模型差异微小导致全局平均 PSNR/SSIM 几乎持平；\n"
        "但一旦转到 ±40° 大角度（底行，测试集完全缺失 GT），针状拉伸、镜框撕裂与轮廓外溢（紫红显影带）差距剧烈放大——全局正脸 PSNR 对此完全失明！",
        ha="center", fontsize=9.8, color="#FDE68A",
        bbox=dict(boxstyle="round,pad=0.45", fc="#1E293B", ec="#F59E0B", lw=1.2),
    )
    save_fig(fig, "fig4_rc4_frontal_skew_large_angle.png")


# ---------------------------------------------------------------------------
# Figure 5: Root Cause 5 — Temporal Flicker Blindness & Optical-Flow Blur Trap
# ---------------------------------------------------------------------------
def build_fig5_rc5(cov: Dict[int, dict]) -> None:
    # Use a fast dynamic turning triplet in test set (find max GT motion in frames 95..140)
    best_t = 115
    best_mot = -1.0
    for fid in range(95, 130):
        g0, _, z0, gh0 = load_gt(fid - 1)
        g1, _, z1, gh1 = load_gt(fid)
        mot = float(np.abs(gh1 - gh0)[z0["fg_eroded"] & z1["fg_eroded"]].mean())
        if mot > best_mot:
            best_mot = mot
            best_t = fid

    # Also take a continuous sweep triplet near large turning rate: sweep frames 22, 23, 24 (~+35 deg turning!)
    st = 23

    _, _, z_m1, gt_m1 = load_gt(best_t - 1)
    _, _, z_0, gt_0 = load_gt(best_t)
    _, _, z_p1, gt_p1 = load_gt(best_t + 1)
    m_all = z_m1["fg_eroded"] & z_0["fg_eroded"] & z_p1["fg_eroded"]
    fy0, fy1, fx0, fx1 = face_bbox(z_0["mask_250"], pad=20)

    # Compute GT optical flow (best_t -> best_t-1)
    g_prev_u8 = u8(gt_m1.mean(axis=-1))
    g_curr_u8 = u8(gt_0.mean(axis=-1))
    flow_bwd = rtm._farneback_flow(g_curr_u8, g_prev_u8)

    compare_models = [
        ("short_C", "模糊模型 short_C_mgt\n(WarpL1=1.87 最优?!)"),
        ("no_spill", "模糊基线 no_spill\n(WarpL1=1.89 看似极稳?!)"),
        ("syncfix", "锐利模型 syncfix\n(WarpL1=2.15 看似更差)"),
        ("repo_base", "锐利模型 repo_base\n(WarpL1=2.19 看似最差)"),
    ]

    fig = plt.figure(figsize=(18.5, 14.2))
    gs = fig.add_gridspec(3, 5, height_ratios=[0.95, 1.0, 1.0], hspace=0.38, wspace=0.16)
    fig.suptitle(
        f"根因五实证（动态转头连帧 #{best_t-1:05d}→#{best_t:05d}→#{best_t+1:05d} + 连续视角 Sweep）：帧间闪烁盲区 & 光流“模糊作弊”陷阱",
        fontsize=14.8, fontweight="bold", y=0.985,
    )

    # Column 0 Row 0: GT frame t
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(u8(gt_0[fy0:fy1, fx0:fx1]))
    ax.set_title(f"实拍 GT 帧 #{best_t:05d}\n(yaw={float(cov[best_t]['yaw']):+.1f}°)\n传统协议逐帧独立算 PSNR\n时序一致性权重 = 0！", fontsize=9.0, fontweight="bold", color="#22D3EE")
    ax.axis("off")

    # Column 0 Row 1: GT optical flow warp error reference
    gt_warped = rtm._warp_with_flow(gt_m1, flow_bwd)
    gt_w_err = np.abs(gt_0 - gt_warped).mean(axis=-1) * m_all
    ax = fig.add_subplot(gs[1, 0])
    ax.imshow(gt_w_err[fy0:fy1, fx0:fx1], cmap="turbo", vmin=0, vmax=25)
    ax.set_title(f"GT 自身光流扭曲残差\n均值={gt_w_err[m_all].mean():.2f}/255\n（注意：实拍越锐利，\n镜框/鼻翼边缘光流残差越高!）", fontsize=8.6, color="#22D3EE")
    ax.axis("off")

    # Column 0 Row 2: Sweep 100-frame vs dynamic summary bar (tAccel vs WarpL1 vs SharpRatio)
    ax_s = fig.add_subplot(gs[2, 0])
    data = json.loads(REAL_EVAL_JSON.read_text())["summaries"]
    by_m = {d["method"]: d for d in data}
    keys_json = ["short_C_mgt", "no_spill", "syncfix", "repo_base"]
    lbls_j = ["short_C\n(糊)", "no_spill\n(糊)", "syncfix\n(锐)", "repo_base\n(锐)"]
    x = np.arange(4)
    w = 0.27
    ax_s.bar(x - w, [by_m[k]["fg_sharpness_ratio"] * 10 for k in keys_json], w, color="#10B981", label="锐度 Sharp×10 ↑")
    ax_s.bar(x, [by_m[k]["temporal_flow_warp_l1_255"] for k in keys_json], w, color="#EF4444", label="光流 WarpL1 ↓")
    ax_s.bar(x + w, [by_m[k]["temporal_lpips_jitter"] * 200 for k in keys_json], w, color="#38BDF8", label="帧间 LPIPS 抖动×200 ↓")
    ax_s.set_xticks(x)
    ax_s.set_xticklabels(lbls_j, fontsize=8.3)
    ax_s.set_ylim(0, 8.2)
    ax_s.set_title("100帧全段真相：\n锐利模型 LPIPS 抖动低 24%\n却在光流 WarpL1 被糊脸反超!", fontsize=8.9, fontweight="bold")
    ax_s.legend(fontsize=7.3, loc="upper right", framealpha=0.9, facecolor="#0F172A")
    ax_s.grid(axis="y", alpha=0.2)

    # Columns 1..4: Each model
    for col, (m, lbl) in enumerate(compare_models, start=1):
        p_m1 = load_frame(m, best_t - 1)
        p_0 = load_frame(m, best_t)
        p_p1 = load_frame(m, best_t + 1)
        sharp_t = rtm.gradient_sharpness(p_0, z_0["fg_eroded"]) / rtm.gradient_sharpness(gt_0, z_0["fg_eroded"])

        # Row 0: Frame t render
        ax = fig.add_subplot(gs[0, col])
        ax.imshow(u8(p_0[fy0:fy1, fx0:fx1]))
        tcol = "#FCA5A5" if col <= 2 else "#6EE7B7"
        ax.set_title(f"{lbl}\n当前帧锐度 Sharp={sharp_t:.2f}", fontsize=9.1, fontweight="bold", color=tcol)
        ax.axis("off")

        # Row 1: Optical-flow warp error map |I_t - Warp(I_{t-1})| — visually exposing the BLUR TRAP!
        p_warped = rtm._warp_with_flow(p_m1, flow_bwd)
        w_err = np.abs(p_0 - p_warped).mean(axis=-1) * m_all
        w_mean = float(w_err[m_all].mean())
        ax = fig.add_subplot(gs[1, col])
        ax.imshow(w_err[fy0:fy1, fx0:fx1], cmap="turbo", vmin=0, vmax=25)
        trap_note = "糊脸抹平边缘→误差甚至低于GT(3.03)!" if col <= 2 else "清晰镜框/五官边缘还原真实梯度!"
        ax.set_title(f"光流扭曲误差 |I(t) − Warp(I(t-1))|\n均值={w_mean:.2f}/255\n{trap_note}", fontsize=8.1, color="#FDE68A" if col >= 3 else "#FCA5A5")
        ax.axis("off")

        # Row 2: 2nd-order temporal acceleration flicker on smooth sweep trajectory |I(t+1) - 2I(t) + I(t-1)|!
        sw_m1, _ = rtm.load_rgb_and_alpha(MODELS[m] / f"sweep/{st-1:04d}.png")
        sw_0, _ = rtm.load_rgb_and_alpha(MODELS[m] / f"sweep/{st:04d}.png")
        sw_p1, _ = rtm.load_rgb_and_alpha(MODELS[m] / f"sweep/{st+1:04d}.png")
        sw_acc = np.abs(sw_p1 - 2.0 * sw_0 + sw_m1).mean(axis=-1)
        sw_m = (sw_0.max(axis=-1) > 8.0)
        sw_acc_mean = float(sw_acc[sw_m].mean())
        # Dynamic temporal LPIPS jitter from json
        k_json = keys_json[col - 1]
        lp_jit = by_m[k_json]["temporal_lpips_jitter"]

        ax = fig.add_subplot(gs[2, col])
        ax.imshow(sw_acc[150:475, 10:335], cmap="magma", vmin=0, vmax=18)
        ax.set_title(
            f"Sweep 二阶闪烁 |I(t+1)−2I(t)+I(t-1)|\n局部闪烁={sw_acc_mean:.2f} | LPIPS抖动={lp_jit:.4f}",
            fontsize=8.2, color="#6EE7B7" if col >= 3 else "#FCA5A5",
        )
        ax.axis("off")

    fig.text(
        0.5, 0.010,
        "结论：① 传统逐帧 PSNR/SSIM 完全看不到第 3 行连续转头时的局部高斯排序跳变/闪烁（亮斑）；\n"
        "② 即使补上传统光流 WarpL1（第 2 行），模糊模型也会靠“抹平镜框与五官梯度”作弊拿到更低的光流误差（1.87 vs 2.19），而帧间感知 LPIPS 抖动恰恰证明锐利模型更稳（0.0093 vs 0.0123）！",
        ha="center", fontsize=9.8, color="#FDE68A",
        bbox=dict(boxstyle="round,pad=0.45", fc="#1E293B", ec="#F59E0B", lw=1.2),
    )
    save_fig(fig, "fig5_rc5_temporal_flicker_blur_trap.png")


def main() -> None:
    cov = load_coverage()
    build_fig0_overview()
    build_fig1_rc1(cov)
    build_fig2_rc2(cov)
    build_fig3_rc3(cov)
    build_fig4_rc4(cov)
    build_fig5_rc5(cov)
    print("ALL 6 DIAGNOSTIC FIGURES GENERATED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
