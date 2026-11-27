#!/usr/bin/env python3
"""Region-decoupled perceptual, free-space floater, and temporal metrics for Live3DGSAvatar.

Diagnoses the "perceptual quality vs. PSNR mismatch" in dynamic 3DGS head avatars by
separating evaluation into three physically distinct spatial regions and temporal dynamics:

1. Eroded Foreground Interior (M_in = erode(M_gt, r_e)):
   - Standard masked PSNR/SSIM/LPIPS (for baseline comparison)
   - Shift-tolerant PSNR (best alignment within +/- r_shift px) -> isolates micro-alignment penalty
   - High-frequency preservation ratios (Sobel/gradient sharpness & Laplacian/FFT energy)
   - Relaxed-reference A-FINE-inspired proxy balancing foreground fidelity and natural sharpness
2. Contour Collar & Dilated Free Space:
   - M_collar = dilate(M_gt, r_d) \ M_in  (boundary halo / hair transition cleanliness)
   - M_free   = Omega \ dilate(M_gt, r_d) (free-space floater contamination ratio & energy)
   - Optional exact alpha-channel white/black compositing haze & background-flip sensitivity
3. Temporal Flickering & Continuous-Trajectory Stability:
   - First-order temporal residual error (tL1 vs. GT motion)
   - Second-order temporal acceleration flicker (catches high-frequency popping/shimmer)
   - Occlusion-aware dense optical flow warping error (E_warp via forward-backward Farneback)
   - Frame-to-frame LPIPS stability jitter (works both with GT and on GT-free camera sweeps)

Usage examples:
  # Self-test on synthetic controlled perturbations (proves PSNR vs perceptual inversion)
  python qa_exploration/region_and_temporal_metrics.py --mock

  # Real comparison on Live3DGSAvatar render outputs against RGBA GT frames
  python qa_exploration/region_and_temporal_metrics.py \
      --gt-dir /path/to/datasets/test/images \
      --pred-dirs base=/path/to/renders/repo_base syncfix=/path/to/renders/syncfix \
      --sweep-subdir sweep --max-frames 100 --out qa_exploration/metrics_summary.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage


# ---------------------------------------------------------------------------
# Low-level image & metric primitives
# ---------------------------------------------------------------------------


def _psnr_from_mse(mse: float, cap: float = 99.0) -> float:
    if mse <= 1e-12:
        return cap
    return float(min(cap, 10.0 * math.log10((255.0 ** 2) / mse)))


def load_rgb_and_alpha(
    path: Path, bg_color_01: Tuple[float, float, float] = (0.0, 0.0, 0.0)
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Load an image as float32 RGB in [0, 255] plus optional float32 alpha in [0, 1]."""
    arr = np.asarray(Image.open(path))
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    if arr.shape[2] == 4:
        rgb = arr[..., :3].astype(np.float32)
        alpha = arr[..., 3].astype(np.float32) / 255.0
        return rgb, alpha
    return arr[..., :3].astype(np.float32), None


def composite_on_bg(
    rgb_255: np.ndarray,
    alpha_01: np.ndarray,
    bg_color_01: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    hard_threshold: Optional[float] = None,
) -> np.ndarray:
    """Alpha composite I = C + (1 - alpha) * b (or hard threshold matching render_test.py)."""
    bg_255 = np.asarray(bg_color_01, dtype=np.float32).reshape(1, 1, 3) * 255.0
    if hard_threshold is not None:
        m = (alpha_01 > hard_threshold)[..., None]
        return np.where(m, rgb_255, bg_255)
    a = alpha_01[..., None]
    return rgb_255 * a + (1.0 - a) * bg_255


def compute_psnr(a: np.ndarray, b: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    diff = a.astype(np.float32) - b.astype(np.float32)
    if mask is not None:
        if not bool(mask.any()):
            return float("nan")
        diff = diff[mask]
    mse = float(np.mean(diff * diff))
    return _psnr_from_mse(mse)


def compute_ssim(
    a: np.ndarray,
    b: np.ndarray,
    mask: Optional[np.ndarray] = None,
    *,
    sigma: float = 1.5,
    erode_eval: int = 0,
) -> float:
    """Background-invariant local SSIM matching Live3DGSAvatar core.metrics.ssim."""
    x = a.astype(np.float64).mean(axis=-1)
    y = b.astype(np.float64).mean(axis=-1)
    m = None if mask is None else np.asarray(mask, dtype=bool)
    if m is not None and bool(m.any()):
        x = np.where(m, x, 0.0)
        y = np.where(m, y, 0.0)
    mu_x = ndimage.gaussian_filter(x, sigma)
    mu_y = ndimage.gaussian_filter(y, sigma)
    var_x = np.maximum(0.0, ndimage.gaussian_filter(x * x, sigma) - mu_x * mu_x)
    var_y = np.maximum(0.0, ndimage.gaussian_filter(y * y, sigma) - mu_y * mu_y)
    cov = ndimage.gaussian_filter(x * y, sigma) - mu_x * mu_y
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    num = (2.0 * mu_x * mu_y + c1) * (2.0 * cov + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (var_x + var_y + c2)
    ssim_map = num / np.maximum(den, 1e-12)
    if m is not None and bool(m.any()):
        eval_m = ndimage.binary_erosion(m, iterations=erode_eval) if erode_eval > 0 else m
        if not bool(eval_m.any()):
            eval_m = m
        return float(ssim_map[eval_m].mean())
    return float(ssim_map.mean())


def shift_tolerant_psnr(
    pred: np.ndarray,
    gt: np.ndarray,
    mask: np.ndarray,
    max_shift: int = 2,
) -> Tuple[float, Tuple[int, int]]:
    """Best foreground PSNR under integer shifts (dy, dx) in [-max_shift, max_shift].

    Directly quantifies how much pixel-PSNR loss is caused by micro-scale non-rigid
    alignment/tracking offset rather than appearance degradation.
    """
    if not bool(mask.any()):
        return float("nan"), (0, 0)
    h, w = mask.shape
    best_psnr = -1.0
    best_shift = (0, 0)
    pred_f = pred.astype(np.float32)
    gt_f = gt.astype(np.float32)
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            y0_p, y1_p = max(0, dy), min(h, h + dy)
            x0_p, x1_p = max(0, dx), min(w, w + dx)
            y0_g, y1_g = max(0, -dy), min(h, h - dy)
            x0_g, x1_g = max(0, -dx), min(w, w - dx)
            m_sub = mask[y0_g:y1_g, x0_g:x1_g]
            if not bool(m_sub.any()):
                continue
            diff = pred_f[y0_p:y1_p, x0_p:x1_p][m_sub] - gt_f[y0_g:y1_g, x0_g:x1_g][m_sub]
            val = _psnr_from_mse(float(np.mean(diff * diff)))
            if val > best_psnr:
                best_psnr = val
                best_shift = (dy, dx)
    return float(best_psnr), best_shift


def gradient_sharpness(rgb: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """Mean gradient magnitude inside mask (0-255 scale, matching core.metrics.sharpness)."""
    grey = rgb.astype(np.float32).mean(axis=-1)
    gy, gx = np.gradient(grey)
    mag = np.hypot(gx, gy)
    if mask is not None:
        if not bool(mask.any()):
            return float("nan")
        return float(mag[mask].mean())
    return float(mag.mean())


def high_freq_energy(rgb: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """Mean absolute Laplacian (second-order high-frequency detail energy) inside mask."""
    grey = rgb.astype(np.float32).mean(axis=-1)
    lap = np.abs(cv2.Laplacian(grey, cv2.CV_32F, ksize=3))
    if mask is not None:
        if not bool(mask.any()):
            return float("nan")
        return float(lap[mask].mean())
    return float(lap.mean())


class OptionalLPIPS:
    """Lazy-loaded LPIPS wrapper (supports both AlexNet and VGG backbones)."""

    def __init__(self, net: str = "alex", enabled: bool = True) -> None:
        self.net = net
        self.enabled = enabled
        self._model = None
        self._device = "cpu"
        self._failed = False

    def _ensure(self) -> bool:
        if not self.enabled or self._failed:
            return False
        if self._model is not None:
            return True
        try:
            import torch
            import lpips as lpips_lib

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model = lpips_lib.LPIPS(net=self.net, verbose=False).to(self._device).eval()
            for p in self._model.parameters():
                p.requires_grad_(False)
            return True
        except Exception as exc:
            print(f"[warn] LPIPS ({self.net}) unavailable ({exc}); skipping LPIPS.", file=sys.stderr)
            self._failed = True
            return False

    def score(
        self, a_255: np.ndarray, b_255: np.ndarray, mask: Optional[np.ndarray] = None
    ) -> Optional[float]:
        if not self._ensure():
            return None
        import torch

        a = a_255.astype(np.float32)
        b = b_255.astype(np.float32)
        if mask is not None:
            m = mask[..., None]
            a = np.where(m, a, b)
        ta = torch.from_numpy(a / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0).to(self._device)
        tb = torch.from_numpy(b / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0).to(self._device)
        with torch.no_grad():
            val = self._model(ta, tb)
        return float(val.item())


# ---------------------------------------------------------------------------
# Spatial Zone Decomposition & Free-Space Contamination
# ---------------------------------------------------------------------------


def build_spatial_zones(
    gt_alpha_01: np.ndarray,
    *,
    hard_mask_thresh: float = 250.0 / 255.0,
    soft_mask_thresh: float = 127.0 / 255.0,
    erode_px: int = 4,
    dilate_px: int = 6,
) -> Dict[str, np.ndarray]:
    """Partition image domain into physically meaningful zones.

    - mask_eval_250: exact Live3DGSAvatar render_test.py mask (alpha > 250)
    - mask_train_127: exact Live3DGSAvatar training mask (alpha > 127)
    - zone_fg_eroded: strictly interior foreground (excludes matting/alignment collar)
    - zone_collar: transition band dilate(soft, r_d) \ erode(hard, r_e)
    - zone_freespace: exterior free space Omega \ dilate(soft, r_d)
    """
    mask_250 = gt_alpha_01 > hard_mask_thresh
    mask_127 = gt_alpha_01 > soft_mask_thresh
    struct = ndimage.generate_binary_structure(2, 2)  # 8-connected disk-like kernel
    fg_eroded = ndimage.binary_erosion(mask_250, structure=struct, iterations=erode_px)
    if not bool(fg_eroded.any()):
        fg_eroded = mask_250.copy()
    fg_dilated = ndimage.binary_dilation(mask_127, structure=struct, iterations=dilate_px)
    collar = fg_dilated & (~fg_eroded)
    freespace = ~fg_dilated
    return {
        "mask_250": mask_250,
        "mask_127": mask_127,
        "fg_eroded": fg_eroded,
        "collar": collar,
        "freespace": freespace,
    }


def compute_freespace_contamination(
    pred_rgb: np.ndarray,
    gt_rgb: np.ndarray,
    zones: Dict[str, np.ndarray],
    *,
    bg_color_01: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    pred_alpha_01: Optional[np.ndarray] = None,
    rgb_thresh: float = 8.0,
    alpha_thresh: float = 0.05,
) -> Dict[str, float]:
    """Quantify free-space floater contamination and boundary collar halo/haze.

    When exact rendered alpha `pred_alpha_01` is provided, computes true opacity-based
    contamination and white-background haze (exposing dark floaters hidden on black bg).
    When only composited RGB is available, uses residual energy relative to `bg_color_01`.
    """
    bg_255 = np.asarray(bg_color_01, dtype=np.float32).reshape(1, 1, 3) * 255.0
    free = zones["freespace"]
    collar = zones["collar"]
    out: Dict[str, float] = {}

    if pred_alpha_01 is not None:
        if bool(free.any()):
            a_free = pred_alpha_01[free]
            out["freespace_contamination_ratio"] = float((a_free > alpha_thresh).mean())
            out["freespace_energy_l1"] = float(a_free.mean())
            out["freespace_energy_l2"] = float(np.sqrt(np.mean(a_free * a_free)))
        else:
            out["freespace_contamination_ratio"] = 0.0
            out["freespace_energy_l1"] = 0.0
            out["freespace_energy_l2"] = 0.0

        # Exact white-background compositing haze (matches Live3DGSAvatar render_test.py:432)
        pred_on_white = pred_rgb / 255.0 + (1.0 - pred_alpha_01[..., None])
        haze_mask = (pred_alpha_01 > 0.05) & (pred_alpha_01 < 0.90) & (pred_on_white.mean(-1) < 0.90)
        out["white_bg_haze_ratio"] = float(haze_mask.mean())
        out["collar_haze_ratio"] = float(haze_mask[collar].mean()) if bool(collar.any()) else 0.0
        # Background flip sensitivity: L1 difference when flipping black->white outside foreground
        out["bg_flip_freespace_l1"] = float((pred_alpha_01[free]).mean() * 255.0) if bool(free.any()) else 0.0
    else:
        resid = np.abs(pred_rgb - bg_255)
        max_resid = resid.max(axis=-1)
        if bool(free.any()):
            out["freespace_contamination_ratio"] = float((max_resid[free] > rgb_thresh).mean())
            out["freespace_energy_l1"] = float(resid[free].mean() / 255.0)
            out["freespace_energy_l2"] = float(np.sqrt(np.mean((resid[free] / 255.0) ** 2)))
        else:
            out["freespace_contamination_ratio"] = 0.0
            out["freespace_energy_l1"] = 0.0
            out["freespace_energy_l2"] = 0.0

        # Collar halo proxy: excess non-background spill outside GT mask_250 inside collar
        collar_outside = collar & (~zones["mask_250"])
        if bool(collar_outside.any()):
            out["collar_haze_ratio"] = float((max_resid[collar_outside] > rgb_thresh).mean())
            out["collar_spill_l1"] = float(resid[collar_outside].mean() / 255.0)
        else:
            out["collar_haze_ratio"] = 0.0
            out["collar_spill_l1"] = 0.0

    # Collar photometric discrepancy (isolates edge bleeding/ringing vs interior)
    if bool(collar.any()):
        out["collar_l1_255"] = float(np.abs(pred_rgb[collar] - gt_rgb[collar]).mean())
    else:
        out["collar_l1_255"] = 0.0
    return out


# ---------------------------------------------------------------------------
# Temporal Flickering & Optical-Flow Warping Metrics
# ---------------------------------------------------------------------------


def _farneback_flow(
    prev_grey_u8: np.ndarray, curr_grey_u8: np.ndarray, flow_max_dim: int = 256
) -> np.ndarray:
    h, w = prev_grey_u8.shape[:2]
    scale = min(1.0, float(flow_max_dim) / float(max(h, w)))
    if scale < 1.0:
        nh, nw = max(16, int(round(h * scale))), max(16, int(round(w * scale)))
        p_s = cv2.resize(prev_grey_u8, (nw, nh), interpolation=cv2.INTER_AREA)
        c_s = cv2.resize(curr_grey_u8, (nw, nh), interpolation=cv2.INTER_AREA)
        flow_s = cv2.calcOpticalFlowFarneback(
            p_s, c_s, None, pyr_scale=0.5, levels=3, winsize=13,
            iterations=2, poly_n=5, poly_sigma=1.1, flags=0,
        )
        flow = cv2.resize(flow_s, (w, h), interpolation=cv2.INTER_LINEAR)
        flow[..., 0] *= float(w) / float(nw)
        flow[..., 1] *= float(h) / float(nh)
        return flow
    return cv2.calcOpticalFlowFarneback(
        prev_grey_u8,
        curr_grey_u8,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )


def _warp_with_flow(img: np.ndarray, flow_curr_to_prev: np.ndarray) -> np.ndarray:
    """Warp `img` (at t-1) onto frame t using backward flow (t -> t-1)."""
    h, w = img.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_x = grid_x + flow_curr_to_prev[..., 0]
    map_y = grid_y + flow_curr_to_prev[..., 1]
    return cv2.remap(
        img.astype(np.float32),
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def compute_temporal_metrics(
    pred_seq: Sequence[np.ndarray],
    gt_seq: Optional[Sequence[np.ndarray]] = None,
    mask_seq: Optional[Sequence[np.ndarray]] = None,
    lpips_eval: Optional[OptionalLPIPS] = None,
    *,
    fb_thresh: float = 1.5,
    flow_cache: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None,
    gt_lpips_cache: Optional[Dict[int, float]] = None,
) -> Dict[str, float]:
    """Compute temporal consistency & high-frequency flickering across an ordered sequence.

    Works in two modes:
    - With GT (`gt_seq` given): computes optical flow on GT (unbiased across candidate models
      and optionally reused via `flow_cache`), plus temporal residual L1, 2nd-order acceleration
      flicker excess, and LPIPS delta jitter.
    - Without GT (`gt_seq is None`, e.g., novel-view camera sweeps): computes self-flow warping
      inconsistency, 2nd-order acceleration shimmer, and frame-to-frame LPIPS smoothness.
    """
    n = len(pred_seq)
    if n < 2:
        return {}

    t_l1_vals: List[float] = []
    t_accel_vals: List[float] = []
    warp_err_vals: List[float] = []
    lpips_jitter_vals: List[float] = []

    for t in range(1, n):
        p_prev, p_curr = pred_seq[t - 1], pred_seq[t]
        if mask_seq is not None:
            m = mask_seq[t] & mask_seq[t - 1]
        else:
            # Foreground proxy for GT-free sweeps: non-black region
            m = (p_curr.max(axis=-1) > 8.0) & (p_prev.max(axis=-1) > 8.0)
        if not bool(m.any()):
            continue

        # 1. Optical flow warping consistency with forward-backward occlusion check
        if gt_seq is not None and flow_cache is not None and t in flow_cache:
            flow_bwd, fb_err = flow_cache[t]
        else:
            ref_prev = gt_seq[t - 1] if gt_seq is not None else p_prev
            ref_curr = gt_seq[t] if gt_seq is not None else p_curr
            g_prev = np.clip(ref_prev.mean(axis=-1), 0, 255).astype(np.uint8)
            g_curr = np.clip(ref_curr.mean(axis=-1), 0, 255).astype(np.uint8)
            flow_bwd = _farneback_flow(g_curr, g_prev)  # curr -> prev
            flow_fwd = _farneback_flow(g_prev, g_curr)  # prev -> curr
            warped_fwd = _warp_with_flow(flow_fwd, flow_bwd)
            fb_err = np.linalg.norm(flow_bwd + warped_fwd, axis=-1)
            if gt_seq is not None and flow_cache is not None:
                flow_cache[t] = (flow_bwd, fb_err)

        non_occ = m & (fb_err < fb_thresh)
        if not bool(non_occ.any()):
            non_occ = m

        p_prev_warped = _warp_with_flow(p_prev, flow_bwd)
        if gt_seq is not None:
            pred_w_err = np.abs(p_curr[non_occ] - p_prev_warped[non_occ]).mean()
            warp_err_vals.append(float(pred_w_err))
            # Also track temporal residual tL1 (pred delta vs GT delta)
            dt_pred = p_curr[m] - p_prev[m]
            dt_gt = gt_seq[t][m] - gt_seq[t - 1][m]
            t_l1_vals.append(float(np.abs(dt_pred - dt_gt).mean()))
        else:
            warp_err_vals.append(float(np.abs(p_curr[non_occ] - p_prev_warped[non_occ]).mean()))
            t_l1_vals.append(float(np.abs(p_curr[m] - p_prev[m]).mean()))

        # 2. Second-order temporal acceleration (flicker / popping)
        if t >= 2:
            m2 = m & (mask_seq[t - 2] if mask_seq is not None else (pred_seq[t - 2].max(axis=-1) > 8.0))
            if bool(m2.any()):
                acc_p = p_curr[m2] - 2.0 * p_prev[m2] + pred_seq[t - 2][m2]
                if gt_seq is not None:
                    acc_g = gt_seq[t][m2] - 2.0 * gt_seq[t - 1][m2] + gt_seq[t - 2][m2]
                    t_accel_vals.append(float(np.abs(acc_p - acc_g).mean()))
                else:
                    t_accel_vals.append(float(np.abs(acc_p).mean()))

        # 3. Frame-to-frame LPIPS jitter
        if lpips_eval is not None:
            lp_p = lpips_eval.score(p_curr, p_prev)
            if lp_p is not None:
                if gt_seq is not None:
                    if gt_lpips_cache is not None and t in gt_lpips_cache:
                        lp_g: Optional[float] = gt_lpips_cache[t]
                    else:
                        lp_g = lpips_eval.score(gt_seq[t], gt_seq[t - 1])
                        if lp_g is not None and gt_lpips_cache is not None:
                            gt_lpips_cache[t] = lp_g
                    if lp_g is not None:
                        lpips_jitter_vals.append(abs(lp_p - lp_g))
                else:
                    lpips_jitter_vals.append(lp_p)

    out: Dict[str, float] = {}
    if t_l1_vals:
        out["temporal_residual_l1_255"] = float(np.mean(t_l1_vals))
    if t_accel_vals:
        out["temporal_accel_flicker_255"] = float(np.mean(t_accel_vals))
    if warp_err_vals:
        out["temporal_flow_warp_l1_255"] = float(np.mean(warp_err_vals))
    if lpips_jitter_vals:
        out["temporal_lpips_jitter"] = float(np.mean(lpips_jitter_vals))
    return out


# ---------------------------------------------------------------------------
# Relaxed-Reference A-FINE-Inspired Composite Diagnostic
# ---------------------------------------------------------------------------


def relaxed_reference_avatar_score(
    fg_ssim: float,
    fg_lpips: Optional[float],
    sharp_ratio: float,
    freespace_contam: float,
    temporal_flicker_255: Optional[float],
) -> float:
    """Compute a 0-100 interpretable composite balancing fidelity, naturalness, cleanliness & stability.

    Unlike raw PSNR (which rewards over-smoothing and ignores free-space floaters and flicker):
    - Fidelity term: foreground eroded LPIPS (or SSIM fallback)
    - Naturalness/Sharpness term: penalizes over-smoothing (sharp_ratio < 1) without over-rewarding
      extreme ringing/oversharpening (clamped smoothly around 1.0)
    - Cleanliness term: penalizes free-space floater contamination
    - Stability term: penalizes high-frequency temporal acceleration flicker
    """
    if fg_lpips is not None and not math.isnan(fg_lpips):
        fidelity = max(0.0, 1.0 - 2.0 * fg_lpips) * 0.6 + max(0.0, fg_ssim) * 0.4
    else:
        fidelity = max(0.0, fg_ssim)
    # Asymmetric sharpness penalty: over-smoothing hurts more than mild sharpening
    if sharp_ratio <= 1.0:
        sharp_term = max(0.0, sharp_ratio)
    else:
        sharp_term = max(0.0, 1.0 - 0.35 * (sharp_ratio - 1.0))
    clean_term = max(0.0, 1.0 - 5.0 * freespace_contam)
    if temporal_flicker_255 is not None and not math.isnan(temporal_flicker_255):
        stab_term = math.exp(-temporal_flicker_255 / 12.0)
    else:
        stab_term = 1.0
    return float(100.0 * (0.40 * fidelity + 0.25 * sharp_term + 0.20 * clean_term + 0.15 * stab_term))


# ---------------------------------------------------------------------------
# Directory Evaluation Runner
# ---------------------------------------------------------------------------


@dataclass
class MethodSummary:
    method: str
    num_frames: int
    # Standard metrics (matching Live3DGSAvatar)
    psnr_full_db: float
    psnr_masked_250_db: float
    ssim_masked_db: float
    lpips_full: Optional[float]
    # Eroded foreground perceptual & shift-tolerant metrics
    fg_eroded_psnr_db: float
    fg_shift_tolerant_psnr_db: float
    alignment_psnr_gain_db: float
    fg_eroded_ssim: float
    fg_eroded_lpips: Optional[float]
    fg_sharpness_ratio: float
    fg_hf_laplacian_ratio: float
    # Free-space & boundary collar metrics
    freespace_contamination_ratio: float
    freespace_energy_l1: float
    collar_haze_ratio: float
    collar_l1_255: float
    # Temporal metrics (test sequence)
    temporal_residual_l1_255: Optional[float]
    temporal_accel_flicker_255: Optional[float]
    temporal_flow_warp_l1_255: Optional[float]
    temporal_lpips_jitter: Optional[float]
    # Optional novel-view sweep temporal stability
    sweep_flow_warp_l1_255: Optional[float]
    sweep_accel_flicker_255: Optional[float]
    sweep_lpips_step: Optional[float]
    # Composite perceptual proxy
    relaxed_composite_score: float


def _match_frame_files(gt_dir: Path, pred_dir: Path) -> List[Tuple[Path, Path]]:
    gt_files = {p.name: p for p in sorted(gt_dir.glob("*.png"))}
    pred_files = {p.name: p for p in sorted(pred_dir.glob("*.png"))}
    common = sorted(set(gt_files.keys()) & set(pred_files.keys()))
    if not common:
        # Fallback: align by sorted index when filenames differ (e.g., 00000.png vs frame_0000.png)
        g_list = sorted(gt_dir.glob("*.png"))
        p_list = sorted(pred_dir.glob("*.png"))
        n = min(len(g_list), len(p_list))
        return list(zip(g_list[:n], p_list[:n]))
    return [(gt_files[name], pred_files[name]) for name in common]


def evaluate_method(
    name: str,
    pred_dir: Path,
    gt_dir: Path,
    *,
    alpha_dir: Optional[Path] = None,
    sweep_subdir: Optional[str] = None,
    bg_color_01: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    erode_px: int = 4,
    dilate_px: int = 6,
    max_shift: int = 2,
    rgb_thresh: float = 8.0,
    max_frames: int = -1,
    start_frame: int = 0,
    frame_stride: int = 1,
    lpips_eval: Optional[OptionalLPIPS] = None,
    flow_cache: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None,
    gt_lpips_cache: Optional[Dict[int, float]] = None,
) -> MethodSummary:
    pairs = _match_frame_files(gt_dir, pred_dir)
    if start_frame > 0:
        pairs = pairs[start_frame:]
    if frame_stride > 1:
        pairs = pairs[::frame_stride]
    if max_frames > 0:
        pairs = pairs[:max_frames]
    if not pairs:
        raise FileNotFoundError(f"No matching PNG frames between GT={gt_dir} and pred={pred_dir}")

    acc: Dict[str, List[float]] = {k: [] for k in [
        "psnr_full", "psnr_250", "ssim_250", "lpips_full",
        "fg_psnr", "fg_shift_psnr", "fg_ssim", "fg_lpips",
        "sharp_pred", "sharp_gt", "hf_pred", "hf_gt",
        "free_contam", "free_l1", "collar_haze", "collar_l1",
    ]}
    pred_seq: List[np.ndarray] = []
    gt_seq: List[np.ndarray] = []
    mask_seq: List[np.ndarray] = []

    for gt_path, pred_path in pairs:
        gt_raw, gt_alpha = load_rgb_and_alpha(gt_path, bg_color_01)
        if gt_alpha is None:
            # Fallback for non-RGBA GT: treat near-bg pixels as background
            bg_255 = np.asarray(bg_color_01, dtype=np.float32).reshape(1, 1, 3) * 255.0
            gt_alpha = (np.abs(gt_raw - bg_255).max(axis=-1) > 5.0).astype(np.float32)

        pred_raw, pred_alpha = load_rgb_and_alpha(pred_path, bg_color_01)
        if alpha_dir is not None and pred_alpha is None:
            cand_a = alpha_dir / pred_path.name
            if cand_a.is_file():
                pred_alpha = np.asarray(Image.open(cand_a).convert("L"), dtype=np.float32) / 255.0

        # Match Live3DGSAvatar render_test.py hard-alpha compositing for GT comparison
        gt_comp = composite_on_bg(gt_raw, gt_alpha, bg_color_01, hard_threshold=250.0 / 255.0)
        pred_comp = (
            composite_on_bg(pred_raw, pred_alpha, bg_color_01, hard_threshold=None)
            if pred_alpha is not None
            else pred_raw
        )

        zones = build_spatial_zones(
            gt_alpha, erode_px=erode_px, dilate_px=dilate_px
        )
        m250 = zones["mask_250"]
        fg_in = zones["fg_eroded"]

        acc["psnr_full"].append(compute_psnr(pred_comp, gt_comp, None))
        acc["psnr_250"].append(compute_psnr(pred_comp, gt_comp, m250))
        acc["ssim_250"].append(compute_ssim(pred_comp, gt_comp, m250, erode_eval=2))

        fg_psnr = compute_psnr(pred_comp, gt_comp, fg_in)
        fg_shift, _ = shift_tolerant_psnr(pred_comp, gt_comp, fg_in, max_shift=max_shift)
        acc["fg_psnr"].append(fg_psnr)
        acc["fg_shift_psnr"].append(fg_shift)
        acc["fg_ssim"].append(compute_ssim(pred_comp, gt_comp, fg_in, erode_eval=0))

        acc["sharp_pred"].append(gradient_sharpness(pred_comp, fg_in))
        acc["sharp_gt"].append(gradient_sharpness(gt_comp, fg_in))
        acc["hf_pred"].append(high_freq_energy(pred_comp, fg_in))
        acc["hf_gt"].append(high_freq_energy(gt_comp, fg_in))

        if lpips_eval is not None:
            lp_f = lpips_eval.score(pred_comp, gt_comp, mask=None)
            lp_fg = lpips_eval.score(pred_comp, gt_comp, mask=fg_in)
            if lp_f is not None:
                acc["lpips_full"].append(lp_f)
            if lp_fg is not None:
                acc["fg_lpips"].append(lp_fg)

        fs = compute_freespace_contamination(
            pred_comp,
            gt_comp,
            zones,
            bg_color_01=bg_color_01,
            pred_alpha_01=pred_alpha,
            rgb_thresh=rgb_thresh,
        )
        acc["free_contam"].append(fs["freespace_contamination_ratio"])
        acc["free_l1"].append(fs["freespace_energy_l1"])
        acc["collar_haze"].append(fs["collar_haze_ratio"])
        acc["collar_l1"].append(fs["collar_l1_255"])

        pred_seq.append(pred_comp)
        gt_seq.append(gt_comp)
        mask_seq.append(fg_in)

    temp = compute_temporal_metrics(
        pred_seq, gt_seq, mask_seq, lpips_eval=lpips_eval,
        flow_cache=flow_cache, gt_lpips_cache=gt_lpips_cache,
    )

    # Optional GT-free novel-view sweep stability
    sweep_temp: Dict[str, float] = {}
    if sweep_subdir:
        sdir = pred_dir / sweep_subdir
        if sdir.is_dir():
            sfiles = sorted(sdir.glob("*.png"))
            if max_frames > 0:
                sfiles = sfiles[:max_frames]
            if len(sfiles) >= 3:
                s_imgs = [load_rgb_and_alpha(p, bg_color_01)[0] for p in sfiles]
                sweep_temp = compute_temporal_metrics(s_imgs, None, None, lpips_eval=lpips_eval)

    def _mean(key: str) -> float:
        vals = [v for v in acc[key] if not math.isnan(v)]
        return float(np.mean(vals)) if vals else float("nan")

    def _opt_mean(key: str) -> Optional[float]:
        vals = [v for v in acc[key] if not math.isnan(v)]
        return float(np.mean(vals)) if vals else None

    fg_psnr_m = _mean("fg_psnr")
    fg_shift_m = _mean("fg_shift_psnr")
    sharp_ratio = _mean("sharp_pred") / max(1e-6, _mean("sharp_gt"))
    hf_ratio = _mean("hf_pred") / max(1e-6, _mean("hf_gt"))
    fg_ssim_m = _mean("fg_ssim")
    fg_lpips_m = _opt_mean("fg_lpips")
    free_contam_m = _mean("free_contam")
    t_accel = temp.get("temporal_accel_flicker_255")

    comp = relaxed_reference_avatar_score(
        fg_ssim=fg_ssim_m,
        fg_lpips=fg_lpips_m,
        sharp_ratio=sharp_ratio,
        freespace_contam=free_contam_m,
        temporal_flicker_255=t_accel,
    )

    return MethodSummary(
        method=name,
        num_frames=len(pairs),
        psnr_full_db=round(_mean("psnr_full"), 3),
        psnr_masked_250_db=round(_mean("psnr_250"), 3),
        ssim_masked_db=round(_mean("ssim_250"), 4),
        lpips_full=round(_opt_mean("lpips_full"), 4) if _opt_mean("lpips_full") is not None else None,
        fg_eroded_psnr_db=round(fg_psnr_m, 3),
        fg_shift_tolerant_psnr_db=round(fg_shift_m, 3),
        alignment_psnr_gain_db=round(fg_shift_m - fg_psnr_m, 3),
        fg_eroded_ssim=round(fg_ssim_m, 4),
        fg_eroded_lpips=round(fg_lpips_m, 4) if fg_lpips_m is not None else None,
        fg_sharpness_ratio=round(sharp_ratio, 4),
        fg_hf_laplacian_ratio=round(hf_ratio, 4),
        freespace_contamination_ratio=round(free_contam_m, 5),
        freespace_energy_l1=round(_mean("free_l1"), 6),
        collar_haze_ratio=round(_mean("collar_haze"), 5),
        collar_l1_255=round(_mean("collar_l1"), 3),
        temporal_residual_l1_255=round(temp["temporal_residual_l1_255"], 3) if "temporal_residual_l1_255" in temp else None,
        temporal_accel_flicker_255=round(t_accel, 3) if t_accel is not None else None,
        temporal_flow_warp_l1_255=round(temp["temporal_flow_warp_l1_255"], 3) if "temporal_flow_warp_l1_255" in temp else None,
        temporal_lpips_jitter=round(temp["temporal_lpips_jitter"], 5) if "temporal_lpips_jitter" in temp else None,
        sweep_flow_warp_l1_255=round(sweep_temp["temporal_flow_warp_l1_255"], 3) if "temporal_flow_warp_l1_255" in sweep_temp else None,
        sweep_accel_flicker_255=round(sweep_temp["temporal_accel_flicker_255"], 3) if "temporal_accel_flicker_255" in sweep_temp else None,
        sweep_lpips_step=round(sweep_temp["temporal_lpips_jitter"], 5) if "temporal_lpips_jitter" in sweep_temp else None,
        relaxed_composite_score=round(comp, 2),
    )


# ---------------------------------------------------------------------------
# Synthetic Controlled Self-Test (--mock)
# ---------------------------------------------------------------------------


def run_mock_demo(use_lpips: bool = False) -> List[MethodSummary]:
    """Generate a synthetic 8-frame talking-head sequence demonstrating PSNR inversion.

    Three candidates are compared against sharp moving synthetic head GT:
    - `blurry_aligned`: heavy Gaussian blur (sigma=2.5) perfectly pixel-aligned -> HIGH PSNR, poor sharpness
    - `sharp_micro_shift`: sharp 1.5-px shifted avatar (clean contour, stable) -> LOWER raw PSNR, HIGH shift-tolerant PSNR & perceptual score
    - `floater_flicker`: aligned but contaminated with free-space floaters + frame-to-frame shimmer
    """
    import tempfile

    rng = np.random.default_rng(42)
    h, w, n_frames = 256, 256, 8
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    with tempfile.TemporaryDirectory(prefix="qa_mock_") as tmp:
        root = Path(tmp)
        gt_dir = root / "gt"
        dirs = {
            "blurry_aligned": root / "blurry_aligned",
            "sharp_micro_shift": root / "sharp_micro_shift",
            "floater_flicker": root / "floater_flicker",
        }
        gt_dir.mkdir()
        for d in dirs.values():
            d.mkdir()

        for t in range(n_frames):
            cx = w * 0.5 + 3.0 * math.sin(t * 0.6)
            cy = h * 0.5 + 2.0 * math.cos(t * 0.5)
            rad = ((xx - cx) / 55.0) ** 2 + ((yy - cy) / 72.0) ** 2
            alpha = np.clip((1.05 - rad) * 12.0, 0.0, 1.0)

            # High-frequency facial features: fine glasses rim + eyebrows + skin texture
            img = np.zeros((h, w, 3), dtype=np.float32)
            img[..., 0] = 195 + 18 * np.sin((xx - cx) * 0.35) * np.cos((yy - cy) * 0.35)
            img[..., 1] = 148 + 14 * np.sin((xx - cx) * 0.35) * np.cos((yy - cy) * 0.35)
            img[..., 2] = 128 + 10 * np.cos((yy - cy) * 0.45)
            # Crisp 2px dark glasses rim (classic high-contrast edge that breaks MSE on 1px shift)
            eye_l = np.abs(np.hypot((xx - (cx - 20)) / 15.0, (yy - (cy - 10)) / 10.0) - 1.0) < 0.14
            eye_r = np.abs(np.hypot((xx - (cx + 20)) / 15.0, (yy - (cy - 10)) / 10.0) - 1.0) < 0.14
            mouth = (np.abs(yy - (cy + 26)) < 3.0) & (np.abs(xx - cx) < 18.0)
            img[eye_l | eye_r] = np.array([25.0, 25.0, 28.0])
            img[mouth] = np.array([175.0, 75.0, 82.0])

            rgba = np.dstack([np.clip(img, 0, 255), np.clip(alpha * 255.0, 0, 255)]).astype(np.uint8)
            Image.fromarray(rgba).save(gt_dir / f"{t:05d}.png")

            gt_black = composite_on_bg(img, alpha, (0.0, 0.0, 0.0), hard_threshold=250.0 / 255.0)

            # 1. Blurry aligned baseline
            blur = cv2.GaussianBlur(gt_black, (0, 0), sigmaX=2.2)
            Image.fromarray(np.clip(blur, 0, 255).astype(np.uint8)).save(dirs["blurry_aligned"] / f"{t:05d}.png")

            # 2. Sharp avatar with 2px micro-shift (natural, crisp, clean contour, temporally smooth)
            M = np.float32([[1, 0, 2.0], [0, 1, 1.0]])
            shifted = cv2.warpAffine(gt_black, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
            Image.fromarray(np.clip(shifted, 0, 255).astype(np.uint8)).save(dirs["sharp_micro_shift"] / f"{t:05d}.png")

            # 3. Floater + temporal flicker baseline
            fl = gt_black.copy()
            # Add free-space semi-transparent floaters outside head + frame-to-frame shimmer
            floater_mask = (rad > 1.55) & (rad < 2.2) & ((np.sin(xx * 0.25 + t) * np.cos(yy * 0.25)) > 0.45)
            fl[floater_mask] = np.array([42.0, 38.0, 40.0])
            flicker = rng.normal(0.0, 9.0, size=fl.shape).astype(np.float32) * (alpha[..., None] > 0.5)
            fl = np.clip(fl + flicker, 0, 255)
            Image.fromarray(fl.astype(np.uint8)).save(dirs["floater_flicker"] / f"{t:05d}.png")

        lp = OptionalLPIPS(net="alex", enabled=use_lpips)
        results = [
            evaluate_method(name, d, gt_dir, lpips_eval=lp)
            for name, d in dirs.items()
        ]
    return results


# ---------------------------------------------------------------------------
# CLI & Markdown Table Formatting
# ---------------------------------------------------------------------------


def format_markdown_table(summaries: Sequence[MethodSummary]) -> str:
    has_sweep = any(s.sweep_flow_warp_l1_255 is not None for s in summaries)
    headers = [
        "Method", "N", "PSNR(250)", "FG-PSNR", "Shift-PSNR", "ΔAlign",
        "FG-SSIM", "FG-LPIPS", "SharpRatio", "HF-LapRatio",
        "FreeContam%", "CollarHaze%", "tAccel↓", "WarpL1↓",
    ]
    if has_sweep:
        headers += ["SweepWarp↓", "SweepAccel↓"]
    headers.append("CompScore↑")
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for s in summaries:
        lp = "-" if s.fg_eroded_lpips is None else f"{s.fg_eroded_lpips:.4f}"
        ta = "-" if s.temporal_accel_flicker_255 is None else f"{s.temporal_accel_flicker_255:.2f}"
        wf = "-" if s.temporal_flow_warp_l1_255 is None else f"{s.temporal_flow_warp_l1_255:.2f}"
        row = (
            f"| {s.method} | {s.num_frames} | {s.psnr_masked_250_db:.2f} | "
            f"{s.fg_eroded_psnr_db:.2f} | {s.fg_shift_tolerant_psnr_db:.2f} | "
            f"+{s.alignment_psnr_gain_db:.2f} | {s.fg_eroded_ssim:.4f} | {lp} | "
            f"{s.fg_sharpness_ratio:.3f} | {s.fg_hf_laplacian_ratio:.3f} | "
            f"{s.freespace_contamination_ratio * 100:.3f}% | {s.collar_haze_ratio * 100:.2f}% | "
            f"{ta} | {wf} | "
        )
        if has_sweep:
            sw = "-" if s.sweep_flow_warp_l1_255 is None else f"{s.sweep_flow_warp_l1_255:.2f}"
            sa = "-" if s.sweep_accel_flicker_255 is None else f"{s.sweep_accel_flicker_255:.2f}"
            row += f"{sw} | {sa} | "
        row += f"**{s.relaxed_composite_score:.2f}** |"
        lines.append(row)
    return "\n".join(lines)


def parse_named_dirs(items: Sequence[str]) -> List[Tuple[str, Path]]:
    out: List[Tuple[str, Path]] = []
    for item in items:
        if "=" in item:
            name, path = item.split("=", 1)
            out.append((name.strip(), Path(path.strip())))
        else:
            p = Path(item)
            out.append((p.name, p))
    return out


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Region-decoupled & temporal perceptual metrics for 3DGS avatars.")
    p.add_argument("--mock", action="store_true", help="Run controlled synthetic self-test proving PSNR inversion.")
    p.add_argument("--gt-dir", type=Path, default=None, help="Directory of GT RGBA/RGB PNG frames.")
    p.add_argument("--pred-dirs", nargs="+", default=None, help="Render directories (name=/path or /path).")
    p.add_argument("--sweep-subdir", type=str, default=None, help="Optional novel-view sweep subdir inside each pred dir.")
    p.add_argument("--bg-color", type=str, default="0,0,0", help="Render background RGB in [0,1], e.g. '0,0,0'.")
    p.add_argument("--erode-px", type=int, default=4, help="Foreground mask erosion radius (pixels).")
    p.add_argument("--dilate-px", type=int, default=6, help="Free-space mask dilation radius (pixels).")
    p.add_argument("--max-shift", type=int, default=2, help="Search radius (pixels) for shift-tolerant PSNR.")
    p.add_argument("--rgb-thresh", type=float, default=8.0, help="Residual RGB threshold (0-255) for RGB-mode floaters.")
    p.add_argument("--max-frames", type=int, default=-1, help="Max frames to evaluate (-1 = all).")
    p.add_argument("--start-frame", type=int, default=0, help="Starting frame offset in matched sequence.")
    p.add_argument("--stride", type=int, default=1, help="Frame sampling stride.")
    p.add_argument("--lpips-net", choices=("alex", "vgg"), default="alex", help="LPIPS backbone.")
    p.add_argument("--no-lpips", action="store_true", help="Disable LPIPS computation.")
    p.add_argument("--out", type=Path, default=None, help="Optional output JSON path.")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.mock:
        summaries = run_mock_demo(use_lpips=not args.no_lpips)
    else:
        if args.gt_dir is None or not args.pred_dirs:
            raise SystemExit("[error] Specify either --mock or both --gt-dir and --pred-dirs.")
        bg = tuple(float(x) for x in args.bg_color.split(","))
        if len(bg) != 3:
            raise SystemExit("[error] --bg-color must have 3 comma-separated floats.")
        lp = OptionalLPIPS(net=args.lpips_net, enabled=not args.no_lpips)
        flow_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        gt_lpips_cache: Dict[int, float] = {}
        summaries = []
        for name, pdir in parse_named_dirs(args.pred_dirs):
            print(f"[eval] {name} <- {pdir}", file=sys.stderr, flush=True)
            summaries.append(
                evaluate_method(
                    name,
                    pdir,
                    args.gt_dir,
                    sweep_subdir=args.sweep_subdir,
                    bg_color_01=bg,  # type: ignore[arg-type]
                    erode_px=args.erode_px,
                    dilate_px=args.dilate_px,
                    max_shift=args.max_shift,
                    rgb_thresh=args.rgb_thresh,
                    max_frames=args.max_frames,
                    start_frame=args.start_frame,
                    frame_stride=args.stride,
                    lpips_eval=lp,
                    flow_cache=flow_cache,
                    gt_lpips_cache=gt_lpips_cache,
                )
            )

    print(format_markdown_table(summaries))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {"summaries": [asdict(s) for s in summaries]}
        args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved JSON report -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
