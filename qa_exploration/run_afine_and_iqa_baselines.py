#!/usr/bin/env python3
"""Evaluate A-FINE (All / Fidelity / Naturalness), DISTS, and TOPIQ-Face on 3DGS Avatar renders.

Uses official PyIQA (>=0.1.17) A-FINE integration (CVPR 2025, arXiv:2503.11221):
  - afine_all_scale (0-100, lower is better)
  - afine_all       (raw D = F + exp(k*(N_ref - N_dis))*N_dis, lower is better)
  - afine_fr        (fidelity F(ref, dis), lower is better)
  - afine_nr        (naturalness N(dis), lower is better)
  - dists           (classic DISTS, lower is better)
  - topiq_nr-face   (face-specific NR-IQA, higher is better)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyiqa
import torch
from PIL import Image


def load_tensor_rgb(path: Path, bg_01: Tuple[float, float, float] = (0.0, 0.0, 0.0)) -> torch.Tensor:
    """Load RGB/RGBA image as [1, 3, H, W] float32 tensor in [0, 1]."""
    arr = np.asarray(Image.open(path))
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    rgb = arr[..., :3].astype(np.float32) / 255.0
    if arr.shape[2] == 4:
        mask = (arr[..., 3] > 250)[..., None]
        bg = np.asarray(bg_01, dtype=np.float32).reshape(1, 1, 3)
        rgb = np.where(mask, rgb, bg)
    return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).contiguous()


def parse_named_dirs(items: Sequence[str]) -> List[Tuple[str, Path]]:
    out = []
    for item in items:
        if "=" in item:
            k, v = item.split("=", 1)
            out.append((k.strip(), Path(v.strip())))
        else:
            p = Path(item)
            out.append((p.name, p))
    return out


def main() -> int:
    p = argparse.ArgumentParser(description="Run A-FINE, DISTS, and TOPIQ-Face on Live3DGSAvatar renders.")
    p.add_argument("--gt-dir", type=Path, required=True)
    p.add_argument("--pred-dirs", nargs="+", required=True)
    p.add_argument("--start-frame", type=int, default=85)
    p.add_argument("--max-frames", type=int, default=100)
    p.add_argument("--stride", type=int, default=2, help="Frame stride (default 2 -> 50 frames in ~15s).")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    metrics = {
        "afine_scale": pyiqa.create_metric("afine_all_scale", device=device),
        "afine_raw": pyiqa.create_metric("afine_all", device=device),
        "afine_fr": pyiqa.create_metric("afine_fr", device=device),
        "afine_nr": pyiqa.create_metric("afine_nr", device=device),
        "dists": pyiqa.create_metric("dists", device=device),
        "topiq_face": pyiqa.create_metric("topiq_nr-face", device=device),
    }

    gt_files = sorted(args.gt_dir.glob("*.png"))
    sel_gt = gt_files[args.start_frame : args.start_frame + args.max_frames : args.stride]
    if not sel_gt:
        raise SystemExit(f"No GT images found in {args.gt_dir}")

    # Also compute GT self-naturalness & GT TOPIQ-Face for calibration reference
    gt_tensors: Dict[str, torch.Tensor] = {}
    gt_nr_vals, gt_topiq_vals = [], []
    with torch.no_grad():
        for gp in sel_gt:
            t = load_tensor_rgb(gp).to(device)
            gt_tensors[gp.name] = t
            gt_nr_vals.append(float(metrics["afine_nr"](t.clone()).item()))
            try:
                gt_topiq_vals.append(float(metrics["topiq_face"](t.clone()).item()))
            except Exception:
                pass

    results = []
    results.append({
        "method": "GT_real",
        "num_frames": len(sel_gt),
        "afine_scale_down": 0.0,
        "afine_raw_down": None,
        "afine_fr_down": 0.0,
        "afine_nr_down": round(float(np.mean(gt_nr_vals)), 4),
        "dists_down": 0.0,
        "topiq_face_up": round(float(np.mean(gt_topiq_vals)), 4) if gt_topiq_vals else None,
    })

    for name, pdir in parse_named_dirs(args.pred_dirs):
        acc: Dict[str, List[float]] = {k: [] for k in metrics}
        with torch.no_grad():
            for gp in sel_gt:
                pp = pdir / gp.name
                if not pp.is_file():
                    continue
                pred_t = load_tensor_rgb(pp).to(device)
                gt_t = gt_tensors[gp.name]
                acc["afine_scale"].append(float(metrics["afine_scale"](pred_t.clone(), gt_t.clone()).item()))
                acc["afine_raw"].append(float(metrics["afine_raw"](pred_t.clone(), gt_t.clone()).item()))
                acc["afine_fr"].append(float(metrics["afine_fr"](pred_t.clone(), gt_t.clone()).item()))
                acc["afine_nr"].append(float(metrics["afine_nr"](pred_t.clone()).item()))
                acc["dists"].append(float(metrics["dists"](pred_t.clone(), gt_t.clone()).item()))
                try:
                    acc["topiq_face"].append(float(metrics["topiq_face"](pred_t.clone()).item()))
                except Exception:
                    pass
        results.append({
            "method": name,
            "num_frames": len(acc["afine_scale"]),
            "afine_scale_down": round(float(np.mean(acc["afine_scale"])), 3),
            "afine_raw_down": round(float(np.mean(acc["afine_raw"])), 4),
            "afine_fr_down": round(float(np.mean(acc["afine_fr"])), 4),
            "afine_nr_down": round(float(np.mean(acc["afine_nr"])), 4),
            "dists_down": round(float(np.mean(acc["dists"])), 4),
            "topiq_face_up": round(float(np.mean(acc["topiq_face"])), 4) if acc["topiq_face"] else None,
        })

    headers = ["Method", "N", "A-FINE(0-100)↓", "A-FINE(raw)↓", "Fidelity F↓", "Natural N↓", "DISTS↓", "TOPIQ-Face↑"]
    print("| " + " | ".join(headers) + " |")
    print("|" + "|".join(["---"] * len(headers)) + "|")
    for r in results:
        raw_s = "-" if r["afine_raw_down"] is None else f"{r['afine_raw_down']:.4f}"
        tf_s = "-" if r["topiq_face_up"] is None else f"{r['topiq_face_up']:.4f}"
        print(
            f"| {r['method']} | {r['num_frames']} | {r['afine_scale_down']:.3f} | "
            f"{raw_s} | {r['afine_fr_down']:.4f} | {r['afine_nr_down']:.4f} | "
            f"{r['dists_down']:.4f} | {tf_s} |"
        )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
