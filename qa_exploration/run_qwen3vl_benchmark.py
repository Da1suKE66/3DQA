#!/usr/bin/env python3
"""Run real zero-shot Qwen3-VL-8B-Instruct benchmark on 6 Live3DGSAvatar render models.

Loads Qwen3-VL-8B-Instruct ONCE on GPU and runs:
  1. Single-forward 1-9 token expectation scoring (NR + per-frame Ref-Cue RR + bounded-gate fusion)
     across `overall`, `hf_detail`, and `edge_cleanliness` on 8 dynamic frames (frontal + side yaw).
  2. Large-angle `sweep` (NR) scoring across `overall`, `geometry`, and `edge_cleanliness`
     (5 viewpoints spanning extreme left/right yaw).
  3. All-pairs position-debiased 2AFC pairwise tournament + Bradley-Terry ranking across all 6
     methods (both NR and Ref-Cue RR), reporting `position_bias_gap` diagnostics.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Ensure local module import works when invoked from any cwd
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from vlm_qa_evaluator import (
    HuggingFaceQwenVLBackend,
    VLM3DGSQualityEvaluator,
    bounded_ref_cue_fusion,
    load_pil_images,
)


def parse_named_dirs(items: Sequence[str]) -> List[Tuple[str, Path]]:
    out: List[Tuple[str, Path]] = []
    for item in items:
        if "=" in item:
            k, v = item.split("=", 1)
            out.append((k.strip(), Path(v.strip())))
        else:
            p = Path(item)
            out.append((p.name, p))
    return out


def main() -> int:
    p = argparse.ArgumentParser(description="Real Qwen3-VL-8B-Instruct 3DGS Avatar QA Benchmark.")
    p.add_argument("--model-id", required=True, help="Local path or HF repo ID for Qwen3-VL.")
    p.add_argument("--lora-path", default=None, help="Optional PEFT LoRA adapter.")
    p.add_argument("--gt-dir", type=Path, required=True, help="GT RGBA images directory.")
    p.add_argument("--pred-dirs", nargs="+", required=True, help="name=/path/to/renders ...")
    p.add_argument(
        "--frame-names",
        nargs="+",
        default=[
            "00085.png",
            "00100.png",
            "00114.png",
            "00119.png",
            "00134.png",
            "00150.png",
            "00165.png",
            "00180.png",
        ],
        help="Exact filenames to evaluate across test views (covering frontal + side yaw).",
    )
    p.add_argument("--sweep-views", type=int, default=5, help="Evenly sampled sweep views per method.")
    p.add_argument("--device-map", default="cuda:0", help="Device map (default cuda:0 for single 4090).")
    p.add_argument("--max-size", type=int, default=512, help="Max image side in pixels.")
    p.add_argument("--out", type=Path, required=True, help="Output JSON path.")
    args = p.parse_args()

    t0 = time.time()
    named = parse_named_dirs(args.pred_dirs)
    print(f"[1/4] Loading model {args.model_id} on {args.device_map} ...", flush=True)
    backend = HuggingFaceQwenVLBackend(
        model_id=args.model_id,
        lora_path=args.lora_path,
        dtype="bfloat16",
        device_map=args.device_map,
    )
    evaluator = VLM3DGSQualityEvaluator(backend, temperature=1.0)
    print(f"      Model loaded in {time.time() - t0:.1f}s.", flush=True)

    # Load GT & predicted test frames
    gt_paths = [args.gt_dir / fn for fn in args.frame_names]
    gt_imgs = load_pil_images(gt_paths, max_size=args.max_size)

    method_imgs: Dict[str, List[Any]] = {}
    for name, pdir in named:
        method_imgs[name] = load_pil_images([pdir / fn for fn in args.frame_names], max_size=args.max_size)

    # ------------------------------------------------------------------
    # Part 1: Single-forward 1-9 Expected Scoring (NR + per-frame Ref-Cue)
    # ------------------------------------------------------------------
    print(f"[2/4] Scoring {len(named)} methods + GT_real on {len(args.frame_names)} test frames ...", flush=True)
    t1 = time.time()
    score_dims = ("overall", "hf_detail", "edge_cleanliness")
    single_scores: Dict[str, Any] = {}

    all_to_score: List[Tuple[str, List[Any]]] = [("GT_real", gt_imgs)] + list(method_imgs.items())
    for m_name, imgs in all_to_score:
        per_dim_acc: Dict[str, Dict[str, List[float]]] = {
            d: {"nr": [], "rr_raw": [], "fused": [], "entropy": [], "mass": []}
            for d in score_dims
        }
        for f_idx, im in enumerate(imgs):
            ref_im = None if m_name == "GT_real" else gt_imgs[f_idx]
            res = evaluator.score_images(
                [im],
                dimensions=score_dims,
                ref_image=ref_im,
                pack_grid=False,
            )
            for d in score_dims:
                per_dim_acc[d]["nr"].append(res[d]["nr_score"])
                per_dim_acc[d]["entropy"].append(res[d]["nr_entropy"])
                per_dim_acc[d]["mass"].append(res[d]["digit_mass_ratio"])
                if "rr_raw_score" in res[d]:
                    per_dim_acc[d]["rr_raw"].append(res[d]["rr_raw_score"])
                    per_dim_acc[d]["fused"].append(res[d]["final_score"])

        summary_m: Dict[str, Any] = {}
        for d in score_dims:
            nr_mean = float(np.mean(per_dim_acc[d]["nr"]))
            entry: Dict[str, Any] = {
                "nr_mean": round(nr_mean, 4),
                "nr_std": round(float(np.std(per_dim_acc[d]["nr"])), 4),
                "nr_entropy": round(float(np.mean(per_dim_acc[d]["entropy"])), 4),
                "digit_mass_ratio": round(float(np.mean(per_dim_acc[d]["mass"])), 5),
            }
            if per_dim_acc[d]["rr_raw"]:
                rr_mean = float(np.mean(per_dim_acc[d]["rr_raw"]))
                entry["rr_raw_mean"] = round(rr_mean, 4)
                entry["fused_mean"] = round(float(np.mean(per_dim_acc[d]["fused"])), 4)
                entry["fused_global"] = round(bounded_ref_cue_fusion(nr_mean, rr_mean), 4)
            summary_m[d] = entry
        single_scores[m_name] = summary_m
        ov = summary_m["overall"]
        hf = summary_m["hf_detail"]
        ed = summary_m["edge_cleanliness"]
        print(
            f"      {m_name:15s} | NR overall={ov['nr_mean']:.3f} hf={hf['nr_mean']:.3f} edge={ed['nr_mean']:.3f} "
            f"| RR overall={ov.get('rr_raw_mean', float('nan')):.3f} fused={ov.get('fused_mean', float('nan')):.3f} "
            f"| mass={ov['digit_mass_ratio']:.4f}",
            flush=True,
        )
    print(f"      Single scoring done in {time.time() - t1:.1f}s.", flush=True)

    # ------------------------------------------------------------------
    # Part 2: Large-angle sweep evaluation (NR: overall, geometry, edge_cleanliness)
    # ------------------------------------------------------------------
    print(f"[3/4] Scoring large-angle sweep views ({args.sweep_views} views/method) ...", flush=True)
    t2 = time.time()
    sweep_dims = ("overall", "geometry", "edge_cleanliness")
    sweep_scores: Dict[str, Any] = {}
    sweep_picked_names: List[str] = []
    for name, pdir in named:
        sdir = pdir / "sweep"
        if not sdir.is_dir():
            continue
        sfiles = sorted(sdir.glob("*.png"))
        if not sfiles:
            continue
        pick = np.linspace(0, len(sfiles) - 1, min(args.sweep_views, len(sfiles))).round().astype(int).tolist()
        if not sweep_picked_names:
            sweep_picked_names = [sfiles[i].name for i in pick]
        s_imgs = load_pil_images([sfiles[i] for i in pick], max_size=args.max_size)
        res = evaluator.score_images(s_imgs, dimensions=sweep_dims, ref_image=None, pack_grid=False)
        sweep_scores[name] = {
            d: {
                "nr_mean": res[d]["nr_score"],
                "nr_entropy": res[d]["nr_entropy"],
                "digit_mass_ratio": res[d]["digit_mass_ratio"],
            }
            for d in sweep_dims
        }
        print(
            f"      sweep {name:15s} | overall={res['overall']['nr_score']:.3f} "
            f"geom={res['geometry']['nr_score']:.3f} edge={res['edge_cleanliness']['nr_score']:.3f}",
            flush=True,
        )
    print(f"      Sweep scoring done in {time.time() - t2:.1f}s.", flush=True)

    # ------------------------------------------------------------------
    # Part 3: Position-Debiased Pairwise 2AFC Tournament (NR and Ref-Cue RR)
    # ------------------------------------------------------------------
    print(f"[4/4] Running position-debiased 2AFC tournaments (NR + Ref-Cue RR) ...", flush=True)
    t3 = time.time()
    tourney_nr = evaluator.tournament(method_imgs, ref_images=None)
    t4 = time.time()
    print(f"      NR 2AFC done in {t4 - t3:.1f}s. Ranking: {[r['method'] for r in tourney_nr['ranking']]}", flush=True)
    tourney_rr = evaluator.tournament(method_imgs, ref_images=gt_imgs)
    t5 = time.time()
    print(f"      RR 2AFC done in {t5 - t4:.1f}s. Ranking: {[r['method'] for r in tourney_rr['ranking']]}", flush=True)

    payload = {
        "model_id": args.model_id,
        "lora_path": args.lora_path,
        "frame_names": args.frame_names,
        "sweep_frame_names": sweep_picked_names,
        "elapsed_seconds": round(time.time() - t0, 2),
        "single_scores": single_scores,
        "sweep_scores": sweep_scores,
        "tournament_nr": tourney_nr,
        "tournament_rr": tourney_rr,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full Qwen3-VL benchmark -> {args.out} (total {time.time() - t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
