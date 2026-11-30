#!/usr/bin/env python3
"""VLM-based 3DGS / Avatar Quality Assessment prototype evaluator.

Implements a modular HuggingFace Qwen3-VL / Qwen2.5-VL evaluation engine uniting:
1. Single-forward 1-9 digit token probability expectation scoring (Q-3DGS paradigm):
       p_k = softmax(z_{t_k} / tau),   S = sum_{k=1}^9 k * p_k
   alongside Shannon entropy H(p) and digit probability mass health diagnostics.
2. Reference-Flexible `Ref-Cue` mode (3DGSV-Assessor + A-FINE relaxed-reference paradigm):
   - No-Reference (NR) mode on single frame, multi-view strip, or trajectory sequence
   - Reduced-Reference (RR) mode accepting sparse captured real view(s) with bounded-gate
     fusion S_RR = S_NR + g_max * tanh(gamma * Delta_RR) and A-FINE naturalness-fidelity prompt.
3. Position-Debiased Pairwise Preference Comparator (2AFC Judge) + Bradley-Terry MLE Solver:
   - Evaluates both (A, B) and swapped (B, A) orderings in single forward passes to cancel
     VLM order bias, reporting debiased P(A > B) and `position_bias_gap`.
   - Aggregates all-pairs win probabilities across N candidate models into continuous
     Bradley-Terry perceptual quality ratings.
4. Closed-Form Readout Calibration helper (inspired by Weisi Lin et al., `Lost in Read-out`,
   arXiv:2611.22564): lightweight ridge regression edit on VLM final-layer representations to
   correct zero-shot sharpness under-weighting without full-model catastrophic forgetting.
5. LoRA adapter support (LLM-only or dual Vision+LLM LoRA via `peft`).

Usage examples:
  # End-to-end mock verification (no 16GB checkpoint download needed)
  python qa_exploration/vlm_qa_evaluator.py --mock

  # Real zero-shot or LoRA-tuned Qwen3-VL single-score evaluation (multi-view / trajectory)
  python qa_exploration/vlm_qa_evaluator.py score \
      --model-id Qwen/Qwen3-VL-8B-Instruct \
      --lora-path /path/to/q3dgs_lora \
      --images /path/to/renders/syncfix/00000.png /path/to/renders/syncfix/00050.png \
      --ref-image /path/to/gt/00000.png \
      --dimensions overall geometry hf_detail edge_cleanliness

  # Real position-debiased pairwise tournament across multiple 3DGS avatar methods
  python qa_exploration/vlm_qa_evaluator.py pairwise \
      --model-id Qwen/Qwen3-VL-8B-Instruct \
      --methods base=/path/to/renders/repo_base syncfix=/path/to/renders/syncfix \
      --ref-dir /path/to/datasets/test/images --num-frames 8
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Prompt Templates (Q-3DGS + A-FINE Relaxed-Reference + Avatar Multi-Axis)
# ---------------------------------------------------------------------------

DIMENSION_PROMPTS: Dict[str, str] = {
    "overall": (
        "Evaluate the overall perceptual visual quality of this 3D Gaussian Splatting "
        "head avatar rendering as a human viewer in a video call would judge it. Consider "
        "facial realism, sharpness of eyes/glasses/lips/hair, geometric plausibility, "
        "and absence of floating artifacts or haze."
    ),
    "geometry": (
        "Evaluate strictly the 3D geometric integrity and structural plausibility of this "
        "3DGS avatar view. Penalize holes, ear/jaw distortion, needle-like Gaussian stretching, "
        "and broken contours."
    ),
    "hf_detail": (
        "Evaluate the naturalness and crispness of high-frequency facial details (eyes, "
        "eyelashes, eyeglasses rims, teeth, hair strands, skin micro-texture). Penalize "
        "over-smoothing and wax-like blur; reward natural sharp structure."
    ),
    "edge_cleanliness": (
        "Evaluate silhouette and free-space cleanliness around the head, hair, and shoulders. "
        "Strongly penalize semi-transparent dark/gray haze, ghostly halos, or detached "
        "floating Gaussians outside the subject contour."
    ),
    "temporal_consistency": (
        "Evaluate temporal and multi-view stability across these consecutive rendered frames. "
        "Penalize flickering, popping Gaussians, shimmering highlights, or sudden geometry jumps."
    ),
}

REF_CUE_ADDENDUM = (
    "A real reference photo of the same person is also provided as a sparse identity and "
    "appearance anchor (possibly at a slightly different expression/angle or imperfect "
    "camera sharpness). Follow a relaxed-reference principle: preserve identity and true "
    "facial structure, but do NOT penalize slight pixel misalignment or legitimately cleaner "
    "and sharper natural detail."
)

SCORE_SUFFIX = (
    " Rate the quality on an integer scale from 1 (severely degraded) to 9 (photorealistic "
    "and artifact-free). Respond with a SINGLE digit from 1 to 9 only."
)

PAIRWISE_PROMPT_TEMPLATE = (
    "You are an expert perceptual quality judge for 3D Gaussian Splatting dynamic head avatars. "
    "Compare Candidate A and Candidate B shown above "
    "on {criterion}. {ref_note}"
    "Prioritize human-perceived realism, crispness of eyes/glasses/hair, geometric integrity, "
    "and clean contours without free-space haze over raw pixel smoothing. "
    "Which candidate has better perceptual quality? Respond with ONLY a single letter: A or B."
)


# ---------------------------------------------------------------------------
# Mathematical Utilities: Token Expectation, Ref-Cue Gate, Bradley-Terry MLE
# ---------------------------------------------------------------------------


@dataclass
class DigitScoreResult:
    dimension: str
    expected_score: float
    std: float
    entropy: float
    digit_probs: Dict[str, float]
    digit_mass_ratio: float
    mode: str  # "NR" or "RR"


@dataclass
class PairwiseComparisonResult:
    method_a: str
    method_b: str
    prob_a_beats_b: float
    prob_fwd: float
    prob_rev: float
    position_bias_gap: float
    winner: str


def compute_digit_expectation(
    digit_logits: np.ndarray,
    *,
    full_logsumexp: Optional[float] = None,
    temperature: float = 1.0,
    dimension: str = "overall",
    mode: str = "NR",
) -> DigitScoreResult:
    """Compute Q-3DGS 1-9 digit probability expectation and uncertainty statistics."""
    logits = np.asarray(digit_logits, dtype=np.float64)
    if logits.shape != (9,):
        raise ValueError(f"Expected 9 logits for digits '1'..'9', got shape {logits.shape}")
    scaled = logits / max(float(temperature), 1e-6)
    m = float(np.max(scaled))
    exps = np.exp(scaled - m)
    probs = exps / float(np.sum(exps))
    digits = np.arange(1, 10, dtype=np.float64)
    mean = float(np.sum(digits * probs))
    var = float(np.sum(((digits - mean) ** 2) * probs))
    entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
    if full_logsumexp is not None:
        digit_lse = float(m + math.log(float(np.sum(exps))))
        # Mass ratio evaluated at temperature=1 when full_logsumexp is raw
        raw_m = float(np.max(logits))
        raw_lse = raw_m + math.log(float(np.sum(np.exp(logits - raw_m))))
        mass_ratio = float(min(1.0, math.exp(raw_lse - full_logsumexp)))
    else:
        mass_ratio = 1.0
    return DigitScoreResult(
        dimension=dimension,
        expected_score=round(mean, 4),
        std=round(math.sqrt(max(0.0, var)), 4),
        entropy=round(entropy, 4),
        digit_probs={str(k): round(float(p), 5) for k, p in zip(range(1, 10), probs)},
        digit_mass_ratio=round(mass_ratio, 5),
        mode=mode,
    )


def bounded_ref_cue_fusion(
    score_nr: float,
    score_rr: Optional[float],
    *,
    g_max: float = 1.0,
    gamma: float = 0.75,
) -> float:
    """Bounded-gate reference-flexible fusion inspired by 3DGSV-Assessor (arXiv:2611.04498).

    Safely falls back to `score_nr` when no reference cue is provided, and caps the
    reference-induced correction within [-g_max, +g_max] via tanh gating so misaligned or
    imperfect reference views cannot destabilize predictions.
    """
    if score_rr is None:
        return float(score_nr)
    delta = float(score_rr) - float(score_nr)
    fused = float(score_nr) + float(g_max) * math.tanh(float(gamma) * delta)
    return float(np.clip(fused, 1.0, 9.0))


def fit_bradley_terry(
    methods: Sequence[str],
    win_matrix: np.ndarray,
    *,
    max_iter: int = 500,
    tol: float = 1e-8,
    prior_strength: float = 1e-3,
) -> Dict[str, float]:
    """Fit zero-mean Bradley-Terry log-strengths from soft pairwise win probabilities.

    Args:
        methods: Ordered list of M method names.
        win_matrix: [M, M] matrix where entry (i, j) is soft win count / probability P(i > j).
            Diagonal is ignored.
        prior_strength: Small L2 / pseudo-count regularization ensuring finite convergence
            even when one method beats all others with probability ~1.

    Returns:
        Dict mapping method -> BT score (centered at 0; higher is better).
    """
    m = len(methods)
    if m == 0:
        return {}
    if m == 1:
        return {methods[0]: 0.0}

    W = np.asarray(win_matrix, dtype=np.float64).copy()
    np.fill_diagonal(W, 0.0)
    # Add tiny symmetric pseudo-counts (Bayesian BT regularization)
    W_reg = W + prior_strength * (1.0 - np.eye(m))
    N = W_reg + W_reg.T
    wins = W_reg.sum(axis=1)

    p = np.ones(m, dtype=np.float64)
    for _ in range(max_iter):
        denom = np.zeros(m, dtype=np.float64)
        for i in range(m):
            mask = np.arange(m) != i
            denom[i] = np.sum(N[i, mask] / (p[i] + p[mask]))
        p_new = wins / np.maximum(denom, 1e-12)
        p_new /= np.exp(np.mean(np.log(np.maximum(p_new, 1e-12))))  # geometric mean = 1
        if np.max(np.abs(np.log(p_new) - np.log(p))) < tol:
            p = p_new
            break
        p = p_new

    theta = np.log(np.maximum(p, 1e-12))
    theta -= float(np.mean(theta))
    return {name: round(float(val), 4) for name, val in zip(methods, theta)}


class ClosedFormReadoutCalibrator:
    """Lightweight ridge-regression readout calibrator (inspired by `Lost in Read-out`, 2611.22564).

    Corrects zero-shot VLM readout bias (e.g., over-rewarding colorfulness & under-rewarding
    sharpness) by fitting a closed-form linear projection on last-layer hidden states `H`
    without touching visual or transformer attention weights.
    """

    def __init__(self, ridge_lambda: float = 10.0) -> None:
        self.ridge_lambda = float(ridge_lambda)
        self.w: Optional[np.ndarray] = None
        self.bias: float = 0.0

    def fit(self, hidden_states: np.ndarray, targets: np.ndarray) -> "ClosedFormReadoutCalibrator":
        H = np.asarray(hidden_states, dtype=np.float64)
        y = np.asarray(targets, dtype=np.float64).reshape(-1)
        h_mean = H.mean(axis=0, keepdims=True)
        y_mean = float(y.mean())
        Hc = H - h_mean
        yc = y - y_mean
        d = Hc.shape[1]
        A = Hc.T @ Hc + self.ridge_lambda * np.eye(d)
        self.w = np.linalg.solve(A, Hc.T @ yc)
        self.bias = float(y_mean - (h_mean @ self.w).item())
        return self

    def predict(self, hidden_states: np.ndarray) -> np.ndarray:
        if self.w is None:
            raise RuntimeError("Calibrator must be fitted before calling predict().")
        H = np.asarray(hidden_states, dtype=np.float64)
        return H @ self.w + self.bias


# ---------------------------------------------------------------------------
# Image Helpers
# ---------------------------------------------------------------------------


def make_contact_sheet(images: Sequence[Image.Image], max_cols: int = 4, tile_size: int = 336) -> Image.Image:
    """Pack multiple viewpoints / trajectory frames into a single grid image for efficient VLM input."""
    n = len(images)
    cols = min(max_cols, max(1, n))
    rows = int(math.ceil(n / cols))
    canvas = Image.new("RGB", (cols * tile_size, rows * tile_size), (0, 0, 0))
    for idx, im in enumerate(images):
        r, c = divmod(idx, cols)
        resized = im.convert("RGB").resize((tile_size, tile_size), Image.Resampling.BICUBIC)
        canvas.paste(resized, (c * tile_size, r * tile_size))
    return canvas


def load_pil_images(paths: Sequence[Path], max_size: int = 512) -> List[Image.Image]:
    out: List[Image.Image] = []
    for p in paths:
        raw = Image.open(p)
        if raw.mode in ("RGBA", "LA"):
            arr = np.asarray(raw.convert("RGBA"))
            mask = (arr[..., 3] > 250)[..., None]
            rgb = np.where(mask, arr[..., :3], 0).astype(np.uint8)
            im = Image.fromarray(rgb)
        else:
            im = raw.convert("RGB")
        if max(im.size) > max_size:
            im.thumbnail((max_size, max_size), Image.Resampling.BICUBIC)
        out.append(im)
    return out


# ---------------------------------------------------------------------------
# Evaluator Backends: HuggingFace Qwen3-VL / Qwen2.5-VL + Deterministic Mock
# ---------------------------------------------------------------------------


class BaseVLMQABackend:
    def next_token_logits(
        self,
        images: Sequence[Image.Image],
        prompt: str,
        candidate_tokens: Sequence[str],
        *,
        image_labels: Optional[Sequence[str]] = None,
        return_hidden: bool = False,
    ) -> Tuple[np.ndarray, float, Optional[np.ndarray]]:
        """Return (logits for candidate_tokens, full-vocab logsumexp, optional last hidden state)."""
        raise NotImplementedError


class HuggingFaceQwenVLBackend(BaseVLMQABackend):
    """Production backend supporting Qwen3-VL, Qwen2.5-VL, and optional PEFT LoRA adapters."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-VL-8B-Instruct",
        *,
        lora_path: Optional[str] = None,
        dtype: str = "bfloat16",
        device_map: str = "auto",
        min_pixels: int = 256 * 28 * 28,
        max_pixels: int = 512 * 28 * 28,
    ) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        torch_dtype = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }[dtype]

        self.processor = AutoProcessor.from_pretrained(
            model_id,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            trust_remote_code=True,
        )
        # AutoModelForImageTextToText seamlessly dispatches Qwen3VLForConditionalGeneration
        # and Qwen2_5_VLForConditionalGeneration in transformers >= 4.57.
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            dtype=torch_dtype,
            device_map=device_map,
            trust_remote_code=True,
        )
        if lora_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, lora_path)
            self.model = self.model.merge_and_unload()
        self.model.eval()
        self._tokenizer = self.processor.tokenizer
        self._patch_fast_vision_patch_embed()

    def _patch_fast_vision_patch_embed(self) -> None:
        """Replace non-overlapping Conv3d patch_embed with mathematically identical F.linear.

        Works around a cuDNN bfloat16 Conv3d slowdown in PyTorch cu128 where a single
        512x512 Qwen3-VL patch_embed call takes ~3.7s instead of ~1ms (>3000x speedup).
        """
        import types
        import torch.nn.functional as F

        visual = getattr(getattr(self.model, "model", self.model), "visual", None)
        patch_embed = getattr(visual, "patch_embed", None)
        proj = getattr(patch_embed, "proj", None)
        if patch_embed is None or proj is None or not hasattr(proj, "weight"):
            return
        if proj.weight.ndim != 5:
            return

        def _fast_patch_embed_forward(mod, hidden_states):
            w = mod.proj.weight
            b = mod.proj.bias
            flat_dim = mod.in_channels * mod.temporal_patch_size * mod.patch_size * mod.patch_size
            x = hidden_states.reshape(-1, flat_dim).to(dtype=w.dtype)
            return F.linear(x, w.reshape(mod.embed_dim, flat_dim), b)

        patch_embed.forward = types.MethodType(_fast_patch_embed_forward, patch_embed)

    def _resolve_single_token_ids(self, tokens: Sequence[str]) -> List[int]:
        ids: List[int] = []
        for tok in tokens:
            enc = self._tokenizer.encode(tok, add_special_tokens=False)
            if len(enc) != 1:
                raise ValueError(
                    f"Candidate token {tok!r} encoded to {len(enc)} tokens ({enc}); "
                    "expected a single token ID."
                )
            ids.append(int(enc[0]))
        return ids

    def next_token_logits(
        self,
        images: Sequence[Image.Image],
        prompt: str,
        candidate_tokens: Sequence[str],
        *,
        image_labels: Optional[Sequence[str]] = None,
        return_hidden: bool = False,
    ) -> Tuple[np.ndarray, float, Optional[np.ndarray]]:
        import torch

        content: List[Dict[str, Any]] = []
        if image_labels is not None and len(image_labels) == len(images):
            for lbl, im in zip(image_labels, images):
                content.append({"type": "text", "text": lbl})
                content.append({"type": "image", "image": im})
        else:
            for im in images:
                content.append({"type": "image", "image": im})
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text],
            images=list(images),
            padding=True,
            return_tensors="pt",
        )
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}

        cand_ids = self._resolve_single_token_ids(candidate_tokens)
        fwd_kwargs: Dict[str, Any] = {
            "use_cache": False,
            "output_hidden_states": return_hidden,
        }
        if not return_hidden:
            fwd_kwargs["logits_to_keep"] = 1
        with torch.inference_mode():
            outputs = self.model(**inputs, **fwd_kwargs)
            last_logits = outputs.logits[0, -1, :].float()
            full_lse = float(torch.logsumexp(last_logits, dim=-1).item())
            selected = last_logits[cand_ids].cpu().numpy().astype(np.float64)
            hidden = (
                outputs.hidden_states[-1][0, -1, :].float().cpu().numpy()
                if return_hidden and outputs.hidden_states is not None
                else None
            )
        return selected, full_lse, hidden


class ImageStatisticMockBackend(BaseVLMQABackend):
    """Deterministic image-aware mock backend for CI, debugging, and offline pipeline tests.

    Synthesizes realistic 1-9 digit logits and pairwise A/B logits driven by actual image
    sharpness, foreground contrast, and border halo cleanliness so mock tests verify the full
    mathematical pipeline on real or synthetic avatar frames without downloading 16GB weights.
    """

    def __init__(self, position_bias: float = 0.25) -> None:
        self.position_bias = float(position_bias)

    @staticmethod
    def _image_metrics(im: Image.Image) -> Dict[str, float]:
        from scipy.ndimage import binary_erosion

        arr = np.asarray(im.convert("RGB"), dtype=np.float32)
        grey = arr.mean(axis=-1)
        fg = arr.max(axis=-1) > 25.0
        if not bool(fg.any()):
            return {"sharp": 0.0, "lap": 0.0, "border_haze": 1.0, "overall": 2.0}
        fg_in = binary_erosion(fg, iterations=4)
        if not bool(fg_in.any()):
            fg_in = fg
        gy, gx = np.gradient(grey)
        sharp = float(np.hypot(gx, gy)[fg_in].mean())
        # Simple 3x3 Laplacian approximation via finite differences
        lap = np.abs(
            -4.0 * grey
            + np.roll(grey, 1, axis=0)
            + np.roll(grey, -1, axis=0)
            + np.roll(grey, 1, axis=1)
            + np.roll(grey, -1, axis=1)
        )
        lap_mean = float(lap[fg_in].mean())
        border = np.zeros_like(fg)
        border[:12, :] = True
        border[-12:, :] = True
        border[:, :12] = True
        border[:, -12:] = True
        border_haze = float((arr[border].max(axis=-1) > 12.0).mean())
        hf_score = float(np.clip(2.8 + 0.35 * min(sharp, 14.0) + 0.12 * min(lap_mean, 12.0), 1.5, 8.8))
        edge_score = float(np.clip(8.2 - 14.0 * border_haze - 0.12 * max(0.0, 5.0 - sharp), 1.5, 8.8))
        overall = float(np.clip(0.55 * hf_score + 0.45 * edge_score, 1.5, 8.8))
        return {"sharp": sharp, "lap": lap_mean, "border_haze": border_haze,
                "hf_detail": hf_score, "edge_cleanliness": edge_score, "overall": overall}

    def _score_for_prompt(self, im: Image.Image, prompt: str) -> float:
        m = self._image_metrics(im)
        pl = prompt.lower()
        if "high-frequency" in pl:
            return m["hf_detail"]
        if "free-space cleanliness" in pl or "silhouette" in pl:
            return m["edge_cleanliness"]
        return m["overall"]

    def next_token_logits(
        self,
        images: Sequence[Image.Image],
        prompt: str,
        candidate_tokens: Sequence[str],
        *,
        image_labels: Optional[Sequence[str]] = None,
        return_hidden: bool = False,
    ) -> Tuple[np.ndarray, float, Optional[np.ndarray]]:
        scores = [self._score_for_prompt(im, prompt) for im in images]
        if list(candidate_tokens) == [str(k) for k in range(1, 10)]:
            # If Ref-Cue is present (len > 1 and prompt mentions reference), gently anchor to ref
            if len(scores) >= 2 and "reference photo" in prompt.lower():
                target = scores[-1] - 0.15 * abs(scores[-1] - scores[0])
            else:
                target = float(np.mean(scores))
            digits = np.arange(1, 10, dtype=np.float64)
            logits = -1.1 * ((digits - target) ** 2) + 8.0
            full_lse = float(np.max(logits) + math.log(float(np.sum(np.exp(logits - np.max(logits)))) + 0.05))
            # Synthetic 16-d hidden feature vector correlated with quality
            hidden = np.linspace(0.1, 1.0, 16) * target + 0.05
            return logits, full_lse, hidden

        if list(candidate_tokens) == ["A", "B"]:
            # Last two images are Candidate A and Candidate B (optional ref image comes first)
            s_a, s_b = scores[-2], scores[-1]
            diff = (s_a - s_b) * 1.4
            # Deliberately inject mild first-position bias to verify position-swap debiasing
            logits = np.array([diff + self.position_bias, -diff], dtype=np.float64)
            full_lse = float(np.max(logits) + math.log(float(np.sum(np.exp(logits - np.max(logits)))) + 0.02))
            return logits, full_lse, None

        raise ValueError(f"Unsupported candidate_tokens in mock backend: {candidate_tokens}")


# ---------------------------------------------------------------------------
# High-Level Evaluator API
# ---------------------------------------------------------------------------


class VLM3DGSQualityEvaluator:
    """Unified single-forward scorer and position-debiased pairwise judge for 3DGS avatars."""

    DIGITS = [str(k) for k in range(1, 10)]

    def __init__(self, backend: BaseVLMQABackend, *, temperature: float = 1.0) -> None:
        self.backend = backend
        self.temperature = float(temperature)

    def score_images(
        self,
        images: Sequence[Image.Image],
        *,
        dimensions: Sequence[str] = ("overall",),
        ref_image: Optional[Image.Image] = None,
        pack_grid: bool = False,
        ref_gate_max: float = 1.0,
        ref_gate_gamma: float = 0.75,
    ) -> Dict[str, Any]:
        """Score one or more views of a 3DGS asset across requested quality dimensions."""
        eval_imgs: List[Image.Image] = (
            [make_contact_sheet(images)] if (pack_grid and len(images) > 1) else list(images)
        )
        per_dim: Dict[str, Any] = {}
        for dim in dimensions:
            base_desc = DIMENSION_PROMPTS.get(dim, DIMENSION_PROMPTS["overall"])
            # 1. No-reference score (averaged across views if not grid-packed)
            nr_scores: List[DigitScoreResult] = []
            for im in eval_imgs:
                logits, full_lse, _ = self.backend.next_token_logits(
                    [im], f"{base_desc}{SCORE_SUFFIX}", self.DIGITS
                )
                nr_scores.append(
                    compute_digit_expectation(
                        logits,
                        full_logsumexp=full_lse,
                        temperature=self.temperature,
                        dimension=dim,
                        mode="NR",
                    )
                )
            nr_mean = float(np.mean([r.expected_score for r in nr_scores]))
            nr_ent = float(np.mean([r.entropy for r in nr_scores]))
            nr_mass = float(np.mean([r.digit_mass_ratio for r in nr_scores]))

            entry: Dict[str, Any] = {
                "nr_score": round(nr_mean, 4),
                "nr_entropy": round(nr_ent, 4),
                "digit_mass_ratio": round(nr_mass, 5),
                "per_view_nr": [asdict(r) for r in nr_scores],
            }

            # 2. Optional Reference-Flexible RR mode with bounded-gate fusion
            if ref_image is not None:
                rr_scores: List[DigitScoreResult] = []
                rr_prompt = f"{base_desc} {REF_CUE_ADDENDUM}{SCORE_SUFFIX}"
                for im in eval_imgs:
                    logits, full_lse, _ = self.backend.next_token_logits(
                        [ref_image, im],
                        rr_prompt,
                        self.DIGITS,
                        image_labels=["Real reference photo:", "3DGS rendered image to evaluate:"],
                    )
                    rr_scores.append(
                        compute_digit_expectation(
                            logits,
                            full_logsumexp=full_lse,
                            temperature=self.temperature,
                            dimension=dim,
                            mode="RR",
                        )
                    )
                rr_mean = float(np.mean([r.expected_score for r in rr_scores]))
                fused = bounded_ref_cue_fusion(
                    nr_mean, rr_mean, g_max=ref_gate_max, gamma=ref_gate_gamma
                )
                entry["rr_raw_score"] = round(rr_mean, 4)
                entry["final_score"] = round(fused, 4)
            else:
                entry["final_score"] = round(nr_mean, 4)
            per_dim[dim] = entry
        return per_dim

    def compare_pair(
        self,
        name_a: str,
        img_a: Image.Image,
        name_b: str,
        img_b: Image.Image,
        *,
        criterion: str = "overall human-perceived realism, detail sharpness, and edge cleanliness",
        ref_image: Optional[Image.Image] = None,
    ) -> PairwiseComparisonResult:
        """Position-debiased 2AFC pairwise judge via forward (A, B) and swapped (B, A) passes.

        Uses interleaved image labels (`Reference Photo`, `Candidate A`, `Candidate B`) and
        symmetric logit-space debiasing `0.5 * (diff_fwd + diff_rev)` to cancel additive
        position bias cleanly without sigmoid saturation.
        """
        ref_note = (f"{REF_CUE_ADDENDUM} ") if ref_image else ""
        prompt = PAIRWISE_PROMPT_TEMPLATE.format(criterion=criterion, ref_note=ref_note)
        labels = (
            ["Real reference photo:", "Candidate A:", "Candidate B:"]
            if ref_image is not None
            else ["Candidate A:", "Candidate B:"]
        )

        # Forward order: [optional ref, A, B]
        imgs_fwd = ([ref_image] if ref_image is not None else []) + [img_a, img_b]
        logits_fwd, _, _ = self.backend.next_token_logits(
            imgs_fwd, prompt, ["A", "B"], image_labels=labels
        )
        diff_fwd = float(logits_fwd[0] - logits_fwd[1]) / max(self.temperature, 1e-6)
        p_fwd = 1.0 / (1.0 + math.exp(-np.clip(diff_fwd, -40.0, 40.0)))

        # Swapped order: [optional ref, B, A] -> "B" corresponds to method_a
        imgs_rev = ([ref_image] if ref_image is not None else []) + [img_b, img_a]
        logits_rev, _, _ = self.backend.next_token_logits(
            imgs_rev, prompt, ["A", "B"], image_labels=labels
        )
        diff_rev = float(logits_rev[1] - logits_rev[0]) / max(self.temperature, 1e-6)
        p_rev = 1.0 / (1.0 + math.exp(-np.clip(diff_rev, -40.0, 40.0)))

        diff_debiased = 0.5 * (diff_fwd + diff_rev)
        p_debiased = 1.0 / (1.0 + math.exp(-np.clip(diff_debiased, -40.0, 40.0)))
        winner = name_a if p_debiased >= 0.5 else name_b
        return PairwiseComparisonResult(
            method_a=name_a,
            method_b=name_b,
            prob_a_beats_b=round(p_debiased, 4),
            prob_fwd=round(p_fwd, 4),
            prob_rev=round(p_rev, 4),
            position_bias_gap=round(abs(p_fwd - p_rev), 4),
            winner=winner,
        )

    def tournament(
        self,
        method_images: Dict[str, List[Image.Image]],
        *,
        ref_images: Optional[Sequence[Image.Image]] = None,
        criterion: str = "overall human-perceived realism, detail sharpness, and edge cleanliness",
    ) -> Dict[str, Any]:
        """Run an all-pairs position-debiased tournament and aggregate Bradley-Terry scores."""
        names = list(method_images.keys())
        m = len(names)
        win_mat = np.zeros((m, m), dtype=np.float64)
        pair_details: List[Dict[str, Any]] = []

        for i, j in itertools.combinations(range(m), 2):
            na, nb = names[i], names[j]
            imgs_a, imgs_b = method_images[na], method_images[nb]
            n_frames = min(len(imgs_a), len(imgs_b))
            probs, gaps = [], []
            for f in range(n_frames):
                ref_im = ref_images[f] if (ref_images is not None and f < len(ref_images)) else None
                res = self.compare_pair(
                    na, imgs_a[f], nb, imgs_b[f], criterion=criterion, ref_image=ref_im
                )
                probs.append(res.prob_a_beats_b)
                gaps.append(res.position_bias_gap)
            mean_p = float(np.mean(probs)) if probs else 0.5
            win_mat[i, j] = mean_p
            win_mat[j, i] = 1.0 - mean_p
            pair_details.append({
                "method_a": na,
                "method_b": nb,
                "num_frames": n_frames,
                "mean_prob_a_beats_b": round(mean_p, 4),
                "mean_position_bias_gap": round(float(np.mean(gaps)), 4) if gaps else 0.0,
                "winner": na if mean_p >= 0.5 else nb,
            })

        bt_scores = fit_bradley_terry(names, win_mat)
        ranking = sorted(bt_scores.items(), key=lambda kv: kv[1], reverse=True)
        return {
            "methods": names,
            "bradley_terry_scores": bt_scores,
            "ranking": [{"rank": r + 1, "method": k, "bt_score": v} for r, (k, v) in enumerate(ranking)],
            "win_matrix": np.round(win_mat, 4).tolist(),
            "pairs": pair_details,
        }


# ---------------------------------------------------------------------------
# End-to-End Self-Test (--mock)
# ---------------------------------------------------------------------------


def run_mock_self_test(sample_dirs: Optional[List[Tuple[str, Path]]] = None, ref_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Verify 1-9 token expectation, Ref-Cue fusion, position debiasing, BT MLE, and readout calibrator."""
    backend = ImageStatisticMockBackend(position_bias=0.30)
    evaluator = VLM3DGSQualityEvaluator(backend, temperature=1.0)

    method_imgs: Dict[str, List[Image.Image]] = {}
    ref_imgs: Optional[List[Image.Image]] = None

    if sample_dirs:
        # Run mock backend over real render directories if supplied
        for name, pdir in sample_dirs:
            files = sorted(pdir.glob("*.png"))[:4]
            method_imgs[name] = load_pil_images(files, max_size=256)
        if ref_dir and ref_dir.is_dir():
            rfiles = sorted(ref_dir.glob("*.png"))[:4]
            ref_imgs = load_pil_images(rfiles, max_size=256)
    else:
        # Synthesize 3 controlled avatar images (sharp clean vs blurry vs hazy)
        yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
        rad = ((xx - 64) / 30.0) ** 2 + ((yy - 64) / 38.0) ** 2
        fg = rad < 1.0
        base = np.zeros((128, 128, 3), dtype=np.float32)
        base[fg, 0] = 190 + 35 * np.sin(xx[fg] * 0.5)
        base[fg, 1] = 145 + 30 * np.cos(yy[fg] * 0.5)
        base[fg, 2] = 130
        sharp_im = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))

        from scipy.ndimage import gaussian_filter

        blur_arr = np.stack([gaussian_filter(base[..., c], sigma=2.5) for c in range(3)], axis=-1)
        blur_im = Image.fromarray(np.clip(blur_arr, 0, 255).astype(np.uint8))

        hazy_arr = base.copy()
        hazy_arr[:12, :] = 45.0
        hazy_arr[-12:, :] = 45.0
        hazy_im = Image.fromarray(np.clip(hazy_arr, 0, 255).astype(np.uint8))

        method_imgs = {
            "sharp_clean_avatar": [sharp_im],
            "blurry_baseline": [blur_im],
            "hazy_floater_baseline": [hazy_im],
        }
        ref_imgs = [sharp_im]

    single_scores = {
        name: evaluator.score_images(
            imgs,
            dimensions=("overall", "hf_detail", "edge_cleanliness"),
            ref_image=(ref_imgs[0] if ref_imgs else None),
        )
        for name, imgs in method_imgs.items()
    }
    tourney = evaluator.tournament(method_imgs, ref_images=ref_imgs)

    # Verify closed-form readout calibrator (Lost in Read-out ridge edit)
    rng = np.random.default_rng(7)
    H_cal = rng.normal(size=(40, 16))
    true_w = rng.normal(size=(16,))
    y_cal = H_cal @ true_w + 5.0 + rng.normal(0.0, 0.05, size=40)
    cal = ClosedFormReadoutCalibrator(ridge_lambda=1.0).fit(H_cal[:30], y_cal[:30])
    pred_cal = cal.predict(H_cal[30:])
    cal_corr = float(np.corrcoef(pred_cal, y_cal[30:])[0, 1])

    # Verify transformers Qwen3-VL / Qwen2.5-VL import availability (non-fatal)
    hf_compat: Dict[str, Any] = {}
    try:
        import transformers

        hf_compat["transformers_version"] = transformers.__version__
        hf_compat["Qwen3VLForConditionalGeneration"] = hasattr(transformers, "Qwen3VLForConditionalGeneration")
        hf_compat["Qwen2_5_VLForConditionalGeneration"] = hasattr(transformers, "Qwen2_5_VLForConditionalGeneration")
        hf_compat["AutoModelForImageTextToText"] = hasattr(transformers, "AutoModelForImageTextToText")
    except Exception as exc:
        hf_compat["transformers_error"] = str(exc)

    return {
        "mode": "mock_self_test",
        "single_scores": single_scores,
        "tournament": tourney,
        "readout_calibrator_test_pearson_r": round(cal_corr, 4),
        "hf_compatibility": hf_compat,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_named_paths(items: Sequence[str]) -> List[Tuple[str, Path]]:
    out: List[Tuple[str, Path]] = []
    for item in items:
        if "=" in item:
            k, v = item.split("=", 1)
            out.append((k.strip(), Path(v.strip())))
        else:
            p = Path(item)
            out.append((p.name, p))
    return out


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Qwen3-VL / Qwen2.5-VL 3DGS Avatar QA Evaluator.")
    p.add_argument("--mock", action="store_true", help="Run offline end-to-end self-test with mock backend.")
    p.add_argument("--mode", choices=("score", "pairwise"), default="score", help="Evaluation mode.")
    p.add_argument("--model-id", default="Qwen/Qwen3-VL-8B-Instruct", help="HuggingFace VLM repo or local path.")
    p.add_argument("--lora-path", default=None, help="Optional PEFT LoRA adapter path.")
    p.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    p.add_argument("--temperature", type=float, default=1.0, help="Softmax temperature for token logits.")
    p.add_argument("--images", nargs="+", type=Path, default=None, help="Input image path(s) for score mode.")
    p.add_argument("--ref-image", type=Path, default=None, help="Optional sparse Ref-Cue reference image.")
    p.add_argument("--pack-grid", action="store_true", help="Pack multiple views into a contact sheet grid.")
    p.add_argument("--dimensions", nargs="+", default=["overall", "geometry", "hf_detail", "edge_cleanliness"])
    p.add_argument("--methods", nargs="+", default=None, help="Pairwise mode: name=/path/to/renders ...")
    p.add_argument("--ref-dir", type=Path, default=None, help="Pairwise mode: optional GT reference directory.")
    p.add_argument("--num-frames", type=int, default=8, help="Pairwise mode: evenly sampled frames per method.")
    p.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.mock:
        sample_dirs = _parse_named_paths(args.methods) if args.methods else None
        result = run_mock_self_test(sample_dirs=sample_dirs, ref_dir=args.ref_dir)
    else:
        backend = HuggingFaceQwenVLBackend(
            model_id=args.model_id,
            lora_path=args.lora_path,
            dtype=args.dtype,
        )
        evaluator = VLM3DGSQualityEvaluator(backend, temperature=args.temperature)
        if args.mode == "score":
            if not args.images:
                raise SystemExit("[error] score mode requires --images.")
            imgs = load_pil_images(args.images)
            ref_im = load_pil_images([args.ref_image])[0] if args.ref_image else None
            result = {
                "mode": "score",
                "model_id": args.model_id,
                "lora_path": args.lora_path,
                "scores": evaluator.score_images(
                    imgs,
                    dimensions=args.dimensions,
                    ref_image=ref_im,
                    pack_grid=args.pack_grid,
                ),
            }
        else:
            if not args.methods or len(args.methods) < 2:
                raise SystemExit("[error] pairwise mode requires at least two --methods entries.")
            named = _parse_named_paths(args.methods)
            method_imgs: Dict[str, List[Image.Image]] = {}
            all_lists = {k: sorted(p.glob("*.png")) for k, p in named}
            min_len = min(len(v) for v in all_lists.values())
            if min_len == 0:
                raise SystemExit("[error] One or more method directories contain no PNG frames.")
            pick = np.linspace(0, min_len - 1, min(args.num_frames, min_len)).round().astype(int).tolist()
            for k, files in all_lists.items():
                method_imgs[k] = load_pil_images([files[idx] for idx in pick])
            ref_imgs = None
            if args.ref_dir and args.ref_dir.is_dir():
                rfiles = sorted(args.ref_dir.glob("*.png"))
                if len(rfiles) >= min_len:
                    ref_imgs = load_pil_images([rfiles[idx] for idx in pick])
            result = {
                "mode": "pairwise",
                "model_id": args.model_id,
                "lora_path": args.lora_path,
                "sampled_indices": pick,
                "tournament": evaluator.tournament(method_imgs, ref_images=ref_imgs),
            }

    text = json.dumps(result, indent=2, ensure_ascii=False)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"\nSaved VLM QA JSON -> {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
