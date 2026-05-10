"""
m3i_layer_attribution.py — picks LoRA target layers from the per-layer signal
matrices emitted by m3i_hook.cpp.

Replaces the broken `min(20 + step * 3, 55)` heuristic in m3i_lora_trainer.py.

Core idea:

    Reasoning steps are temporal (positions in the generated token stream).
    Transformer layers are spatial (depth in the network). EVERY layer
    processes EVERY step. So "step 7 = layer 41" is not meaningful.

    What IS meaningful: during the tokens that make up a flagged failure step,
    which LAYERS show the largest entropy spike (or attention norm collapse)
    relative to the baseline of all-other-tokens-in-this-problem?

    We aggregate this layer-wise score across all problems with detected
    failures. The top-K layers by aggregate score are what LoRA should target.

The function also has a "control" mode that returns RANDOM layers — used for
the ablation that tells you whether the attribution is doing real work or
whether any LoRA targeting helps equally.
"""
from __future__ import annotations

import json
import os
import glob
import random
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from m3i_log_reader import LogRun, read_log_dir


# ─── Step detection ─────────────────────────────────────────────────────────

# Regexes are intentionally permissive — DeepSeek-R1 is verbose and uses many
# step-like markers. False-positive boundaries are fine; the layer attribution
# averages over the whole step span and is robust to boundary jitter.
_STEP_MARKERS = [
    "\nStep ", "\nstep ", "\nTherefore", "\nThus", "\nSo,", "\nLet me",
    "\nNow, ", "\nNext, ", "\nFinally, ", "\nClaim:", "\nLemma",
    "\n\n",
]


def detect_step_boundaries(token_text: List[str]) -> List[int]:
    """Returns sorted list of token positions that begin a new step.
    Position 0 is always the first boundary.
    """
    text = "".join(token_text)
    if not text:
        return [0]

    # Build a position→cumulative-char map so we can map char offsets in the
    # joined text back to token positions.
    char_to_tok = []
    cur = 0
    for tok_idx, t in enumerate(token_text):
        char_to_tok.extend([tok_idx] * len(t))
        cur += len(t)

    boundaries = {0}
    for marker in _STEP_MARKERS:
        start = 0
        while True:
            idx = text.find(marker, start)
            if idx < 0:
                break
            if idx < len(char_to_tok):
                boundaries.add(char_to_tok[idx])
            start = idx + len(marker)
    boundaries.add(len(token_text) - 1)
    return sorted(boundaries)


# ─── Observer-flagged failure step parsing ──────────────────────────────────

@dataclass
class FailureFlag:
    problem_id: str
    failure_step: int       # 0-indexed step number from observer agreement
    confidence: float       # 0–1 derived from observer agreement strength


def load_observer_flags(observer_results_dir: str) -> Dict[str, List[FailureFlag]]:
    """Reads JSONs produced by the orchestrator. Each file is one problem.
    Returns {problem_id: [FailureFlag, ...]}.

    Treats steps where BOTH Gemini and Claude flagged a failure as
    high-confidence (1.0). Steps where only one flagged → 0.5. We keep both,
    weighted differently in attribution.
    """
    flags: Dict[str, List[FailureFlag]] = {}
    for fpath in glob.glob(os.path.join(observer_results_dir, "*.json")):
        try:
            with open(fpath) as f:
                data = json.load(f)
        except Exception:
            continue

        pid = data.get("problem_id") or os.path.splitext(os.path.basename(fpath))[0]

        gemini = data.get("gemini_report", {}) or {}
        claude = data.get("claude_report", {}) or {}

        g_steps = set()
        for k in ("attention_collapse_steps", "confusion_spikes",
                  "peak_confusion_steps", "memory_integrity_failures"):
            for s in gemini.get(k, []) or []:
                try: g_steps.add(int(s))
                except (ValueError, TypeError): pass

        c_steps = set()
        for k in ("logical_gap_steps",):
            for s in claude.get(k, []) or []:
                try: c_steps.add(int(s))
                except (ValueError, TypeError): pass
        # Some orchestrator versions embed gaps as dicts {step: ..., issue: ...}
        for item in claude.get("logical_gaps", []) or []:
            if isinstance(item, dict):
                try: c_steps.add(int(item.get("step")))
                except (ValueError, TypeError): pass
        if claude.get("strategy_lock_in_step") is not None:
            try: c_steps.add(int(claude["strategy_lock_in_step"]))
            except (ValueError, TypeError): pass

        agreed = g_steps & c_steps
        only_one = (g_steps | c_steps) - agreed

        out = []
        for s in agreed:
            out.append(FailureFlag(pid, s, 1.0))
        for s in only_one:
            out.append(FailureFlag(pid, s, 0.5))
        flags.setdefault(pid, []).extend(out)
    return flags


# ─── The attribution itself ─────────────────────────────────────────────────

@dataclass
class LayerScore:
    layer: int
    entropy_excess: float       # mean (failure_entropy - baseline_entropy) at this layer
    norm_deficit: float         # mean (baseline_norm - failure_norm) at this layer
    n_failures_observed: int
    combined: float = 0.0       # weighted sum, populated by attribute_layers


def _baseline_subtracted_failure_score(
    matrix: np.ndarray, fail_token_mask: np.ndarray, baseline_mask: np.ndarray,
    higher_is_worse: bool,
) -> np.ndarray:
    """For each layer, compute (mean over failure tokens) - (mean over baseline
    tokens). NaN-aware. Returns a [n_layers] vector.

    higher_is_worse=True for entropy (failure has HIGHER entropy than baseline).
    higher_is_worse=False for attn_norm (failure has LOWER norm than baseline).
    """
    n_layers = matrix.shape[0]
    scores = np.zeros(n_layers, dtype=np.float32)
    if fail_token_mask.sum() == 0 or baseline_mask.sum() == 0:
        return scores
    for L in range(n_layers):
        fail_vals = matrix[L, fail_token_mask]
        base_vals = matrix[L, baseline_mask]
        fail_vals = fail_vals[~np.isnan(fail_vals)]
        base_vals = base_vals[~np.isnan(base_vals)]
        if fail_vals.size == 0 or base_vals.size == 0:
            continue
        delta = fail_vals.mean() - base_vals.mean()
        if not higher_is_worse:
            delta = -delta
        scores[L] = delta
    return scores


def attribute_layers(
    runs: List[LogRun],
    flags: Dict[str, List[FailureFlag]],
    top_k: int = 5,
    failure_window: int = 4,
    entropy_weight: float = 1.0,
    norm_weight:    float = 1.0,
) -> Tuple[List[int], List[LayerScore]]:
    """Aggregate per-layer attribution across all problems.

    Returns:
        target_layers : sorted list of layer indices to apply LoRA to,
                        expanded by ±failure_window around each top-K layer
                        and clipped to [0, n_layers-1].
        scores        : full per-layer LayerScore list, sorted by combined score
                        descending.
    """
    if not runs:
        raise ValueError("no LogRuns provided")

    n_layers = runs[0].n_layers
    layer_entropy_excess = np.zeros(n_layers, dtype=np.float64)
    layer_norm_deficit   = np.zeros(n_layers, dtype=np.float64)
    layer_n_failures     = np.zeros(n_layers, dtype=np.int64)

    for run in runs:
        prob_flags = flags.get(run.problem_id, [])
        if not prob_flags:
            continue

        boundaries = detect_step_boundaries(run.token_text)
        if len(boundaries) < 2:
            continue

        # All sampled tokens form the within-problem baseline
        sampled = run.sampled_token_positions()
        if sampled.size == 0:
            continue
        baseline_mask = np.zeros(run.n_tokens, dtype=bool)
        baseline_mask[sampled] = True

        for flag in prob_flags:
            s = flag.failure_step
            if s + 1 >= len(boundaries):
                continue
            start = boundaries[s]
            end   = boundaries[s + 1]
            fail_mask = np.zeros(run.n_tokens, dtype=bool)
            fail_mask[start:end] = True
            fail_mask &= baseline_mask  # only sampled tokens
            if fail_mask.sum() == 0:
                continue

            # Baseline = all sampled tokens NOT in this failure step.
            this_baseline = baseline_mask & ~fail_mask
            if this_baseline.sum() == 0:
                continue

            ent_score  = _baseline_subtracted_failure_score(
                run.moe_entropy, fail_mask, this_baseline, higher_is_worse=True)
            norm_score = _baseline_subtracted_failure_score(
                run.attn_norm,   fail_mask, this_baseline, higher_is_worse=False)

            layer_entropy_excess += flag.confidence * ent_score
            layer_norm_deficit   += flag.confidence * norm_score
            layer_n_failures     += (fail_mask.sum() > 0)

    # ─── Combine ────────────────────────────────────────────────────────────
    # Z-score each signal across layers so the weights are interpretable.
    def zscore(v):
        v = np.asarray(v, dtype=np.float64)
        m, s = v.mean(), v.std()
        return (v - m) / s if s > 1e-12 else np.zeros_like(v)

    z_ent  = zscore(layer_entropy_excess)
    z_norm = zscore(layer_norm_deficit)
    combined = entropy_weight * z_ent + norm_weight * z_norm

    scores = [
        LayerScore(L, float(layer_entropy_excess[L]), float(layer_norm_deficit[L]),
                   int(layer_n_failures[L]), float(combined[L]))
        for L in range(n_layers)
    ]
    scores.sort(key=lambda x: x.combined, reverse=True)

    top_layers = [s.layer for s in scores[:top_k]]
    target = set()
    for L in top_layers:
        for off in range(-failure_window, failure_window + 1):
            cand = L + off
            if 0 <= cand < n_layers:
                target.add(cand)
    return sorted(target), scores


def attribute_layers_random(
    n_layers: int, top_k: int = 5, failure_window: int = 4, seed: int = 0,
) -> List[int]:
    """Control: pick random target layers with the same window expansion.
    Used for the ablation that tells you whether real attribution beats random
    targeting."""
    rng = random.Random(seed)
    chosen = rng.sample(range(n_layers), k=top_k)
    target = set()
    for L in chosen:
        for off in range(-failure_window, failure_window + 1):
            cand = L + off
            if 0 <= cand < n_layers:
                target.add(cand)
    return sorted(target)


# ─── CLI ────────────────────────────────────────────────────────────────────

def _main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--logs",     required=True, help="dir of *.bin from m3i_hook")
    p.add_argument("--observer", required=True, help="dir of observer JSONs")
    p.add_argument("--top-k",    type=int, default=5)
    p.add_argument("--window",   type=int, default=4)
    p.add_argument("--out",      default="layer_attribution.json")
    p.add_argument("--random",   action="store_true",
                   help="produce random targeting (ablation control)")
    p.add_argument("--seed",     type=int, default=0)
    args = p.parse_args()

    runs = read_log_dir(args.logs)
    if not runs:
        print(f"[!] No log files in {args.logs}"); return

    if args.random:
        target = attribute_layers_random(
            runs[0].n_layers, top_k=args.top_k, failure_window=args.window,
            seed=args.seed,
        )
        out = {"mode": "random", "target_layers": target,
               "n_layers": runs[0].n_layers, "seed": args.seed}
    else:
        flags = load_observer_flags(args.observer)
        target, scores = attribute_layers(
            runs, flags, top_k=args.top_k, failure_window=args.window,
        )
        out = {
            "mode": "attribution",
            "target_layers": target,
            "n_layers": runs[0].n_layers,
            "n_problems": len(runs),
            "n_problems_with_flags": sum(1 for r in runs if flags.get(r.problem_id)),
            "top_layer_scores": [
                {"layer": s.layer, "entropy_excess": s.entropy_excess,
                 "norm_deficit": s.norm_deficit, "combined": s.combined,
                 "n_failures_observed": s.n_failures_observed}
                for s in scores[:20]
            ],
        }

    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[M3I] Wrote {args.out}")
    print(f"[M3I] Target layers ({len(out['target_layers'])}): {out['target_layers']}")


if __name__ == "__main__":
    _main()
