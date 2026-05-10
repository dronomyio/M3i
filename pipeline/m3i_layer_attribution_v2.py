#!/usr/bin/env python3
"""
m3i_layer_attribution_v2.py — Per-layer Z-score at failure tokens vs random control.

Inputs:
  results_v2/logs/<problem>.bin       — binary signal logs from m3i_hook
  results_v2/text/<problem>.out       — generated text traces
  merged_observer_json/<problem>.json — dual-observer agreed failure segments

For each problem:
  1. Load (layer × token_pos) signal matrices
  2. Locate each agreed_segment.text in the trace (string match)
  3. Map char_offset → token_pos linearly
  4. Window ±W tokens around each failure → "failure tokens"
  5. Same with N_RANDOM random segments → "random control tokens"
  6. Per-layer deviation = mean(signal at failure) − mean(signal at baseline)

Across all problems, paired t-statistic:
  z[L] = mean(real_dev[L] - rand_dev[L]) / std(...) * sqrt(N_problems)

Output:
  - Per-layer Z-scores for MoE entropy and attn norm
  - Top-K layers
  - Regime classification (A/B/C)
"""
import sys, json, re
import numpy as np
from pathlib import Path

sys.path.insert(0, '.')
from m3i_log_reader import RECORD_DTYPE, REC_MOE, REC_ATTN

LOGS_DIR   = Path('results_v2/logs')
TEXT_DIR   = Path('results_v2/text')
MERGED_DIR = Path('merged_observer_json')

WINDOW   = 5     # ± tokens around each segment center
N_RANDOM = 3     # random control segments per problem
N_LAYERS = 27    # DeepSeek-V2-Lite


def load_signals(log_path):
    raw = np.fromfile(log_path, dtype=RECORD_DTYPE)
    if raw.size == 0:
        return None, None, 0
    n_tokens = int(raw['token_pos'].max()) + 1
    moe_H = np.full((N_LAYERS, n_tokens), np.nan)
    attn_n = np.full((N_LAYERS, n_tokens), np.nan)
    for r in raw[raw['type'] == REC_MOE]:
        L, T = int(r['layer']), int(r['token_pos'])
        if 0 <= L < N_LAYERS and 0 <= T < n_tokens:
            moe_H[L, T] = r['f0']
    for r in raw[raw['type'] == REC_ATTN]:
        L, T = int(r['layer']), int(r['token_pos'])
        if 0 <= L < N_LAYERS and 0 <= T < n_tokens:
            attn_n[L, T] = r['f0']
    return moe_H, attn_n, n_tokens


def extract_response(text_path):
    raw = open(text_path).read()
    m = re.search(r'^> .+?\n', raw, re.MULTILINE)
    rest = raw[m.end():] if m else raw
    rest = re.sub(r'\[\s*Prompt:.*?\]\s*$', '', rest, flags=re.DOTALL)
    return rest.replace("Exiting...", "").strip()


def find_segment(text, seg_text):
    """Locate a segment in the trace. Exact match first, anchor fallback."""
    idx = text.find(seg_text)
    if idx >= 0:
        return idx, idx + len(seg_text)
    words = seg_text.split()
    for n in (8, 5, 3):
        if len(words) >= n:
            anchor = ' '.join(words[:n])
            idx = text.find(anchor)
            if idx >= 0:
                return idx, idx + len(seg_text)
    return None


def char_to_token(char_offset, total_chars, n_tokens):
    if total_chars <= 0 or n_tokens <= 1:
        return 1
    decode_tokens = n_tokens - 1
    pos = 1 + (char_offset / total_chars) * (decode_tokens - 1)
    return int(round(pos))


def window_tokens(center, n_tokens, w=WINDOW):
    lo, hi = max(1, center - w), min(n_tokens - 1, center + w)
    return set(range(lo, hi + 1))


def per_layer_dev(signals, fail_set, base_set):
    """For each layer: mean(failure tokens) - mean(baseline tokens). NaN if either is empty."""
    fail_idx = np.array(sorted(fail_set), dtype=int)
    base_idx = np.array(sorted(base_set), dtype=int)
    out = np.full(N_LAYERS, np.nan)
    for L in range(N_LAYERS):
        f = signals[L, fail_idx]; f = f[~np.isnan(f)]
        b = signals[L, base_idx]; b = b[~np.isnan(b)]
        if len(f) and len(b):
            out[L] = f.mean() - b.mean()
    return out


def attribute(problem_id):
    log = LOGS_DIR / f"{problem_id}.bin"
    txt = TEXT_DIR / f"{problem_id}.out"
    js  = MERGED_DIR / f"{problem_id}.json"
    if not all(p.exists() for p in (log, txt, js)):
        return None
    moe_H, attn_n, n_tok = load_signals(log)
    if moe_H is None or n_tok < 10:
        return None
    trace = extract_response(txt)
    if len(trace) < 50:
        return None
    merged = json.load(open(js))
    segs = merged.get('agreed_segments', [])
    if not segs:
        return None

    # Real failure tokens
    fail_tokens = set()
    found_segs = 0
    for seg in segs:
        loc = find_segment(trace, seg['text'])
        if loc:
            mid = (loc[0] + loc[1]) // 2
            t = char_to_token(mid, len(trace), n_tok)
            fail_tokens |= window_tokens(t, n_tok)
            found_segs += 1
    if not fail_tokens:
        return None

    all_decode = set(range(1, n_tok))
    base_real = all_decode - fail_tokens
    if not base_real:
        return None

    # Random control: same total token volume, sampled randomly
    rng = np.random.default_rng(hash(problem_id) % 2**32)
    rand_tokens = set()
    target_size = len(fail_tokens)
    while len(rand_tokens) < target_size and len(rand_tokens) < len(all_decode):
        c = int(rng.integers(WINDOW + 1, n_tok - WINDOW))
        rand_tokens |= window_tokens(c, n_tok)
    rand_tokens = set(list(rand_tokens)[:target_size])
    base_rand = all_decode - rand_tokens
    if not base_rand:
        return None

    return {
        'real_moe':  per_layer_dev(moe_H, fail_tokens, base_real),
        'real_attn': per_layer_dev(attn_n, fail_tokens, base_real),
        'rand_moe':  per_layer_dev(moe_H, rand_tokens, base_rand),
        'rand_attn': per_layer_dev(attn_n, rand_tokens, base_rand),
        'n_segs_used': found_segs,
        'n_segs_total': len(segs),
        'n_fail_tokens': len(fail_tokens),
    }


def report(label, real, rand):
    """real, rand: [N_problems × N_LAYERS]. Compute paired t-stats per layer."""
    paired = real - rand
    n = (~np.isnan(paired)).sum(axis=0)
    mean = np.nanmean(paired, axis=0)
    std  = np.nanstd(paired, axis=0, ddof=1)
    z = mean / (std + 1e-9) * np.sqrt(np.maximum(n, 1))

    print(f"\n{'='*72}\n{label}\n{'='*72}")
    print(f"{'Layer':>5}  {'real_dev':>10}  {'rand_dev':>10}  {'paired':>10}  {'std':>10}  {'Z':>8}  {'n':>4}")
    for L in range(N_LAYERS):
        print(f"  {L:3d}  {np.nanmean(real[:,L]):>10.4f}  {np.nanmean(rand[:,L]):>10.4f}  "
              f"{mean[L]:>10.4f}  {std[L]:>10.4f}  {z[L]:>8.2f}  {n[L]:>4d}")
    return z


def main():
    problem_ids = sorted([p.stem for p in MERGED_DIR.glob('*.json')])
    print(f"Computing attribution across {len(problem_ids)} problems\n")

    used, skipped = [], []
    real_moe = []; real_attn = []; rand_moe = []; rand_attn = []

    for pid in problem_ids:
        a = attribute(pid)
        if a is None:
            skipped.append(pid); continue
        used.append((pid, a))
        real_moe.append(a['real_moe'])
        real_attn.append(a['real_attn'])
        rand_moe.append(a['rand_moe'])
        rand_attn.append(a['rand_attn'])

    print(f"Used: {len(used)}  |  Skipped: {len(skipped)}")
    if skipped:
        print(f"  (skipped: missing data, no segments locatable, or short trace)")

    if len(used) < 5:
        print("Too few usable problems; aborting.")
        return

    real_moe  = np.array(real_moe)
    real_attn = np.array(real_attn)
    rand_moe  = np.array(rand_moe)
    rand_attn = np.array(rand_attn)

    # Per-problem segment-location quality
    found_rate = np.mean([a[1]['n_segs_used'] / a[1]['n_segs_total']
                          for a in used if a[1]['n_segs_total'] > 0])
    print(f"Mean segment-location rate: {found_rate*100:.0f}%  "
          f"(fraction of agreed segments findable in trace text)")

    z_moe  = report("MoE ROUTER ENTROPY (paired real-rand per layer)",  real_moe,  rand_moe)
    z_attn = report("ATTENTION OUTPUT NORM (paired real-rand per layer)", real_attn, rand_attn)

    # Top layers
    print(f"\n{'='*72}\nTOP LAYERS\n{'='*72}")
    top_moe  = np.argsort(np.abs(z_moe))[::-1][:8]
    top_attn = np.argsort(np.abs(z_attn))[::-1][:8]
    print(f"By MoE entropy |Z|:  layers {top_moe.tolist()}")
    print(f"  Z values:           {z_moe[top_moe].round(2).tolist()}")
    print(f"By attn norm |Z|:    layers {top_attn.tolist()}")
    print(f"  Z values:           {z_attn[top_attn].round(2).tolist()}")

    # Regime classification
    max_z = float(max(np.nanmax(np.abs(z_moe)), np.nanmax(np.abs(z_attn))))
    n_strong = int(((np.abs(z_moe) >= 2.0) | (np.abs(z_attn) >= 2.0)).sum())
    n_moderate = int(((np.abs(z_moe) >= 1.0) | (np.abs(z_attn) >= 1.0)).sum())

    print(f"\n{'='*72}\nREGIME CLASSIFICATION\n{'='*72}")
    print(f"Max |Z| across all (layer, signal): {max_z:.2f}")
    print(f"Layers with |Z| >= 2.0:  {n_strong}")
    print(f"Layers with |Z| >= 1.0:  {n_moderate}")
    if max_z >= 2.0 and n_strong <= 10:
        print("\n→ REGIME A: clean localization")
        print("  The signal-driven targeted-LoRA hypothesis has empirical support.")
        print("  Recommendation: train LoRA on the top 5-8 layers identified above.")
    elif max_z >= 1.0:
        print("\n→ REGIME B: diffuse signal")
        print("  Signal is real but spread across many layers (residual-stream propagation).")
        print("  Recommendation: train with broader layer coverage; revise paper claims.")
    else:
        print("\n→ REGIME C: signal not localized to specific layers")
        print("  The hypothesis is falsified for this signal set.")
        print("  Recommendation: investigate alternative signals or run vanilla full-layer DPO.")


if __name__ == "__main__":
    main()
