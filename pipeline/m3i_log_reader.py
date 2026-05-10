"""
m3i_log_reader.py — reads the binary log emitted by m3i_hook.cpp.

Layout: a stream of 64-byte records, fixed format. The companion `.tokens.tsv`
file holds the decoded token text keyed by token position.

Provides:
    LogRun        : a single problem's data, with [n_layers x n_tokens] matrices
                    for entropy / logit_gap / attn_norm
    read_log_dir  : reads a directory of *.bin files into a list of LogRun
"""
from __future__ import annotations

import os
import glob
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional

# ─── Record format (must match m3i_hook.cpp) ────────────────────────────────
# struct m3i_record_t {
#   uint8_t type; uint8_t reserved; uint16_t layer; uint32_t token_pos;
#   float f0, f1, f2, f3;
#   int32_t top_experts[8];
#   uint32_t pad;
# }                                                       # 64 bytes
RECORD_DTYPE = np.dtype([
    ('type',      np.uint8),
    ('reserved',  np.uint8),
    ('layer',     np.uint16),
    ('token_pos', np.uint32),
    ('f0',        np.float32),  # MOE: top-K renormalized entropy / ATTN: L2 norm
    ('f1',        np.float32),  # MOE: top1-top2 logit gap
    ('f2',        np.float32),  # MOE: top1 prob (full distribution)
    ('f3',        np.float32),
    ('top_experts', np.int32, (8,)),
    ('pad',       np.uint32, (2,)),
])
assert RECORD_DTYPE.itemsize == 64, f"dtype size {RECORD_DTYPE.itemsize} != 64"

REC_MOE   = 1
REC_ATTN  = 2
REC_TOKEN = 3
REC_PROB  = 4


@dataclass
class LogRun:
    """A single problem's worth of signal data, organized as dense matrices.

    Attributes:
        problem_id         : derived from filename
        n_layers, n_tokens : matrix dimensions
        moe_entropy        : [n_layers, n_tokens]  float32, NaN where unsampled
        moe_logit_gap      : [n_layers, n_tokens]  float32, NaN where unsampled
        moe_top1_prob      : [n_layers, n_tokens]  float32, NaN where unsampled
        attn_norm          : [n_layers, n_tokens]  float32, NaN where unsampled
        top_experts        : [n_layers, n_tokens, 8] int32, -1 where unsampled
        token_text         : list[str], length n_tokens (may have empty entries)
        token_ids          : list[int], length n_tokens
    """
    problem_id: str
    n_layers: int
    n_tokens: int
    moe_entropy:   np.ndarray
    moe_logit_gap: np.ndarray
    moe_top1_prob: np.ndarray
    attn_norm:     np.ndarray
    top_experts:   np.ndarray
    token_text: List[str]
    token_ids:  List[int]

    def text(self) -> str:
        return ''.join(self.token_text)

    def sampled_token_positions(self) -> np.ndarray:
        """Indices where any signal was actually sampled."""
        any_signal = ~np.isnan(self.moe_entropy)
        return np.where(any_signal.any(axis=0))[0]


def _read_tokens_tsv(path: str) -> Dict[int, tuple[int, str]]:
    """Returns {token_pos: (token_id, text)}."""
    out: Dict[int, tuple[int, str]] = {}
    if not os.path.exists(path):
        return out
    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        for line in f:
            if '\t' not in line:
                continue
            pos_str, text = line.rstrip('\n').split('\t', 1)
            try:
                pos = int(pos_str)
            except ValueError:
                continue
            text = text.replace('\\t', '\t').replace('\\n', '\n').replace('\\\\', '\\')
            out[pos] = (-1, text)  # token_id is reconstructed from REC_TOKEN below
    return out


def read_log(bin_path: str, n_layers: Optional[int] = None) -> LogRun:
    """Load one binary log into a LogRun. n_layers defaults to max layer + 1
    seen in the log; pass it explicitly when you know the model's layer count
    so unused trailing layers are still represented in the matrices."""
    raw = np.fromfile(bin_path, dtype=RECORD_DTYPE)
    if raw.size == 0:
        raise ValueError(f"{bin_path}: empty log")

    moe_mask  = raw['type'] == REC_MOE
    attn_mask = raw['type'] == REC_ATTN
    tok_mask  = raw['type'] == REC_TOKEN

    moe  = raw[moe_mask]
    attn = raw[attn_mask]
    toks = raw[tok_mask]

    n_tokens = int(raw['token_pos'].max()) + 1 if raw.size else 0

    if n_layers is None:
        n_layers = 0
        if moe.size:  n_layers = max(n_layers, int(moe['layer'].max()) + 1)
        if attn.size: n_layers = max(n_layers, int(attn['layer'].max()) + 1)
        # DeepSeek-R1 has 61 layers; round up to be safe
        n_layers = max(n_layers, 61)

    # ─── Build dense matrices, NaN-filled where no sample was taken ─────────
    shape = (n_layers, n_tokens)
    ent  = np.full(shape, np.nan, dtype=np.float32)
    gap  = np.full(shape, np.nan, dtype=np.float32)
    top1 = np.full(shape, np.nan, dtype=np.float32)
    norm = np.full(shape, np.nan, dtype=np.float32)
    tops = np.full((n_layers, n_tokens, 8), -1, dtype=np.int32)

    if moe.size:
        L = moe['layer'].astype(np.int64)
        T = moe['token_pos'].astype(np.int64)
        ent[L, T]  = moe['f0']
        gap[L, T]  = moe['f1']
        top1[L, T] = moe['f2']
        tops[L, T, :] = moe['top_experts']
    if attn.size:
        L = attn['layer'].astype(np.int64)
        T = attn['token_pos'].astype(np.int64)
        norm[L, T] = attn['f0']

    # ─── Token text reconstruction ──────────────────────────────────────────
    tok_id_by_pos: Dict[int, int] = {}
    for r in toks:
        # token_id was packed as the float bits of f0
        tid = np.array([r['f0']], dtype=np.float32).view(np.int32)[0]
        tok_id_by_pos[int(r['token_pos'])] = int(tid)

    # Sidecar tsv with text
    tokens_tsv = bin_path + ".tokens.tsv"
    text_by_pos: Dict[int, str] = {}
    if os.path.exists(tokens_tsv):
        with open(tokens_tsv, 'r', encoding='utf-8', errors='replace') as f:
            for line in f:
                if '\t' not in line:
                    continue
                pos_s, txt = line.rstrip('\n').split('\t', 1)
                try:
                    pos = int(pos_s)
                except ValueError:
                    continue
                txt = (txt
                       .replace('\\\\', '\x00')   # placeholder so we can do the rest
                       .replace('\\t', '\t')
                       .replace('\\n', '\n')
                       .replace('\x00', '\\'))
                text_by_pos[pos] = txt

    token_text = [text_by_pos.get(p, "") for p in range(n_tokens)]
    token_ids  = [tok_id_by_pos.get(p, -1) for p in range(n_tokens)]

    return LogRun(
        problem_id=os.path.splitext(os.path.basename(bin_path))[0],
        n_layers=n_layers,
        n_tokens=n_tokens,
        moe_entropy=ent,
        moe_logit_gap=gap,
        moe_top1_prob=top1,
        attn_norm=norm,
        top_experts=tops,
        token_text=token_text,
        token_ids=token_ids,
    )


def read_log_dir(dir_path: str, n_layers: Optional[int] = None) -> List[LogRun]:
    """Load every *.bin in dir_path. Skips empty/corrupt files with a warning."""
    runs = []
    for bin_path in sorted(glob.glob(os.path.join(dir_path, "*.bin"))):
        try:
            runs.append(read_log(bin_path, n_layers=n_layers))
        except Exception as e:
            print(f"[!] {bin_path}: {e}")
    return runs


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python m3i_log_reader.py <log.bin>"); sys.exit(1)
    run = read_log(sys.argv[1])
    print(f"problem_id : {run.problem_id}")
    print(f"n_layers   : {run.n_layers}")
    print(f"n_tokens   : {run.n_tokens}")
    print(f"sampled    : {len(run.sampled_token_positions())} tokens have signals")
    print(f"text_len   : {len(run.text())} chars")
    finite = run.moe_entropy[~np.isnan(run.moe_entropy)]
    if finite.size:
        print(f"entropy    : mean={finite.mean():.3f} max={finite.max():.3f}")
    finite = run.attn_norm[~np.isnan(run.attn_norm)]
    if finite.size:
        print(f"attn_norm  : mean={finite.mean():.3f} max={finite.max():.3f}")
