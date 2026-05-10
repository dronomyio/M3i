#!/usr/bin/env python3
"""
merge_observers.py — combine Claude + Gemini audits into agreed failure segments.

Two segments are considered "agreeing" if their text fields have substantial
overlap (LCS ratio >= 0.5) — this is robust to small phrasing differences but
catches real agreement on which excerpt failed.

Output: merged_observer_json/<problem>.json
"""
import json, glob
from pathlib import Path
from difflib import SequenceMatcher

CLAUDE_DIR = Path("observer_json")
GEMINI_DIR = Path("gemini_observer_json")
OUT_DIR    = Path("merged_observer_json")
SIM_THRESH = 0.5   # LCS-based similarity threshold for "same segment"

OUT_DIR.mkdir(exist_ok=True)


def text_sim(a, b):
    return SequenceMatcher(None, a, b).ratio()


def find_match(seg, candidates, thresh=SIM_THRESH):
    best = None
    best_sim = thresh
    for c in candidates:
        s = text_sim(seg["text"], c["text"])
        if s > best_sim:
            best, best_sim = c, s
    return best, best_sim


claude_files = {Path(f).stem: f for f in glob.glob(f"{CLAUDE_DIR}/*.json")}
gemini_files = {Path(f).stem: f for f in glob.glob(f"{GEMINI_DIR}/*.json")}

shared = sorted(set(claude_files) & set(gemini_files))
print(f"Claude audits: {len(claude_files)}")
print(f"Gemini audits: {len(gemini_files)}")
print(f"Both audited:  {len(shared)}")

stats = {
    "verdict_agreement": 0,
    "verdict_partial":   0,
    "verdict_disagree":  0,
    "claude_segs":       0,
    "gemini_segs":       0,
    "agreed_segs":       0,
}

for name in shared:
    c = json.load(open(claude_files[name]))
    g = json.load(open(gemini_files[name]))

    # Verdict agreement
    cv, gv = c.get("verdict","?"), g.get("verdict","?")
    severity = {"correct":0, "partial":1, "insufficient":2, "incorrect":3}
    cs, gs = severity.get(cv, -1), severity.get(gv, -1)
    if cv == gv:
        stats["verdict_agreement"] += 1
    elif abs(cs - gs) <= 1:
        stats["verdict_partial"] += 1
    else:
        stats["verdict_disagree"] += 1

    # Find agreeing segments
    cs_segs = c.get("failure_segments", [])
    gs_segs = g.get("failure_segments", [])
    stats["claude_segs"] += len(cs_segs)
    stats["gemini_segs"] += len(gs_segs)

    agreed = []
    for cs_seg in cs_segs:
        gs_seg, sim = find_match(cs_seg, gs_segs)
        if gs_seg:
            agreed.append({
                "text":          cs_seg["text"],
                "text_gemini":   gs_seg["text"],
                "similarity":    round(sim, 3),
                "type":          cs_seg.get("type"),
                "type_gemini":   gs_seg.get("type"),
                "issue_claude":  cs_seg.get("issue"),
                "issue_gemini":  gs_seg.get("issue"),
                "correct_path":  cs_seg.get("correct_path"),
                "correct_path_gemini": gs_seg.get("correct_path"),
            })
    stats["agreed_segs"] += len(agreed)

    merged = {
        "problem_id":          name,
        "verdict_claude":      cv,
        "verdict_gemini":      gv,
        "verdict_agreement":   "match" if cv == gv else ("partial" if abs(cs-gs) <= 1 else "disagree"),
        "agreed_segments":     agreed,
        "claude_only_segments": [s for s in cs_segs if not find_match(s, gs_segs)[0]],
        "gemini_only_segments": [s for s in gs_segs if not find_match(s, cs_segs)[0]],
        "trace_len_chars":     c.get("trace_len_chars"),
    }
    json.dump(merged, open(OUT_DIR / f"{name}.json", 'w'), indent=2)

print("\n" + "=" * 50)
print("Verdict agreement:")
print(f"  Exact match:    {stats['verdict_agreement']:>3}  ({100*stats['verdict_agreement']/len(shared):.0f}%)")
print(f"  Adjacent:       {stats['verdict_partial']:>3}  ({100*stats['verdict_partial']/len(shared):.0f}%)")
print(f"  Disagree:       {stats['verdict_disagree']:>3}  ({100*stats['verdict_disagree']/len(shared):.0f}%)")
print()
print("Failure segments:")
print(f"  Claude total:   {stats['claude_segs']}")
print(f"  Gemini total:   {stats['gemini_segs']}")
print(f"  Agreed (used):  {stats['agreed_segs']}  (intersection)")
overlap_rate = stats['agreed_segs'] / max(stats['claude_segs'], 1)
print(f"  Claude→Agreed:  {100*overlap_rate:.0f}% of Claude's segments survive agreement filter")
