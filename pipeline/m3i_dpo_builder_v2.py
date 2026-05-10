#!/usr/bin/env python3
"""
m3i_dpo_builder_v2.py — Build (prompt, chosen, rejected) pairs from
merged_observer_json/ + results_v2/text/ for DPO training.

For each agreed_segment:
  prompt   = problem statement
  rejected = trace prefix + the wrong segment (what V2-Lite actually said)
  chosen   = trace prefix + "Actually, let me reconsider. " + observer's correct_path

Output: dpo_pairs.jsonl
"""
import json, glob, re
from pathlib import Path

MERGED_DIR = Path('merged_observer_json')
TEXT_DIR   = Path('results_v2/text')
PROBLEMS_DIRS = ['problemset', 'problemset_crypto']
OUT_FILE   = 'dpo_pairs.jsonl'

# Heldout for eval (10 random problems, deterministic)
import hashlib
def is_heldout(name):
    h = int(hashlib.md5(name.encode()).hexdigest()[:8], 16)
    return (h % 9 == 0)   # ~10/90 problems

def load_problems():
    out = {}
    for d in PROBLEMS_DIRS:
        for p in glob.glob(f"{d}/*.txt"):
            out[Path(p).stem] = open(p).read().strip()
    return out

def extract_response(path):
    raw = open(path).read()
    m = re.search(r'^> .+?\n', raw, re.MULTILINE)
    rest = raw[m.end():] if m else raw
    rest = re.sub(r'\[\s*Prompt:.*?\]\s*$', '', rest, flags=re.DOTALL)
    return rest.replace("Exiting...", "").strip()

def find_segment(text, seg):
    idx = text.find(seg)
    if idx >= 0: return idx
    words = seg.split()
    for n in (8, 5, 3):
        if len(words) >= n:
            anchor = ' '.join(words[:n])
            idx = text.find(anchor)
            if idx >= 0: return idx
    return -1

problems = load_problems()
pairs = []
heldout = []
skipped = {'no_correct_path': 0, 'segment_not_found': 0, 'short': 0, 'heldout': 0}

for jpath in sorted(MERGED_DIR.glob('*.json')):
    name = jpath.stem
    if name not in problems:
        continue
    if is_heldout(name):
        heldout.append(name)
        skipped['heldout'] += 1
        continue

    txt_path = TEXT_DIR / f"{name}.out"
    if not txt_path.exists():
        continue

    trace = extract_response(txt_path)
    if len(trace) < 100:
        skipped['short'] += 1
        continue

    merged = json.load(open(jpath))
    for seg in merged.get('agreed_segments', []):
        correct = seg.get('correct_path') or seg.get('correct_path_gemini')
        if not correct or len(correct.strip()) < 20:
            skipped['no_correct_path'] += 1
            continue

        idx = find_segment(trace, seg['text'])
        if idx < 0:
            skipped['segment_not_found'] += 1
            continue

        prefix = trace[:idx].strip()
        seg_text = seg['text'].strip()

        rejected = (prefix + " " + seg_text).strip()
        chosen = (prefix + " Actually, let me reconsider. " + correct.strip()).strip()

        # Skip if either is too short or too long
        if len(rejected) < 50 or len(chosen) < 50:
            continue
        if len(rejected) > 4000 or len(chosen) > 4000:
            continue

        pairs.append({
            "problem_id": name,
            "prompt": problems[name],
            "chosen": chosen,
            "rejected": rejected,
            "issue": seg.get('issue_claude') or seg.get('issue_gemini'),
        })

print(f"Built {len(pairs)} DPO pairs from {len(problems) - skipped['heldout']} train problems")
print(f"Heldout: {len(heldout)} problems for eval")
print(f"Skipped: {skipped}")

with open(OUT_FILE, 'w') as f:
    for p in pairs:
        f.write(json.dumps(p) + '\n')
print(f"Wrote {OUT_FILE}")

# Save heldout list for eval
with open('heldout_problems.txt', 'w') as f:
    f.write('\n'.join(heldout))
print(f"Heldout list: heldout_problems.txt ({len(heldout)} problems)")
