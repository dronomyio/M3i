#!/usr/bin/env python3
"""
m3i_orchestrator_v2.py — Claude-as-logic-auditor for DeepSeek's reasoning traces.
Outputs observer_json/<problem>.json with verdict + failure_segments.
"""
import os, json, glob, time, re
from pathlib import Path
from anthropic import Anthropic

OUT_DIR        = Path("observer_json")
TEXT_DIR       = Path("results_v2/text")
PROBLEMS_DIRS  = ["problemset", "problemset_crypto"]
MODEL          = "claude-sonnet-4-5"
MAX_TRACE_CHARS = 8000

SYSTEM_PROMPT = """You are a rigorous logic auditor reviewing reasoning traces from a smaller language model (DeepSeek-V2-Lite, 16B MoE) attempting hard math and quantitative finance problems. Identify SPECIFIC FAILURE POINTS where reasoning becomes incorrect, insufficient, or off-track.

Output ONLY a JSON object:
{
  "verdict": "correct" | "partial" | "incorrect" | "insufficient",
  "failure_segments": [
    {
      "text": "<exact 1-3 sentence excerpt>",
      "type": "logic_error" | "hallucination" | "off_topic" | "premature_termination" | "circular_reasoning",
      "issue": "<what's wrong>",
      "correct_path": "<what should have happened>"
    }
  ],
  "overall": "<2-3 sentence summary>"
}

CRITICAL RULES:
- "text" MUST be an EXACT verbatim substring from the trace.
- 1-3 segments per failed audit; empty list [] for "correct".
- Use ASCII math notation ONLY in JSON string values. NO LaTeX backslashes (no \\sigma, \\frac, \\int, \\sum). Write "sigma", "1/(p-1)", "integral", "sum" instead.
- Inside JSON strings, the only valid backslashes are JSON escapes: \\", \\\\, \\n. Any other backslash will break parsing.
- Output ONLY the JSON, no preamble or markdown fences."""

USER_TEMPLATE = """Problem:
{problem}

DeepSeek-V2-Lite's reasoning trace ({n_chars} chars):
---
{trace}
---

Audit. Output ONLY the JSON."""


def load_problems():
    out = {}
    for d in PROBLEMS_DIRS:
        for p in glob.glob(f"{d}/*.txt"):
            out[Path(p).stem] = open(p).read().strip()
    return out


def extract_response(text_path):
    raw = open(text_path).read()
    m = re.search(r'^> .+?\n', raw, re.MULTILINE)
    rest = raw[m.end():] if m else raw
    rest = re.sub(r'\[\s*Prompt:.*?\]\s*$', '', rest, flags=re.DOTALL)
    rest = rest.replace("Exiting...", "").strip()
    if len(rest) > MAX_TRACE_CHARS:
        rest = rest[:MAX_TRACE_CHARS] + "\n[...truncated]"
    return rest


def audit_one(client, problem_text, trace):
    """Returns (parsed_dict_or_None, usage, raw_text, error_or_None)."""
    msg = client.messages.create(
        model=MODEL, max_tokens=2000, system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": USER_TEMPLATE.format(
            problem=problem_text, trace=trace, n_chars=len(trace))}],
    )
    raw = msg.content[0].text.strip()
    # Strip code fences if present
    if raw.startswith('```'):
        raw = re.sub(r'^```(?:json)?\n?', '', raw)
        raw = re.sub(r'\n?```$', '', raw)

    # First attempt — clean parse
    try:
        return json.loads(raw), msg.usage, raw, None
    except json.JSONDecodeError:
        pass

    # Second attempt — escape stray backslashes (LaTeX leaking into JSON values)
    # Replace \X with \\X unless X is one of the valid JSON escape chars
    fixed = re.sub(r'\\(?!["\\\\/bfnrtu])', r'\\\\', raw)
    try:
        return json.loads(fixed), msg.usage, raw, None
    except json.JSONDecodeError as e:
        return None, msg.usage, raw, e


def main():
    OUT_DIR.mkdir(exist_ok=True)
    problems = load_problems()
    text_files = sorted(TEXT_DIR.glob("*.out"))
    client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    total = len(text_files)
    in_toks_total = out_toks_total = 0

    for i, tp in enumerate(text_files, 1):
        name = tp.stem
        out_path = OUT_DIR / f"{name}.json"
        if out_path.exists():
            print(f"[{i}/{total}] {name} — already audited, skipping")
            continue
        if name not in problems:
            print(f"[{i}/{total}] {name} — no problem text, skipping")
            continue

        trace = extract_response(tp)
        if len(trace) < 50:
            print(f"[{i}/{total}] {name} — trace too short ({len(trace)} chars), skipping")
            continue

        print(f"[{i}/{total}] {name} — auditing ({len(trace)} chars)...", end=" ", flush=True)
        try:
            t0 = time.time()
            result, usage, raw, err = audit_one(client, problems[name], trace)
            elapsed = time.time() - t0

            if err is not None:
                print(f"JSON parse fail: {err.msg} at char {err.pos} — saved raw")
                open(out_path.with_suffix('.raw.txt'), 'w').write(raw)
                continue

            result["problem_id"] = name
            result["trace_len_chars"] = len(trace)
            result["audit_time_sec"] = round(elapsed, 1)
            json.dump(result, open(out_path, 'w'), indent=2)

            in_toks_total  += usage.input_tokens
            out_toks_total += usage.output_tokens
            n_segs = len(result.get("failure_segments", []))
            print(f"{result.get('verdict','?')}, {n_segs} seg, {elapsed:.1f}s")
        except Exception as e:
            print(f"ERROR: {type(e).__name__}: {e}")
            time.sleep(2)

    # Summary
    print("\n" + "=" * 60)
    files = sorted(OUT_DIR.glob("*.json"))
    raws  = sorted(OUT_DIR.glob("*.raw.txt"))
    verdicts = {}
    total_segs = 0
    for f in files:
        d = json.load(open(f))
        v = d.get("verdict", "?")
        verdicts[v] = verdicts.get(v, 0) + 1
        total_segs += len(d.get("failure_segments", []))
    print(f"Audited: {len(files)} / {total}")
    if raws:
        print(f"Raw fallbacks (need manual fix): {len(raws)}")
        for r in raws[:5]:
            print(f"  {r.stem}")
    for k, v in sorted(verdicts.items()):
        print(f"  {k}: {v}")
    print(f"Total failure segments: {total_segs}")
    cost = (in_toks_total / 1e6) * 3.0 + (out_toks_total / 1e6) * 15.0
    print(f"Tokens this run — in: {in_toks_total:,}  out: {out_toks_total:,}")
    print(f"Estimated cost:  ${cost:.2f}")


if __name__ == "__main__":
    main()
