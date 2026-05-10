#!/usr/bin/env python3
"""
m3i_orchestrator_gemini.py — Gemini-as-second-observer (v2: robust).

Disables thinking budget and uses multi-stage JSON extraction to handle
the failure modes seen in v1.
"""
import os, json, glob, time, re
from pathlib import Path
from google import genai
from google.genai import types

OUT_DIR        = Path("gemini_observer_json")
TEXT_DIR       = Path("results_v2/text")
PROBLEMS_DIRS  = ["problemset", "problemset_crypto"]
MODEL          = "gemini-2.5-flash"
MAX_TRACE_CHARS = 8000
MAX_OUT_TOKENS  = 8192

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
- 1-3 segments per failed audit; empty list [] for correct.
- Use ASCII math notation only. NO LaTeX backslashes (no \\sigma, \\frac).
- Inside JSON strings, only valid JSON escapes: \\", \\\\, \\n. Any other backslash breaks parsing.
- Output ONLY the JSON, no preamble, no markdown fences."""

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


def fix_bad_escapes(s):
    """Walk char-by-char. Double any backslash NOT followed by a valid JSON escape char."""
    valid_next = set('"\\/bfnrtu')
    out = []
    i = 0
    while i < len(s):
        c = s[i]
        if c == '\\':
            if i + 1 < len(s):
                nxt = s[i + 1]
                if nxt in valid_next:
                    out.append(c); out.append(nxt); i += 2; continue
                out.append('\\\\'); out.append(nxt); i += 2; continue
            else:
                out.append('\\\\'); i += 1; continue
        out.append(c); i += 1
    return ''.join(out)


def parse_json_robust(raw):
    """Multi-stage JSON parser. Returns parsed dict or None."""
    if not raw:
        return None
    s = raw.strip()
    if s.startswith('```'):
        s = re.sub(r'^```(?:json)?\n?', '', s)
        s = re.sub(r'\n?```\s*$', '', s)
    s = s.strip()
    try: return json.loads(s)
    except json.JSONDecodeError: pass
    try: return json.loads(fix_bad_escapes(s))
    except json.JSONDecodeError: pass
    m = re.search(r'\{.*\}', s, re.DOTALL)
    if m:
        block = m.group()
        try: return json.loads(block)
        except json.JSONDecodeError: pass
        try: return json.loads(fix_bad_escapes(block))
        except json.JSONDecodeError: pass
    return None


def audit_one(client, problem_text, trace):
    """Returns (parsed_dict_or_None, raw_text, finish_reason_or_None, error_msg)."""
    user_msg = USER_TEMPLATE.format(problem=problem_text, trace=trace, n_chars=len(trace))

    # Single attempt: JSON mode with thinking explicitly disabled
    cfg = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        max_output_tokens=MAX_OUT_TOKENS,
        response_mime_type="application/json",
        thinking_config=types.ThinkingConfig(thinking_budget=0),  # ← key fix
    )
    try:
        resp = client.models.generate_content(model=MODEL, contents=user_msg, config=cfg)
    except Exception as e:
        return None, "", None, f"API exception: {type(e).__name__}: {e}"

    raw = resp.text or ""
    fr = None
    if resp.candidates:
        fr = str(resp.candidates[0].finish_reason)

    if not raw:
        return None, "", fr, f"empty response (finish_reason={fr})"

    parsed = parse_json_robust(raw)
    if parsed:
        return parsed, raw, fr, None

    return None, raw, fr, "JSON unparseable after all fallbacks"


def main():
    OUT_DIR.mkdir(exist_ok=True)
    problems = load_problems()
    text_files = sorted(TEXT_DIR.glob("*.out"))
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    total = len(text_files)
    fail_summary = {"empty": 0, "unparseable": 0, "api_error": 0}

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
            print(f"[{i}/{total}] {name} — trace too short, skipping")
            continue

        print(f"[{i}/{total}] {name} — auditing ({len(trace)} chars)...", end=" ", flush=True)
        t0 = time.time()
        result, raw, finish_reason, err = audit_one(client, problems[name], trace)
        elapsed = time.time() - t0

        if err:
            print(f"FAIL: {err} ({elapsed:.1f}s)")
            # categorize
            if "empty" in err: fail_summary["empty"] += 1
            elif "API" in err: fail_summary["api_error"] += 1
            else: fail_summary["unparseable"] += 1
            # save raw for inspection if we have anything
            if raw:
                open(out_path.with_suffix('.raw.txt'), 'w').write(raw)
            time.sleep(1)
            continue

        result["problem_id"] = name
        result["trace_len_chars"] = len(trace)
        result["audit_time_sec"] = round(elapsed, 1)
        json.dump(result, open(out_path, 'w'), indent=2)

        n_segs = len(result.get("failure_segments", []))
        print(f"{result.get('verdict','?')}, {n_segs} seg, {elapsed:.1f}s")

    # Summary
    print("\n" + "=" * 60)
    files = sorted(OUT_DIR.glob("*.json"))
    raws  = sorted(OUT_DIR.glob("*.raw.txt"))
    print(f"Gemini audited: {len(files)} / {total}")
    if any(fail_summary.values()):
        print(f"Failures this run: {fail_summary}")
    if raws:
        print(f"Raw fallbacks: {len(raws)} (in gemini_observer_json/*.raw.txt)")


if __name__ == "__main__":
    main()
