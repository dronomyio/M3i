#!/usr/bin/env python3
"""
m3i_audit_eval_jsonl.py — Audit a generation JSONL using the same Sonnet-4.5
prompt as m3i_orchestrator_v2.py. One audit per row.

Usage:
    python3 m3i_audit_eval_jsonl.py --in eval_base_crypto.jsonl --out audit_base.jsonl
"""
import argparse, json, re, time
from anthropic import Anthropic

MODEL = "claude-sonnet-4-5"
MAX_TRACE_CHARS = 8000

# IMPORTANT: keep this byte-identical to m3i_orchestrator_v2.py SYSTEM_PROMPT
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

def parse_response(raw: str):
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\n?", "", raw)
        raw = re.sub(r"\n?```$", "", raw)
    return json.loads(raw)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in",  dest="in_path",  required=True)
    ap.add_argument("--out", dest="out_path", required=True)
    args = ap.parse_args()

    client = Anthropic()
    rows = [json.loads(l) for l in open(args.in_path) if l.strip()]
    print(f"[audit] {len(rows)} rows from {args.in_path} -> {args.out_path}")

    with open(args.out_path, "w") as out:
        for i, row in enumerate(rows, 1):
            name, problem, trace = row["problem"], row["prompt"], row["output"]
            if len(trace) > MAX_TRACE_CHARS:
                trace = trace[:MAX_TRACE_CHARS] + "\n[...truncated]"
            t0 = time.time()
            try:
                msg = client.messages.create(
                    model=MODEL, max_tokens=2000, system=SYSTEM_PROMPT,
                    messages=[{"role":"user","content": USER_TEMPLATE.format(
                        problem=problem, trace=trace, n_chars=len(trace))}],
                )
                raw = msg.content[0].text.strip()
                parsed = parse_response(raw)
                rec = {
                    "problem": name,
                    "verdict": parsed.get("verdict"),
                    "failure_segments": parsed.get("failure_segments", []),
                    "overall": parsed.get("overall"),
                    "raw": raw,
                    "elapsed_s": round(time.time() - t0, 2),
                }
                print(f"  [{i}/{len(rows)}] {name}  verdict={rec['verdict']}  ({rec['elapsed_s']}s)")
            except Exception as e:
                rec = {
                    "problem": name, "verdict": None, "error": str(e),
                    "raw": locals().get("raw", ""),
                    "elapsed_s": round(time.time() - t0, 2),
                }
                print(f"  [{i}/{len(rows)}] {name}  ERROR: {e}")
            out.write(json.dumps(rec) + "\n")
            out.flush()
    print(f"[done] -> {args.out_path}")

if __name__ == "__main__":
    main()
