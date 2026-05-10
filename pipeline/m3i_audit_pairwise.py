#!/usr/bin/env python3
"""
m3i_audit_pairwise.py — Sonnet head-to-head preference judgment.
Each pair is judged twice (A-first, B-first) to detect position bias;
only counts as a clean win if both orderings agree.
"""
import argparse, json, re, time
from anthropic import Anthropic

MODEL = "claude-sonnet-4-5"
MAX_TRACE_CHARS = 8000

SYSTEM_PROMPT = """You are evaluating two reasoning traces for the same hard math / quantitative finance problem. Both were produced by a small language model attempting to derive a solution.

Pick the trace that is CLOSER to a correct solution, judging on:
- Correctness of the framework / setup (most important)
- Validity of intermediate derivations
- Avoidance of conceptual errors, sign errors, and hallucinated formulas
- Engagement with the actual problem parameters

Output ONLY a JSON object:
{
  "winner": "A" | "B" | "tie",
  "reason": "<1-2 sentences>"
}

Return "tie" if the traces are roughly equally flawed in different ways. Output ONLY the JSON, no preamble or markdown."""

USER_TEMPLATE = """Problem:
{problem}

----- Trace A -----
{trace_a}

----- Trace B -----
{trace_b}

Which trace is closer to a correct solution? Output ONLY the JSON."""

def truncate(s, n=MAX_TRACE_CHARS):
    return s if len(s) <= n else s[:n] + "\n[...truncated]"

def parse_response(raw):
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\n?", "", raw)
        raw = re.sub(r"\n?```$", "", raw)
    return json.loads(raw)

def judge(client, problem, ta, tb):
    msg = client.messages.create(
        model=MODEL, max_tokens=400, system=SYSTEM_PROMPT,
        messages=[{"role":"user","content": USER_TEMPLATE.format(
            problem=problem, trace_a=truncate(ta), trace_b=truncate(tb))}],
    )
    return parse_response(msg.content[0].text.strip())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--label-a", default="A"); ap.add_argument("--label-b", default="B")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    client = Anthropic()
    rows_a = {r["problem"]: r for r in (json.loads(l) for l in open(args.a))}
    rows_b = {r["problem"]: r for r in (json.loads(l) for l in open(args.b))}
    problems = sorted(set(rows_a) & set(rows_b))
    print(f"[pair] {len(problems)} problems  {args.label_a} vs {args.label_b}")

    wa = wb = ties = 0
    with open(args.out, "w") as out:
        for i, p in enumerate(problems, 1):
            prob = rows_a[p]["prompt"]
            ta, tb = rows_a[p]["output"], rows_b[p]["output"]
            t0 = time.time()
            try:
                r1 = judge(client, prob, ta, tb)             # A vs B
                r2 = judge(client, prob, tb, ta)             # B vs A (swap)
                # map r2's "A"/"B" back to original A/B
                r2w = {"A":"B","B":"A","tie":"tie"}[r2["winner"]]
                if r1["winner"] == r2w and r1["winner"] in ("A","B"):
                    final = r1["winner"]
                else:
                    final = "tie"
                rec = {
                    "problem": p,
                    "winner_label": {"A":args.label_a,"B":args.label_b,"tie":"tie"}[final],
                    "winner_code": final,
                    "ordering_1": {"winner": r1["winner"], "reason": r1.get("reason","")},
                    "ordering_2": {"winner": r2w,         "reason": r2.get("reason","")},
                    "agreement": r1["winner"] == r2w,
                    "elapsed_s": round(time.time()-t0, 2),
                }
                if final == "A": wa += 1
                elif final == "B": wb += 1
                else: ties += 1
                print(f"  [{i}/{len(problems)}] {p:38s}  {rec['winner_label']:6s}  "
                      f"({r1['winner']}/{r2w})  ({rec['elapsed_s']}s)")
            except Exception as e:
                rec = {"problem": p, "error": str(e), "elapsed_s": round(time.time()-t0,2)}
                print(f"  [{i}/{len(problems)}] {p}  ERROR: {e}")
            out.write(json.dumps(rec)+"\n"); out.flush()
    print(f"\n[summary]  {args.label_a}={wa}  {args.label_b}={wb}  tie={ties}")

if __name__ == "__main__":
    main()
