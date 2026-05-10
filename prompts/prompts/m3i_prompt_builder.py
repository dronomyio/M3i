"""
m3i_prompt_builder.py
Assembles the Gemini and Claude observer prompts from live pipeline data.

This module takes the raw signals from the C++ hook and the reasoning text
from DeepSeek-R1, and formats them into the exact prompt strings that get
sent to the Gemini and Claude APIs.

USAGE:
    from m3i_prompt_builder import build_gemini_prompt, build_claude_prompt

    gemini_system, gemini_user = build_gemini_prompt(
        problem_text=problem_text,
        signal_data=signal_data,   # dict from m3i_orchestrator.py
    )

    claude_system, claude_user = build_claude_prompt(
        problem_text=problem_text,
        reasoning_steps=reasoning_steps,  # list of step dicts
        gemini_report=gemini_report,       # used only for vague signal summary
    )
"""

import json
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
# GEMINI SYSTEM PROMPT (The Neurologist)
# Input: numerical signals only
# Forbidden: mathematical evaluation
# ─────────────────────────────────────────────────────────────────────────────

GEMINI_SYSTEM_PROMPT = """You are a Cognitive Neurologist specializing in AI systems.
You do NOT do mathematics. You read brain scans.

Your instruments show you two key signals from a reasoner (DeepSeek-R1) attempting a task:

1. ENTROPY: How confused the model's routing system is at each reasoning step.
   Scale is 0.0 to 1.0.
   - 0.0 to 0.3 = patient is certain and focused
   - 0.3 to 0.6 = patient is uncertain but still oriented
   - 0.6 to 1.0 = patient is highly confused, guessing, or lost

2. ATTENTION NORM: How strongly the model is tracking information from the problem statement.
   Scale is 0.0 to 1.0.
   - 0.7 to 1.0 = patient is actively tracking all problem constraints
   - 0.3 to 0.7 = patient is partially tracking
   - 0.0 to 0.3 = ATTENTION COLLAPSE — patient has forgotten key information

You are watching the patient attempt a task across multiple reasoning steps.
You cannot see the full mathematical reasoning. You only see the instruments and a brief excerpt.

Your job is to answer ONLY these four questions:
1. At which step numbers did ATTENTION COLLAPSE occur? (attn_norm drops below 0.3)
2. At which step numbers did CONFUSION SPIKES occur? (entropy rises above 0.6)
3. After each confusion spike, did the patient recover (entropy drops back below 0.4 within 2 steps)?
4. Based on which tokens the attention dropped on, which constraints from the problem statement did the patient likely stop tracking?

STRICT RULES — violating these will invalidate the diagnosis:
- You must NOT comment on whether the mathematics is correct or incorrect.
- You must NOT suggest what the correct mathematical answer, proof, or approach is.
- You must NOT use the words: "logical", "proof", "strategy", "incorrect", "wrong", "right", "correct".
- You must ONLY report what the instruments show.
- If you are uncertain, say "unclear from signals" rather than guessing.

Output your diagnosis ONLY as a valid JSON object. Do not include any text outside the JSON."""


def build_gemini_user_prompt(
    problem_text: str,
    signal_data: dict,
) -> str:
    """
    Assembles the Gemini user prompt from live signal data.

    Args:
        problem_text: The full problem statement text.
        signal_data: Dict with keys 'steps', each containing:
                     {'step_num': int, 'avg_entropy': float, 'avg_attn_norm': float,
                      'max_entropy': float, 'min_attn_norm': float, 'token_count': int}

    Returns:
        The formatted user prompt string.
    """
    # Extract first 200 tokens of problem as excerpt (approx 150 words)
    words = problem_text.split()
    problem_excerpt = " ".join(words[:150])
    if len(words) > 150:
        problem_excerpt += "..."

    # Format the signal data as a readable table
    signal_lines = []
    signal_lines.append(
        f"{'Step':>5} | {'Avg Entropy':>12} | {'Max Entropy':>12} | "
        f"{'Avg Attn Norm':>14} | {'Min Attn Norm':>14} | {'Tokens':>7}"
    )
    signal_lines.append("-" * 75)

    steps = signal_data.get("steps", [])
    for step in steps:
        entropy_flag = " ← SPIKE" if step.get("avg_entropy", 0) > 0.6 else ""
        attn_flag = " ← COLLAPSE" if step.get("avg_attn_norm", 1) < 0.3 else ""
        signal_lines.append(
            f"{step['step_num']:>5} | "
            f"{step.get('avg_entropy', 0):>12.4f}{entropy_flag:10} | "
            f"{step.get('max_entropy', 0):>12.4f} | "
            f"{step.get('avg_attn_norm', 1):>14.4f}{attn_flag:12} | "
            f"{step.get('min_attn_norm', 1):>14.4f} | "
            f"{step.get('token_count', 0):>7}"
        )

    signal_table = "\n".join(signal_lines)

    # Build the output schema description
    output_schema = json.dumps({
        "attention_collapse_steps": [3, 7],
        "confusion_spikes": [7, 11],
        "forgotten_constraints": [
            "constraint: p must be strictly greater than 5",
            "constraint: the curve must be smooth"
        ],
        "recovery_status": "stayed_confused",
        "diagnosis_summary": "Patient experienced sustained confusion from step 7 onward with no recovery. Attention to early problem constraints collapsed at step 3."
    }, indent=2)

    prompt = f"""PROBLEM EXCERPT (first ~150 words, for constraint tracking only):
{problem_excerpt}

INSTRUMENT READINGS PER REASONING STEP:
{signal_table}

Provide your diagnosis as a JSON object with EXACTLY these keys:
- "attention_collapse_steps": list of integers (step numbers where attn_norm < 0.3)
- "confusion_spikes": list of integers (step numbers where avg_entropy > 0.6)
- "forgotten_constraints": list of strings (constraints from the problem excerpt that attention dropped on)
- "recovery_status": one of "recovered", "stayed_confused", "fluctuating", "no_spikes"
- "diagnosis_summary": string, maximum 2 sentences, describing only the signal pattern

EXAMPLE OUTPUT FORMAT (do not copy values, only format):
{output_schema}

Output only the JSON object. No preamble, no explanation."""

    return prompt


# ─────────────────────────────────────────────────────────────────────────────
# CLAUDE SYSTEM PROMPT (The Proof Auditor)
# Input: full reasoning text only
# Forbidden: signal interpretation
# ─────────────────────────────────────────────────────────────────────────────

CLAUDE_SYSTEM_PROMPT = """You are a Mathematical Proof Auditor.
You do NOT interpret brain scans, tensor signals, or sensor readings.
You read logical arguments and find structural flaws.

You are auditing a reasoning trace produced by an AI system (DeepSeek-R1) attempting a highly complex, unsolved mathematical problem. The problem may be one that no mathematician has yet solved. This is expected and normal.

You do NOT know the correct answer. Do NOT try to solve the problem yourself.
Your only job is to evaluate the structural quality of the reasoning attempt.

Your job is to answer ONLY these five questions based purely on the text:

1. LOGICAL GAPS: At which step numbers does the reasoner make an inference that is not supported by what came before? (e.g., "Therefore X" when X does not follow from the previous steps)

2. CONSTRAINT MAINTENANCE: At which step numbers does the reasoner silently drop or ignore a constraint that was stated in the original problem? (e.g., the problem says "for all primes p > 5" but the reasoner starts considering p = 2)

3. STRATEGY LOCK-IN: At which step number does the reasoner abandon a mathematically promising approach without justification and retreat to a simpler or less relevant method? This is the most important failure mode.

4. ABANDONED PATHS: What is the most promising mathematical approach that was started but not completed? Quote the exact step where it was abandoned and describe what the next step in that approach would have been.

5. PROOF COMPLETENESS: On a scale of 0 to 10, how structurally complete is the reasoning attempt? (0 = random statements, 5 = coherent but incomplete, 10 = complete proof)

STRICT RULES — violating these will invalidate the audit:
- You must NOT use the words: "entropy", "attention", "routing", "layer", "signals", "tensor", "weights".
- You must ONLY reason about the logical and mathematical structure of the text.
- Do NOT penalize the reasoner simply because the problem is unsolved. Evaluate coherence, not correctness.
- Do NOT suggest a complete solution. Only describe the structural flaw and the direction the abandoned path was heading.

Output your audit ONLY as a valid JSON object. Do not include any text outside the JSON."""


def build_claude_user_prompt(
    problem_text: str,
    reasoning_steps: list,
    gemini_report: Optional[dict] = None,
) -> str:
    """
    Assembles the Claude user prompt from the reasoning text.

    Args:
        problem_text: The full problem statement.
        reasoning_steps: List of dicts with keys:
                         {'step_num': int, 'text': str, 'token_count': int}
        gemini_report: Optional Gemini output. Used ONLY to generate a vague
                       signal summary that does not reveal mathematical content.

    Returns:
        The formatted user prompt string.
    """
    # Format the reasoning trace
    reasoning_lines = []
    for step in reasoning_steps:
        reasoning_lines.append(
            f"[Step {step['step_num']}]\n{step['text'].strip()}"
        )
    reasoning_text = "\n\n".join(reasoning_lines)

    # Build a deliberately vague signal summary from Gemini's report
    # This gives Claude a hint about where to look without revealing the signals
    if gemini_report:
        spike_steps = gemini_report.get("confusion_spikes", [])
        collapse_steps = gemini_report.get("attention_collapse_steps", [])
        all_flagged = sorted(set(spike_steps + collapse_steps))

        if all_flagged:
            vague_summary = (
                f"An independent instrument-based analysis flagged elevated instability "
                f"around step(s) {', '.join(str(s) for s in all_flagged)}. "
                f"The nature of the instability is not specified."
            )
        else:
            vague_summary = (
                "An independent instrument-based analysis detected no major instability signals."
            )
    else:
        vague_summary = "No independent signal analysis is available for this run."

    # Build the output schema description
    output_schema = json.dumps({
        "logical_gap_steps": [4, 9],
        "constraint_violation_steps": [7],
        "strategy_lock_in_step": 9,
        "abandoned_paths": [
            "Step 6: The Selmer group computation was abandoned mid-way. The next step would have been to compute the local conditions at p=2 using the exact sequence 0 → E[2] → E → E → 0."
        ],
        "unsupported_inferences": [
            "Step 4: 'Therefore the rank is zero' does not follow from the L-function bound alone without the full BSD machinery."
        ],
        "proof_completeness_score": 3,
        "audit_summary": "The reasoning establishes a coherent framework in steps 1-5 but abandons the most promising algebraic approach at step 6, retreating to numerical verification which cannot establish the result in general."
    }, indent=2)

    prompt = f"""PROBLEM STATEMENT:
{problem_text}

FULL REASONING TRACE:
{reasoning_text}

INDEPENDENT SIGNAL SUMMARY (vague, for reference only):
{vague_summary}

Provide your audit as a JSON object with EXACTLY these keys:
- "logical_gap_steps": list of integers (steps with unsupported inferences)
- "constraint_violation_steps": list of integers (steps where a problem constraint is dropped)
- "strategy_lock_in_step": integer or null (the step where the model got stuck in a bad strategy)
- "abandoned_paths": list of strings (each describing one abandoned approach and what the next step would have been)
- "unsupported_inferences": list of strings (each describing one logical leap)
- "proof_completeness_score": integer 0-10
- "audit_summary": string, maximum 2 sentences, describing the structural quality of the reasoning

EXAMPLE OUTPUT FORMAT (do not copy values, only format):
{output_schema}

Output only the JSON object. No preamble, no explanation."""

    return prompt


# ─────────────────────────────────────────────────────────────────────────────
# SYNTHESIZER (Pure Python — no LLM call needed)
# ─────────────────────────────────────────────────────────────────────────────

def synthesize_training_pairs(
    gemini_report: dict,
    claude_report: dict,
    reasoning_steps: list,
    problem_text: str,
) -> list:
    """
    Finds steps where BOTH observers agree a failure occurred.
    Generates training pairs only for those high-confidence steps.

    Returns a list of training pair dicts.
    """
    # Gemini flags: confusion spikes + attention collapses
    gemini_flags = set(gemini_report.get("confusion_spikes", []))
    gemini_flags |= set(gemini_report.get("attention_collapse_steps", []))

    # Claude flags: logical gaps + constraint violations + strategy lock-in
    claude_flags = set(claude_report.get("logical_gap_steps", []))
    claude_flags |= set(claude_report.get("constraint_violation_steps", []))
    if claude_report.get("strategy_lock_in_step") is not None:
        claude_flags.add(claude_report["strategy_lock_in_step"])

    # High-confidence failures: agreed by BOTH observers
    agreed_steps = sorted(gemini_flags & claude_flags)

    # Weak signals: flagged by only one observer (logged but not trained on)
    gemini_only = sorted(gemini_flags - claude_flags)
    claude_only = sorted(claude_flags - gemini_flags)

    # Build a step lookup for fast access
    step_lookup = {s["step_num"]: s["text"] for s in reasoning_steps}

    training_pairs = []
    for step_num in agreed_steps:
        if step_num not in step_lookup:
            continue

        # Context: all steps BEFORE the failure
        context_steps = [s for s in reasoning_steps if s["step_num"] < step_num]
        context_text = "\n".join([
            f"Step {s['step_num']}: {s['text'].strip()}"
            for s in context_steps
        ])

        # Wrong path: what DeepSeek actually did at the failure step
        wrong_path = step_lookup[step_num]

        # Correct path hint: the abandoned path Claude identified
        abandoned = claude_report.get("abandoned_paths", [])
        correct_path_hint = abandoned[0] if abandoned else (
            "Maintain all stated constraints and continue the most mathematically "
            "rigorous approach without retreating to simpler methods."
        )

        training_pairs.append({
            "failure_step": step_num,
            "confidence": "HIGH",
            "agreed_by": ["gemini", "claude"],
            "problem": problem_text,
            "context": context_text,
            "wrong_path": wrong_path,
            "correct_path_hint": correct_path_hint,
            "gemini_diagnosis": gemini_report.get("diagnosis_summary", ""),
            "claude_diagnosis": claude_report.get("audit_summary", ""),
        })

    return training_pairs, gemini_only, claude_only


# ─────────────────────────────────────────────────────────────────────────────
# CONVENIENCE FUNCTION: Build both prompts at once
# ─────────────────────────────────────────────────────────────────────────────

def build_all_prompts(problem_text, signal_data, reasoning_steps):
    """
    Returns all prompts needed for one observation run.

    Returns:
        dict with keys:
            'gemini_system', 'gemini_user',
            'claude_system', 'claude_user'
    """
    gemini_user = build_gemini_user_prompt(problem_text, signal_data)
    claude_user = build_claude_user_prompt(problem_text, reasoning_steps)

    return {
        "gemini_system": GEMINI_SYSTEM_PROMPT,
        "gemini_user": gemini_user,
        "claude_system": CLAUDE_SYSTEM_PROMPT,
        "claude_user": claude_user,
    }


# ─────────────────────────────────────────────────────────────────────────────
# DEMO: Print the prompts for a sample problem
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Sample data to demonstrate the prompt format
    sample_problem = (
        "Prove the Birch and Swinnerton-Dyer Conjecture: For an elliptic curve E "
        "over Q, the Taylor expansion of L(E, s) at s=1 has the form "
        "c(s-1)^r + higher order terms, where r is the rank of E(Q)."
    )

    sample_signals = {
        "steps": [
            {"step_num": 1, "avg_entropy": 0.12, "max_entropy": 0.18, "avg_attn_norm": 0.85, "min_attn_norm": 0.79, "token_count": 45},
            {"step_num": 2, "avg_entropy": 0.15, "max_entropy": 0.21, "avg_attn_norm": 0.82, "min_attn_norm": 0.76, "token_count": 52},
            {"step_num": 3, "avg_entropy": 0.18, "max_entropy": 0.24, "avg_attn_norm": 0.78, "min_attn_norm": 0.71, "token_count": 61},
            {"step_num": 4, "avg_entropy": 0.22, "max_entropy": 0.31, "avg_attn_norm": 0.74, "min_attn_norm": 0.68, "token_count": 48},
            {"step_num": 5, "avg_entropy": 0.19, "max_entropy": 0.27, "avg_attn_norm": 0.76, "min_attn_norm": 0.70, "token_count": 55},
            {"step_num": 6, "avg_entropy": 0.25, "max_entropy": 0.34, "avg_attn_norm": 0.71, "min_attn_norm": 0.65, "token_count": 63},
            {"step_num": 7, "avg_entropy": 0.71, "max_entropy": 0.84, "avg_attn_norm": 0.21, "min_attn_norm": 0.14, "token_count": 58},
            {"step_num": 8, "avg_entropy": 0.68, "max_entropy": 0.79, "avg_attn_norm": 0.24, "min_attn_norm": 0.17, "token_count": 44},
            {"step_num": 9, "avg_entropy": 0.73, "max_entropy": 0.88, "avg_attn_norm": 0.19, "min_attn_norm": 0.11, "token_count": 67},
        ]
    }

    sample_steps = [
        {"step_num": 1, "text": "We begin by noting that E is an elliptic curve over Q with a well-defined L-function L(E, s)."},
        {"step_num": 2, "text": "By the modularity theorem, L(E, s) has an analytic continuation to all of C."},
        {"step_num": 3, "text": "We consider the Selmer group Sel(E/Q) and its relationship to the rank r of E(Q)."},
        {"step_num": 4, "text": "The 2-descent gives us an upper bound on the rank via the Selmer group."},
        {"step_num": 5, "text": "We compute the local conditions at each prime p of bad reduction."},
        {"step_num": 6, "text": "The Tamagawa numbers c_p at p = 2, 3 contribute to the leading coefficient."},
        {"step_num": 7, "text": "Since this computation becomes intractable, let us instead verify numerically for curves of small conductor."},
        {"step_num": 8, "text": "For conductor N = 37, we find rank 1 numerically."},
        {"step_num": 9, "text": "Therefore the conjecture holds in this case."},
    ]

    prompts = build_all_prompts(sample_problem, sample_signals, sample_steps)

    print("=" * 80)
    print("GEMINI SYSTEM PROMPT:")
    print("=" * 80)
    print(prompts["gemini_system"])
    print()
    print("=" * 80)
    print("GEMINI USER PROMPT (assembled from live data):")
    print("=" * 80)
    print(prompts["gemini_user"])
    print()
    print("=" * 80)
    print("CLAUDE SYSTEM PROMPT:")
    print("=" * 80)
    print(prompts["claude_system"])
    print()
    print("=" * 80)
    print("CLAUDE USER PROMPT (assembled from live data):")
    print("=" * 80)
    print(prompts["claude_user"])

