#!/usr/bin/env python3

import subprocess, pathlib
patch_script = pathlib.Path(__file__).parent / "patches" / "apply_compat_patches.py"
if patch_script.exists():
    subprocess.check_call(["python3", str(patch_script)])

"""M3I held-out generation eval — base vs LoRA, JSONL output for observer audit."""
import json, os
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

MODEL_DIR  = os.path.expanduser("~/m3i-build/models/DeepSeek-V2-Lite-Chat-HF")
ADAPTER    = os.environ.get("M3I_ADAPTER", "./v2lite_lora_attribution/final")
HELDOUT    = os.environ.get("M3I_HELDOUT", "./heldout_crypto.txt")
RESULTS_V2 = "./results_v2/text"
OUT_BASE   = os.environ.get("M3I_OUT_BASE", "./eval_base_crypto.jsonl")
OUT_LORA   = os.environ.get("M3I_OUT_LORA", "./eval_lora_crypto.jsonl")
MAX_NEW    = 512
DTYPE      = torch.bfloat16

def load_prompt(name: str) -> str:
    """Prompt lines in results_v2/text/<name>.out start with '> '."""
    path = Path(RESULTS_V2) / f"{name}.out"
    lines = [ln[2:].rstrip("\n") for ln in path.read_text().splitlines() if ln.startswith("> ")]
    if not lines:
        raise ValueError(f"no '> ' prompt lines in {path}")
    return "\n".join(lines).strip()

print(f"[cfg] MODEL  = {MODEL_DIR}")
print(f"[cfg] ADAPTER= {ADAPTER}")
print(f"[cfg] HELDOUT= {HELDOUT}")
print(f"[cfg] OUT_BASE={OUT_BASE}")
print(f"[cfg] OUT_LORA={OUT_LORA}")

problems = [ln.strip() for ln in open(HELDOUT) if ln.strip()]
print(f"[info] {len(problems)} held-out problems")

tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token

print("[info] loading base model")
base = AutoModelForCausalLM.from_pretrained(
    MODEL_DIR, torch_dtype=DTYPE, trust_remote_code=True, device_map="cuda",
)
base.eval()

@torch.inference_mode()
def generate(model, prompt: str) -> str:
    inputs = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True, return_tensors="pt",
    ).to(model.device)
    out = model.generate(
        inputs,
        max_new_tokens=MAX_NEW,
        do_sample=False,
        use_cache=True,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
    )
    return tok.decode(out[0, inputs.shape[-1]:], skip_special_tokens=True)

def run(model, out_path: str, label: str):
    print(f"[info] generating with {label}")
    with open(out_path, "w") as f:
        for p in problems:
            prompt = load_prompt(p)
            text   = generate(model, prompt)
            f.write(json.dumps({"problem": p, "prompt": prompt, "output": text}) + "\n")
            f.flush()
            print(f"  [{label}] {p}  ({len(text)} chars)")

run(base, OUT_BASE, "BASE")

print(f"[info] attaching LoRA adapter from {ADAPTER}")
lora = PeftModel.from_pretrained(base, ADAPTER)
lora.eval()
run(lora, OUT_LORA, "LORA")

print(f"[done] {OUT_BASE} / {OUT_LORA}")
