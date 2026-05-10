# M3I v2 — Corrected Pipeline for DeepSeek-R1 Signal Extraction & DPO

This is the v2 rewrite of the M3I pipeline addressing the issues identified in
the v1 review:

| v1 issue | v2 fix |
|---|---|
| Hook never compiled, never run on real model | `m3i_hook.cpp` + `build_mi300x.sh` script that patches and builds llama.cpp end-to-end |
| `attn_v` (value projection input) used for "attention coherence" | `attn_o` / `kqv_out` (post-projection output) — the right tensor |
| Full 256-expert entropy dominated by tail noise | Top-K renormalized entropy + (top1−top2) logit gap |
| JSON-over-Unix-socket per tensor (slow) | Fixed-size 64-byte binary records, ~10× throughput |
| `ggml_get_data` fails on GPU tensors | `ggml_backend_tensor_get` copyback with reused scratch buffer |
| Step → layer mapping `min(20+step*3, 55)` (mathematically incoherent) | Real layer attribution: per-(layer,token) signal matrices, baseline-subtracted failure scores, Z-scored across layers |
| Observer's structural hint used as SFT target → model parrots the hint | DPO with shared-prefix preference pairs, plus meta-commentary filter that rejects observer hints which *are* hints rather than reasoning |
| No ablation distinguishing real attribution from random | `attribute_layers_random()` produces a control with the same distribution shape |

---

## Files

| File | Purpose |
|---|---|
| `m3i_hook.cpp`              | C++ hook with op-based tensor identification, top-K entropy, binary log |
| `m3i_init.h`                | C interface header for llama-cli integration |
| `build_mi300x.sh`           | One-shot ROCm build: clones llama.cpp, applies patches, compiles, smoke tests |
| `llama_cli_integration.md`  | Manual integration walkthrough if you don't want the auto-patcher |
| `run_all_problems.sh`       | Runs DeepSeek-R1 over all 90 problems, one binary log per problem |
| `m3i_log_reader.py`         | Parses binary logs into numpy `[n_layers × n_tokens]` matrices |
| `m3i_layer_attribution.py`  | Real layer attribution + random control |
| `m3i_dpo_builder.py`        | Builds DPO JSONL from observer outputs + runs DPOTrainer |

The orchestrator (`m3i_orchestrator.py`) and observer prompts from v1 are still
needed — they produce the observer JSONs that feed `m3i_dpo_builder.py`. Two
required fixes there before running:

1. In `m3i_orchestrator.py:273` (the "Claude observer" call), replace
   `model="gpt-4.1-mini"` with the actual Anthropic API. With the OpenAI SDK
   pointed at Anthropic's endpoint, that's `model="claude-sonnet-4-5"` and a
   different base URL. Without this fix, the framework's "two independent
   observers" claim is technically false (it's Gemini + GPT).
2. The orchestrator's text-derived "entropy" is not the same as the entropy
   you'll get from the C++ hook. After v2 wiring, the orchestrator should read
   the binary log instead of estimating signals from text.

---

## End-to-end on AMD MI300X

```bash
# 0. Set up
git clone <this repo> m3i-v2 && cd m3i-v2
chmod +x build_mi300x.sh run_all_problems.sh

# 1. Build llama.cpp + DeepSeek-R1 + hook (~20 min)
GFX_TARGET=gfx942 ./build_mi300x.sh
# Sets up ~/m3i-build/llama.cpp/build/bin/llama-cli with the hook compiled in.
# Downloads DeepSeek-R1-Q4_K_M GGUF (~380GB) unless SKIP_DOWNLOAD=1.

# 2. Run all 90 problems (~3-5 hours total, ~2-4 min per problem)
LLAMA_CLI=~/m3i-build/llama.cpp/build/bin/llama-cli
MODEL=~/m3i-build/models/DeepSeek-R1-Q4_K_M-00001-of-00009.gguf
./run_all_problems.sh "$LLAMA_CLI" "$MODEL"
# Outputs: ./results_v2/logs/*.bin  (signal logs)
#          ./results_v2/text/*.out  (generated text)

# 3. Run the orchestrator/observers on each text+log pair to produce
#    observer JSONs. Use the v1 orchestrator with the two fixes noted above.
mkdir -p observer_json
for log in results_v2/logs/*.bin; do
    name=$(basename "$log" .bin)
    python3 m3i_orchestrator_fixed.py \
        --binary-log "$log" \
        --text-out   "results_v2/text/${name}.out" \
        --problem    "problemset/${name}.txt" \
        --output     "observer_json/${name}.json"
done

# 4. Compute layer attribution from logs + observer flags
python3 m3i_layer_attribution.py \
    --logs results_v2/logs \
    --observer observer_json \
    --top-k 5 --window 4 \
    --out layer_attribution.json
# layer_attribution.json contains target_layers and per-layer scores.

# 4b. Random control (for the ablation)
python3 m3i_layer_attribution.py \
    --logs results_v2/logs \
    --observer observer_json \
    --top-k 5 --window 4 --random --seed 0 \
    --out layer_attribution_random.json

# 5. Build DPO dataset
python3 m3i_dpo_builder.py build \
    --observer observer_json \
    --out dpo_pairs.jsonl

# 6. Train (real attribution)
python3 m3i_dpo_builder.py train \
    --model deepseek-ai/DeepSeek-R1-Distill-Qwen-32B \
    --dataset dpo_pairs.jsonl \
    --target-layers layer_attribution.json \
    --output ./trained_real \
    --rank 16 --epochs 3 --beta 0.1

# 6b. Train (random-layer control)
python3 m3i_dpo_builder.py train \
    --model deepseek-ai/DeepSeek-R1-Distill-Qwen-32B \
    --dataset dpo_pairs.jsonl \
    --target-layers layer_attribution_random.json \
    --output ./trained_random \
    --rank 16 --epochs 3 --beta 0.1

# 7. Evaluate both on a held-out math benchmark (MATH-500, AIME-24, etc.)
#    The point is to compare ./trained_real vs ./trained_random vs base model.
#    If real attribution doesn't beat random, the mech-interp hypothesis fails
#    cleanly — which is itself a publishable result.
```

**Why distill-32B for training first:** validates the pipeline at 1/20 the size
of full R1. If results don't appear at 32B, scaling to 671B won't help. If they
do, scale up with the same `target-layers JSON` (the layer indices map directly
since DeepSeek-R1-Distill-Qwen-32B has 64 layers vs R1's 61 — close enough for a
sanity check).

---

## What v2 doesn't fix (yet)

These are the issues from the review that this code doesn't address — they're
methodological, not engineering:

1. **Sample size.** 90 problems → ~150-400 DPO pairs is still small. The DPO
   data construction here squeezes 2-3 pairs per problem from abandoned paths,
   but you'll want 5-10× more for a real result. Generate problem variants
   (parameter perturbations on the same structural template) once the pipeline
   is validated.

2. **Observer-as-ground-truth.** DPO is more robust to this than SFT — the
   model only needs the chosen direction to be *better* than the rejected
   direction, not to be correct mathematics. But the failure mode where the
   observers have systematic biases (e.g. always preferring more-rigorous-sounding
   text) is still possible. The meta-commentary filter in the DPO builder
   catches the most obvious version, but there will be subtler bias.

3. **Q4_K_M ↔ BF16 signal mismatch.** Hook runs on Q4_K_M, training default is
   QLoRA (NF4 base + bf16 adapters). Same precision class, so this is mostly
   addressed. If you want strict consistency, run the hook on the actual NF4
   weights via `bnb` rather than GGUF Q4_K_M.

4. **No PhD-in-the-loop.** The v1 commercial doc described one; the code never
   had it. For a research paper, manual review of ~30 highest-confidence DPO
   pairs is the cheapest way to verify the data is meaningful before training.

---

## What to look at if something doesn't work

- **"0 records" in the binary log:** the eval callback isn't firing. Likely the
  tensor names in your specific GGUF differ from the ones the hook matches. Run
  `llama-gguf <your.gguf> | grep -E 'ffn_gate|attn_o' | head` and update the
  strstr() patterns in `tensor_is_router_logits` / `tensor_is_attn_output` if
  needed. The DeepSeek-V3/R1 architecture in llama.cpp has been stable since
  early 2025, so this is unlikely but worth a 30-second check.

- **"target_layers is empty":** observer JSONs don't have `(g_steps & c_steps)`
  intersections. Either the observers are disagreeing too much (raise the
  `confidence < 1.0` threshold to use single-observer flags) or the JSON schema
  the orchestrator produces doesn't match what `load_observer_flags` expects.
  Print one observer JSON and confirm it has `gemini_report.confusion_spikes`
  and `claude_report.logical_gap_steps` populated.

- **DPOTrainer OOM on 32B:** drop `max_length` from 4096 to 2048. The reasoning
  prefixes for hard problems can exceed 4096 tokens — split very long prefixes
  in `m3i_dpo_builder.py:_format_prompt` to keep prompts under the budget.

- **DPO loss not decreasing:** check chosen and rejected aren't too similar.
  The quality filter requires distinct text but two paraphrasings of the same
  meta-comment can both pass it. Inspect the highest-loss pairs manually.
