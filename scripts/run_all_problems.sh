#!/usr/bin/env bash
# run_all_problems.sh — runs DeepSeek over every problem with one binary log per
# problem. Non-interactive: prompt comes via -p, /exit is piped to stdin so
# llama-cli always terminates after the single response.

set -euo pipefail

LLAMA_CLI="${1:?Usage: $0 <llama-cli> <model.gguf>}"
MODEL="${2:?Usage: $0 <llama-cli> <model.gguf>}"
OUT_DIR="${OUT_DIR:-./results_v2}"
N_PREDICT="${N_PREDICT:-800}"
TEMP="${TEMP:-0.6}"
SAMPLE_EVERY="${SAMPLE_EVERY:-1}"
NGL="${NGL:-999}"

mkdir -p "$OUT_DIR/logs" "$OUT_DIR/text"

mapfile -t PROBLEMS < <(ls problemset/*.txt 2>/dev/null; \
                       ls problemset_crypto/*.txt 2>/dev/null)

[[ ${#PROBLEMS[@]} -gt 0 ]] || { echo "ERROR: no problems found"; exit 1; }
echo "[M3I] Found ${#PROBLEMS[@]} problems"

i=0
for prob in "${PROBLEMS[@]}"; do
    i=$((i+1))
    name=$(basename "$prob" .txt)
    log="$OUT_DIR/logs/$name.bin"
    txt="$OUT_DIR/text/$name.out"

    # Skip only if log is non-empty AND has at least 100 records (filter stale)
    if [[ -f "$log" ]]; then
        sz=$(stat -c%s "$log" 2>/dev/null || echo 0)
        if (( sz > 6400 )); then   # > 100 records of 64 bytes
            echo "[$i/${#PROBLEMS[@]}] $name — already done ($((sz/64)) records), skipping"
            continue
        fi
    fi

    echo "[$i/${#PROBLEMS[@]}] $name — running..."

    # Read prompt content
    PROMPT_TEXT=$(cat "$prob")

    # Run with env vars on the SAME line as the command. Pipe /exit so the
    # interactive REPL always terminates after the first response.
    echo "/exit" | M3I_LOG_PATH="$log" M3I_SAMPLE_EVERY="$SAMPLE_EVERY" \
        "$LLAMA_CLI" \
            -m "$MODEL" \
            -p "$PROMPT_TEXT" \
            -n "$N_PREDICT" \
            --temp "$TEMP" \
            -ngl "$NGL" \
            -st \
            --simple-io \
            --no-display-prompt \
            > "$txt" 2>&1 || {
                echo "  [WARN] llama-cli exit non-zero for $name (continuing)"
            }

    sz=$(stat -c%s "$log" 2>/dev/null || echo 0)
    echo "  → log: $((sz/64)) records, text: $(wc -l < "$txt") lines"
done

echo "[M3I] Done. Logs in $OUT_DIR/logs/, text in $OUT_DIR/text/"
