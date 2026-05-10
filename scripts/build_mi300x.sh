#!/usr/bin/env bash
# build_mi300x.sh — one-shot build of llama.cpp + DeepSeek-R1 hook on AMD MI300X
#
# Verified target: AMD Developer Cloud MI300X instance, ROCm 6.2+, Ubuntu 22.04.
# Should also work on MI250X (gfx90a) by changing AMDGPU_TARGETS below.
#
# Prerequisites (one-time setup on a fresh MI300X instance):
#   sudo apt update && sudo apt install -y cmake ninja-build git build-essential
#   # ROCm should already be installed on AMD Developer Cloud; verify with:
#   rocminfo | head -5
#
# Usage:
#   chmod +x build_mi300x.sh
#   ./build_mi300x.sh

set -euo pipefail

# ─── Config ──────────────────────────────────────────────────────────────────
LLAMA_REPO="${LLAMA_REPO:-https://github.com/ggml-org/llama.cpp.git}"
LLAMA_REF="${LLAMA_REF:-master}"   # Pin a specific commit for reproducibility
WORKDIR="${WORKDIR:-$HOME/m3i-build}"
M3I_SRC="${M3I_SRC:-$(pwd)}"        # Where m3i_hook.cpp + m3i_init.h live
GFX_TARGET="${GFX_TARGET:-gfx942}" # MI300X = gfx942, MI250X = gfx90a, MI100 = gfx908

# DeepSeek-R1 GGUF source. Q4_K_M ≈ 380GB (split across multiple files).
# bartowski's GGUFs are reliable; alternatives: unsloth, TheBloke (older).
HF_REPO="${HF_REPO:-bartowski/DeepSeek-R1-GGUF}"
HF_PATTERN="${HF_PATTERN:-DeepSeek-R1-Q4_K_M*.gguf}"

# ─── Pre-flight ──────────────────────────────────────────────────────────────
echo "[M3I] Checking prerequisites..."
command -v hipcc >/dev/null || { echo "ERROR: hipcc not found. Is ROCm installed?"; exit 1; }
command -v cmake >/dev/null || { echo "ERROR: cmake not found. apt install cmake"; exit 1; }
command -v git   >/dev/null || { echo "ERROR: git not found"; exit 1; }
command -v python3 >/dev/null || { echo "ERROR: python3 not found"; exit 1; }

# Verify the M3I source files are findable
[[ -f "$M3I_SRC/m3i_hook.cpp" ]] || { echo "ERROR: $M3I_SRC/m3i_hook.cpp not found"; exit 1; }
[[ -f "$M3I_SRC/m3i_init.h" ]]   || { echo "ERROR: $M3I_SRC/m3i_init.h not found";   exit 1; }

# Check GPU is visible
echo "[M3I] GPUs visible to ROCm:"
rocminfo | grep -E "Name:|Marketing Name:" | head -8 || true

mkdir -p "$WORKDIR"
cd "$WORKDIR"

# ─── Clone llama.cpp ─────────────────────────────────────────────────────────
if [[ ! -d llama.cpp ]]; then
    echo "[M3I] Cloning llama.cpp..."
    git clone "$LLAMA_REPO" llama.cpp
fi
cd llama.cpp
git fetch origin
git checkout "$LLAMA_REF"
echo "[M3I] llama.cpp at $(git rev-parse --short HEAD)"

# ─── Drop in the M3I source ──────────────────────────────────────────────────
echo "[M3I] Installing M3I hook source..."
cp "$M3I_SRC/m3i_hook.cpp" .
cp "$M3I_SRC/m3i_init.h"   .

# ─── Apply the build patch ───────────────────────────────────────────────────
# Locate the main.cpp directory (varies by llama.cpp version)
if   [[ -d tools/main ]];    then MAIN_DIR="tools/main"
elif [[ -d examples/main ]]; then MAIN_DIR="examples/main"
else
    echo "ERROR: cannot locate main.cpp directory in llama.cpp checkout"
    exit 1
fi
echo "[M3I] main.cpp directory: $MAIN_DIR"

# Append the M3I source to the main target (idempotent)
if ! grep -q "m3i_hook.cpp" "$MAIN_DIR/CMakeLists.txt"; then
    cat >> "$MAIN_DIR/CMakeLists.txt" << 'EOF'

# ─── M3I hook ──────────────────────────────────────────────────────────────
target_sources(llama-cli PRIVATE
    ${CMAKE_SOURCE_DIR}/m3i_hook.cpp
)
target_include_directories(llama-cli PRIVATE ${CMAKE_SOURCE_DIR})
EOF
    echo "[M3I] Patched $MAIN_DIR/CMakeLists.txt"
else
    echo "[M3I] $MAIN_DIR/CMakeLists.txt already patched"
fi

# Patch main.cpp (idempotent — only insert if marker absent)
MAIN_CPP="$MAIN_DIR/main.cpp"
if ! grep -q '#include "m3i_init.h"' "$MAIN_CPP"; then
    echo "[M3I] Patching $MAIN_CPP..."
    # Insert include after the last existing #include
    python3 - "$MAIN_CPP" << 'PYEOF'
import re, sys
p = sys.argv[1]
src = open(p).read()
# Insert #include after the last #include line in the prologue
m = list(re.finditer(r'^#include[^\n]*\n', src, re.MULTILINE))
if not m:
    print("ERROR: no #include lines found in main.cpp", file=sys.stderr); sys.exit(2)
last = m[-1]
new_src = src[:last.end()] + '#include "m3i_init.h"\n' + src[last.end():]
# Insert init+callback registration after llama_init_from_model / llama_new_context_with_model
patt = r'(llama_context\s*\*\s*ctx\s*=\s*llama_(?:init_from_model|new_context_with_model)\([^;]*\);)'
m2 = re.search(patt, new_src)
if m2:
    insertion = """
    // ─── M3I hook initialization ────────────────────────────────────────────
    {
        const char * m3i_log = std::getenv("M3I_LOG_PATH");
        int sample_every = 4;
        if (const char * s = std::getenv("M3I_SAMPLE_EVERY")) {
            sample_every = std::atoi(s);
            if (sample_every < 1) sample_every = 1;
        }
        if (m3i_log && ctx) {
            if (m3i_init(m3i_log, sample_every) == 0) {
                llama_set_eval_callback(ctx, m3i_eval_callback, nullptr);
                fprintf(stderr, "[M3I] Hook registered on llama context\\n");
            }
        }
    }
"""
    new_src = new_src[:m2.end()] + insertion + new_src[m2.end():]

# Insert advance_token call after common_sampler_accept
patt2 = r'(common_sampler_accept\([^;]*\);)'
m3 = re.search(patt2, new_src)
if m3:
    advance = """
        // ─── M3I per-token advance ─────────────────────────────────────────
        {
            const std::string m3i_tok_str = common_token_to_piece(ctx, id);
            m3i_advance_token((int32_t)id, m3i_tok_str.c_str());
        }
"""
    new_src = new_src[:m3.end()] + advance + new_src[m3.end():]

# Insert shutdown before the final return in main()
new_src = re.sub(r'(\n\s*return\s+0\s*;\s*\n\s*\}\s*$)',
                 '\n    m3i_shutdown();\\1', new_src, count=1)

open(p, 'w').write(new_src)
print("[M3I] main.cpp patched")
PYEOF
else
    echo "[M3I] main.cpp already patched"
fi

# ─── Configure & build ───────────────────────────────────────────────────────
echo "[M3I] Configuring CMake (HIP backend, target $GFX_TARGET)..."
cmake -S . -B build \
    -DGGML_HIP=ON \
    -DAMDGPU_TARGETS="$GFX_TARGET" \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=ON \
    -DGGML_HIP_GRAPHS=ON

echo "[M3I] Building (-j$(nproc))..."
cmake --build build --config Release --target llama-cli llama-gguf -j"$(nproc)"

# ─── Verify ──────────────────────────────────────────────────────────────────
LLAMA_CLI="$WORKDIR/llama.cpp/build/bin/llama-cli"
[[ -x "$LLAMA_CLI" ]] || { echo "ERROR: llama-cli did not build"; exit 1; }
echo "[M3I] Built: $LLAMA_CLI"
echo "[M3I]   Size: $(du -h "$LLAMA_CLI" | cut -f1)"

# ─── Optionally download the model ───────────────────────────────────────────
if [[ "${SKIP_DOWNLOAD:-0}" != "1" ]]; then
    echo "[M3I] Downloading DeepSeek-R1 GGUF (this can take 30+ min for Q4_K_M)..."
    pip install -q huggingface_hub
    huggingface-cli download "$HF_REPO" \
        --include "$HF_PATTERN" \
        --local-dir "$WORKDIR/models/" \
        --local-dir-use-symlinks False
fi

# ─── Smoke test ──────────────────────────────────────────────────────────────
FIRST_GGUF=$(ls "$WORKDIR/models/"*.gguf 2>/dev/null | head -1 || true)
if [[ -n "$FIRST_GGUF" ]]; then
    echo "[M3I] Smoke test on $FIRST_GGUF..."
    M3I_LOG_PATH=/tmp/m3i_smoke.bin "$LLAMA_CLI" \
        -m "$FIRST_GGUF" \
        -p "What is 2+2?" -n 20 --temp 0 -ngl 999 2>&1 | tail -20

    echo "[M3I] Smoke test log size:"
    ls -la /tmp/m3i_smoke.bin /tmp/m3i_smoke.bin.tokens.tsv 2>/dev/null
    python3 -c "
import os, struct
sz = os.path.getsize('/tmp/m3i_smoke.bin')
print(f'  binary records: {sz // 64}')
if sz % 64 != 0:
    print('  WARNING: log size not a multiple of 64')
"
fi

echo
echo "─────────────────────────────────────────────────────────────────────────"
echo "[M3I] Build complete."
echo "[M3I] llama-cli: $LLAMA_CLI"
echo "[M3I] To run a problem with signal extraction:"
echo "      M3I_LOG_PATH=/tmp/results/probname.bin $LLAMA_CLI \\"
echo "          -m \$MODEL -f problems/probname.txt -n 2000 --temp 0.6 -ngl 999"
echo "─────────────────────────────────────────────────────────────────────────"
