# --- 1. System packages (one time) ---
sudo apt-get update
sudo apt-get install -y python3-venv python3-full

# --- 2. Create + activate venv ---
python3 -m venv ~/m3i-venv
source ~/m3i-venv/bin/activate

# --- 3. Modern pip (avoids resolver bugs) ---
pip install --upgrade pip wheel setuptools

# --- 4. ROCm torch + helpers, all from the ROCm index ---
pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/rocm7.1 \
    torch==2.10.0 pytorch-triton-rocm \
    filelock fsspec jinja2 networkx "sympy>=1.13" typing-extensions

# --- 5. Transformers stack — only-if-needed prevents pip from "upgrading" torch to CUDA ---
pip install --no-cache-dir --upgrade-strategy only-if-needed \
    "transformers>=4.45,<4.50" \
    tokenizers \
    "peft>=0.13,<0.20" \
    accelerate datasets numpy safetensors

# --- 6. Verify torch is still ROCm and GPU is visible ---
python3 - <<'PY'
import torch, transformers, peft
assert "rocm" in torch.__version__, f"torch is NOT ROCm: {torch.__version__}"
assert torch.cuda.is_available(), "GPU not visible to torch"
print("torch:       ", torch.__version__)
print("transformers:", transformers.__version__)
print("peft:        ", peft.__version__)
print("GPU:         ", torch.cuda.get_device_name(0))
PY
