# all crypto problem names — 40 of them
ls results_v2/text/ | grep '^crypto_' | sed 's/\.out$//' | sort -u \
    > problems_crypto_all.txt
echo "total crypto problems: $(wc -l < problems_crypto_all.txt)"

# deterministic 90/10 split (seed 42)
python3 - <<'PY'
import random
random.seed(42)
with open("problems_crypto_all.txt") as f:
    probs = sorted(line.strip() for line in f if line.strip())
random.shuffle(probs)
n_held = max(1, len(probs) // 10)
held, train = sorted(probs[:n_held]), sorted(probs[n_held:])
open("heldout_crypto.txt", "w").write("\n".join(held) + "\n")
open("train_crypto.txt",   "w").write("\n".join(train) + "\n")
print(f"train: {len(train)}   held-out: {len(held)}")
PY
