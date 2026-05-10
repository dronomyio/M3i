source ~/m3i-venv/bin/activate

# point eval at crypto held-out
sed -i 's|HELDOUT.*=.*|HELDOUT    = "./heldout_crypto.txt"|' m3i_eval_heldout.py
# rename outputs so we don't clobber any existing
sed -i 's|eval_base.jsonl|eval_base_crypto.jsonl|; s|eval_lora.jsonl|eval_lora_crypto.jsonl|' m3i_eval_heldout.py

# run it
python3 m3i_eval_heldout.py 2>&1 | tee eval_crypto_existing_adapter.log
