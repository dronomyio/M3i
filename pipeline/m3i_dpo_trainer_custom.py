#!/usr/bin/env python3
"""
m3i_dpo_trainer_custom.py — Self-contained DPO LoRA trainer.

Deps: torch + transformers + peft only. No TRL, no version conflicts.
Implements DPO loss directly: ~30 lines of math, plus a standard training loop.
"""
import os, json, math
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, TaskType

# ── Config ──────────────────────────────────────────────────────────────
MODEL_PATH    = os.path.expanduser("~/m3i-build/models/DeepSeek-V2-Lite-Chat-HF")
DATASET_FILE  = "dpo_pairs.jsonl"
OUTPUT_DIR    = "./v2lite_lora_attribution"
TARGET_LAYERS = [6, 7, 8, 10, 13]
DPO_BETA      = 0.1
MAX_LENGTH    = 1024
BATCH_SIZE    = 1
GRAD_ACCUM    = 4
LR            = 5e-5
EPOCHS        = 3
LOG_EVERY     = 5
EVAL_FRAC     = 0.1
SEED          = 42

torch.manual_seed(SEED)


# ── Dataset ─────────────────────────────────────────────────────────────
class DPODataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_length=MAX_LENGTH):
        self.tok = tokenizer
        self.max_length = max_length
        self.examples = [json.loads(l) for l in open(jsonl_path) if l.strip()]
        print(f"  loaded {len(self.examples)} pairs from {jsonl_path}")

    def __len__(self):
        return len(self.examples)

    def _tokenize(self, prompt, response):
        # Tokenize prompt alone to find prompt length, then prompt+response
        prompt_ids = self.tok(prompt, add_special_tokens=False).input_ids
        full = prompt + "\n\n" + response + (self.tok.eos_token or "")
        full_ids = self.tok(full, add_special_tokens=False, truncation=True,
                            max_length=self.max_length).input_ids
        # Build labels: -100 for prompt tokens, real token id for response tokens
        prompt_len = min(len(prompt_ids) + 2, len(full_ids))  # +2 for "\n\n" approximation
        labels = [-100] * prompt_len + full_ids[prompt_len:]
        labels = labels[:len(full_ids)]
        return torch.tensor(full_ids), torch.tensor(labels)

    def __getitem__(self, i):
        d = self.examples[i]
        c_ids, c_lbl = self._tokenize(d['prompt'], d['chosen'])
        r_ids, r_lbl = self._tokenize(d['prompt'], d['rejected'])
        return {
            'chosen_ids':    c_ids,    'chosen_labels':    c_lbl,
            'rejected_ids':  r_ids,    'rejected_labels':  r_lbl,
        }


def collate(batch):
    """Pad to longest in batch. Returns dict of stacked tensors + masks."""
    out = {}
    for kind in ['chosen', 'rejected']:
        ids = [b[f'{kind}_ids'] for b in batch]
        lbl = [b[f'{kind}_labels'] for b in batch]
        max_len = max(t.size(0) for t in ids)
        padded_ids = torch.zeros(len(batch), max_len, dtype=torch.long)
        padded_lbl = torch.full((len(batch), max_len), -100, dtype=torch.long)
        attn_mask  = torch.zeros(len(batch), max_len, dtype=torch.long)
        for i, (ii, ll) in enumerate(zip(ids, lbl)):
            padded_ids[i, :ii.size(0)] = ii
            padded_lbl[i, :ll.size(0)] = ll
            attn_mask[i, :ii.size(0)]  = 1
        out[f'{kind}_ids']    = padded_ids
        out[f'{kind}_labels'] = padded_lbl
        out[f'{kind}_mask']   = attn_mask
    return out


# ── Sequence log-prob from logits + labels ──────────────────────────────
def seq_logp(logits, labels):
    """Sum log-probs of the labeled tokens (where labels != -100). Shifted CE."""
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:].clone()
    valid = shift_labels.ne(-100)
    safe_labels = shift_labels.masked_fill(~valid, 0)
    logp = F.log_softmax(shift_logits.float(), dim=-1)
    token_logp = logp.gather(2, safe_labels.unsqueeze(-1)).squeeze(-1)
    return (token_logp * valid).sum(dim=-1)  # [B]


# ── DPO loss ────────────────────────────────────────────────────────────
def dpo_loss(pi_chosen_lp, pi_rejected_lp, ref_chosen_lp, ref_rejected_lp, beta=DPO_BETA):
    """Standard DPO loss. Returns (loss, reward_margin, accuracy)."""
    pi_log_ratio  = pi_chosen_lp  - pi_rejected_lp
    ref_log_ratio = ref_chosen_lp - ref_rejected_lp
    margin = beta * (pi_log_ratio - ref_log_ratio)
    loss = -F.logsigmoid(margin).mean()
    accuracy = (margin > 0).float().mean()  # fraction where pi prefers chosen
    return loss, margin.mean().item(), accuracy.item()


# ── Main ────────────────────────────────────────────────────────────────
def main():
    print("=" * 70)
    print("M3I DPO Custom Trainer")
    print(f"  Target layers: {TARGET_LAYERS}")
    print(f"  Beta: {DPO_BETA}  LR: {LR}  Epochs: {EPOCHS}")
    print("=" * 70)

    # Tokenizer
    print("\n[1/4] Loading tokenizer...")
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # Model + LoRA
    print("[2/4] Loading model bf16 + attaching LoRA...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True,
    )
    model.config.use_cache = False
    model.enable_input_require_grads()
    
    target_modules = []
    for L in TARGET_LAYERS:
        target_modules += [
            f"model.layers.{L}.self_attn.q_proj",
            f"model.layers.{L}.self_attn.kv_a_proj_with_mqa",
            f"model.layers.{L}.self_attn.kv_b_proj",
            f"model.layers.{L}.self_attn.o_proj",
        ]
        if L >= 1:
            target_modules.append(f"model.layers.{L}.mlp.gate")

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16, lora_alpha=32, lora_dropout=0.0,
        bias="none", target_modules=target_modules,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    device = next(model.parameters()).device

    # Data
    print("\n[3/4] Loading dataset...")
    full = DPODataset(DATASET_FILE, tok)
    n_eval = max(1, int(len(full) * EVAL_FRAC))
    n_train = len(full) - n_eval
    train_set, eval_set = torch.utils.data.random_split(
        full, [n_train, n_eval], generator=torch.Generator().manual_seed(SEED)
    )
    print(f"  train: {len(train_set)}  eval: {len(eval_set)}")
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate)
    eval_loader  = DataLoader(eval_set,  batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate)

    # Optimizer
    trainable = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(trainable, lr=LR, weight_decay=0.01)
    total_steps = (len(train_loader) // GRAD_ACCUM) * EPOCHS
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=total_steps)

    # Train
    print(f"\n[4/4] Training {total_steps} optimization steps over {EPOCHS} epochs...\n")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    step = 0
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0; total_margin = 0; total_acc = 0; n = 0
        optim.zero_grad()

        for it, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}

            # Policy forward
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                pi_chosen_logits = model(input_ids=batch['chosen_ids'],
                                         attention_mask=batch['chosen_mask']).logits
                pi_rejected_logits = model(input_ids=batch['rejected_ids'],
                                           attention_mask=batch['rejected_mask']).logits
            pi_chosen_lp   = seq_logp(pi_chosen_logits,   batch['chosen_labels'])
            pi_rejected_lp = seq_logp(pi_rejected_logits, batch['rejected_labels'])

            # Reference forward (LoRA disabled = base model)
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
                with model.disable_adapter():
                    ref_chosen_logits = model(input_ids=batch['chosen_ids'],
                                              attention_mask=batch['chosen_mask']).logits
                    ref_rejected_logits = model(input_ids=batch['rejected_ids'],
                                                attention_mask=batch['rejected_mask']).logits
                ref_chosen_lp   = seq_logp(ref_chosen_logits,   batch['chosen_labels'])
                ref_rejected_lp = seq_logp(ref_rejected_logits, batch['rejected_labels'])

            loss, margin, acc = dpo_loss(pi_chosen_lp, pi_rejected_lp, ref_chosen_lp, ref_rejected_lp)
            (loss / GRAD_ACCUM).backward()

            total_loss += loss.item(); total_margin += margin; total_acc += acc; n += 1

            if (it + 1) % GRAD_ACCUM == 0:
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
                optim.step(); sched.step(); optim.zero_grad()
                step += 1
                if step % LOG_EVERY == 0:
                    print(f"  ep{epoch+1} step {step:>4}: "
                          f"loss={total_loss/n:.4f}  "
                          f"margin={total_margin/n:+.3f}  "
                          f"acc={total_acc/n:.2%}  "
                          f"lr={sched.get_last_lr()[0]:.2e}")

        # Eval at end of epoch
        model.eval()
        ev_loss = 0; ev_margin = 0; ev_acc = 0; ev_n = 0
        with torch.no_grad():
            for batch in eval_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    pi_c = model(input_ids=batch['chosen_ids'], attention_mask=batch['chosen_mask']).logits
                    pi_r = model(input_ids=batch['rejected_ids'], attention_mask=batch['rejected_mask']).logits
                    with model.disable_adapter():
                        rf_c = model(input_ids=batch['chosen_ids'], attention_mask=batch['chosen_mask']).logits
                        rf_r = model(input_ids=batch['rejected_ids'], attention_mask=batch['rejected_mask']).logits
                pi_c_lp = seq_logp(pi_c, batch['chosen_labels'])
                pi_r_lp = seq_logp(pi_r, batch['rejected_labels'])
                rf_c_lp = seq_logp(rf_c, batch['chosen_labels'])
                rf_r_lp = seq_logp(rf_r, batch['rejected_labels'])
                l, m, a = dpo_loss(pi_c_lp, pi_r_lp, rf_c_lp, rf_r_lp)
                ev_loss += l.item(); ev_margin += m; ev_acc += a; ev_n += 1
        print(f"\n  EPOCH {epoch+1} EVAL: loss={ev_loss/ev_n:.4f}  "
              f"margin={ev_margin/ev_n:+.3f}  acc={ev_acc/ev_n:.2%}\n")

    # Save adapter
    final_dir = os.path.join(OUTPUT_DIR, "final")
    model.save_pretrained(final_dir)
    tok.save_pretrained(final_dir)
    print(f"\nSaved adapter to: {final_dir}")
    print("Done.")


if __name__ == "__main__":
    main()
