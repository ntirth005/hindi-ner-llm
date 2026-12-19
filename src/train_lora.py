"""train_lora.py - one LoRA fine-tuning run, driven by a config dict.

Every training notebook (pilot, main seeds, ablation arms) calls `train_run(cfg)` with a different cfg,
so all runs share exactly this code. Settings and their sources: docs/RESEARCH_BRIEF.md (Q4).

  * prompt = the same zero-shot chat prompt used for the baseline (hindi_ner.build_messages)
  * loss only on the answer tokens (prompt tokens are masked with -100)
  * LoRA on all linear layers, r=16, alpha=32 (scale 2), dropout 0.05
  * precision: bf16 on GPUs with compute capability >= 8; on T4/P100 fp16 mixed precision,
    except Gemma 3, which overflows in fp16 and is trained in fp32
  * checkpoint chosen on validation_clean loss (never test); adapter + metrics pushed to the Hub
"""
import json
import math
import os
import random
import time

import numpy as np
import torch

import hindi_ner as H

DEFAULTS = dict(
    model_id="Qwen/Qwen2.5-1.5B-Instruct",
    train_file="train_rules_30k.jsonl",
    val_file="validation_clean.jsonl",
    data_repo=None,          # HF dataset repo holding the files; None = local paths
    run_name="run",
    seed=0,
    lr=2e-4,
    epochs=1,
    max_steps=-1,            # >0 overrides epochs (smoke tests)
    r=16, alpha=32, dropout=0.05,
    batch=4, grad_accum=4,   # effective batch 16; 4 x 1024 tokens peaks like 8 x 512 on a 16 GB T4
    max_len=1024,            # 512 dropped ~2% of rows but ~8-9% of entities with the Qwen tokenizer (the entity-dense rows)
    warmup_frac=0.03,
    eval_steps=200,
    n_val_loss=500,          # validation rows for the loss used to pick the checkpoint
    n_val_gen=300,           # validation rows scored by generation (F1) at the end
    score_base=False,        # also score the untrained model on the same n_val_gen rows and prompt (to measure the gain)
    grad_ckpt=True,
    push=True, hub_user=None, private=True,
    out_root="runs",
)


# ----------------------------------------------------------------------------------------- data
def read_jsonl(name, data_repo=None):
    path = name
    if data_repo and not os.path.exists(name):   # a local file wins (e.g. the loss-filtered set built in-session)
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(data_repo, name, repo_type="dataset")
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh]


def chat_eot(tok):
    """The text a chat template puts right after an assistant answer (e.g. '<|im_end|>', '<|eot_id|>')."""
    msgs = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "XQZJ"}]
    full = tok.apply_chat_template(msgs, tokenize=False, **H.CHAT_KW)
    return full.split("XQZJ", 1)[1].strip()


def encode(tok, sentence, target, eot, max_len):
    """input_ids = prompt + answer + end-of-turn; labels mask the prompt. None if too long."""
    prompt = tok.apply_chat_template(H.build_messages(sentence), tokenize=False, add_generation_prompt=True, **H.CHAT_KW)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    t_ids = tok(target + eot, add_special_tokens=False)["input_ids"]
    ids = p_ids + t_ids
    if len(ids) > max_len:
        return None
    return {"input_ids": ids, "labels": [-100] * len(p_ids) + t_ids}


class ListDataset(torch.utils.data.Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


class Collator:
    """Right-pads a batch. A top-level class (not a closure) so DataLoader workers can pickle it."""

    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), self.pad_id, dtype=torch.long)
        lab = torch.full((len(batch), n), -100, dtype=torch.long)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            L = len(b["input_ids"])
            ids[i, :L] = torch.tensor(b["input_ids"])
            lab[i, :L] = torch.tensor(b["labels"])
            att[i, :L] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}


make_collator = Collator


# ------------------------------------------------------------------------------------ precision
def precision_policy(model_id):
    """-> (weight dtype, TrainingArguments precision kwargs, human-readable label)."""
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16, {"bf16": True}, "bf16"
    if torch.cuda.is_available() and "gemma" not in model_id.lower():
        return torch.float16, {"fp16": True}, "fp16 mixed (LoRA weights fp32)"
    return torch.float32, {}, "fp32"


# --------------------------------------------------------------------------------- loss scoring
@torch.no_grad()
def answer_losses(model, tok, rows, eot, max_len=DEFAULTS["max_len"], batch=4):
    """Mean per-token loss on the answer for each row (for the loss-filter arm). None if too long."""
    model.eval()
    enc = [encode(tok, r["sentence"], r["target"], eot, max_len) for r in rows]
    out = [None] * len(rows)
    idx = [i for i, e in enumerate(enc) if e is not None]
    coll = make_collator(tok.pad_token_id)
    for s in range(0, len(idx), batch):
        part = idx[s : s + batch]
        b = coll([enc[i] for i in part])
        b = {k: v.to(model.device) for k, v in b.items()}
        logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits[:, :-1].float()
        lab = b["labels"][:, 1:]
        tok_loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), lab.clamp(min=0), reduction="none")
        mask = (lab != -100).float()
        per_row = (tok_loss * mask).sum(1) / mask.sum(1).clamp(min=1)
        for i, v in zip(part, per_row.tolist()):
            out[i] = v
    return out


# ------------------------------------------------------------------------------------- the run
def train_run(user_cfg):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, Trainer, TrainingArguments, set_seed

    cfg = {**DEFAULTS, **user_cfg}
    if torch.cuda.device_count() > 1:
        raise RuntimeError("train_run sees more than one GPU: the HF Trainer would silently wrap the model in DataParallel "
                           "and double the effective batch. Launch it through gpu_pool.run_jobs (one GPU per job) or set "
                           "CUDA_VISIBLE_DEVICES to a single GPU.")
    set_seed(cfg["seed"])
    random.seed(cfg["seed"])
    out_dir = os.path.join(cfg["out_root"], cfg["run_name"])
    os.makedirs(out_dir, exist_ok=True)
    hub_id = f"{cfg['hub_user']}/{cfg['run_name']}" if cfg["push"] and cfg["hub_user"] else None
    t_start = time.time()
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    tok = AutoTokenizer.from_pretrained(cfg["model_id"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    eot = chat_eot(tok)

    # data
    train_rows = read_jsonl(cfg["train_file"], cfg["data_repo"])
    val_rows = read_jsonl(cfg["val_file"], cfg["data_repo"])
    rng = random.Random(1234)                              # fixed: same validation subsets for every run
    n_loss = min(cfg["n_val_loss"], len(val_rows) // 2)                # capped for small validation files
    n_gen = min(cfg["n_val_gen"], len(val_rows) - n_loss)
    val_pick = rng.sample(range(len(val_rows)), n_loss + n_gen)
    val_loss_rows = [val_rows[i] for i in val_pick[:n_loss]]
    val_gen_rows = [val_rows[i] for i in val_pick[n_loss:]]
    tr = [encode(tok, r["sentence"], r["target"], eot, cfg["max_len"]) for r in train_rows]
    va = [encode(tok, r["sentence"], r["target"], eot, cfg["max_len"]) for r in val_loss_rows]
    n_too_long = sum(e is None for e in tr)
    tr, va = [e for e in tr if e is not None], [e for e in va if e is not None]
    print(f"[{cfg['run_name']}] train {len(tr)} (dropped {n_too_long} > {cfg['max_len']} tokens) | val-loss {len(va)} | eot {eot!r} | gpu {gpu}")

    # model
    w_dtype, prec_kwargs, prec_label = precision_policy(cfg["model_id"])
    model = H.load_causal_lm(cfg["model_id"], w_dtype)
    base = None
    if cfg["score_base"]:   # before LoRA is attached: same sentences, same prompt, same scorer as the final score below
        b_outs, _, _ = H.generate_batch(model, tok, [H.build_messages(r["sentence"]) for r in val_gen_rows], batch_size=16)
        b_parsed = [H.parse_output(o) for o in b_outs]
        base = {"f1_strict": H.score([json.loads(r["target"])["entities"] for r in val_gen_rows], [p[0] for p in b_parsed]),
                "invalid_rate": float(np.mean([p[1] != "ok" for p in b_parsed])), "outputs": b_outs}
        print(f"  untrained model: val F1 {base['f1_strict']['overall']['f1']:.3f}, invalid {base['invalid_rate']:.1%}", flush=True)
    lcfg = LoraConfig(r=cfg["r"], lora_alpha=cfg["alpha"], lora_dropout=cfg["dropout"], target_modules="all-linear", task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"  precision {prec_label} | trainable {n_train/1e6:.1f}M of {n_all/1e9:.3f}B params")

    steps_per_epoch = math.ceil(len(tr) / (cfg["batch"] * cfg["grad_accum"]))
    total_steps = cfg["max_steps"] if cfg["max_steps"] > 0 else steps_per_epoch * cfg["epochs"]
    cfg["eval_steps"] = max(1, min(cfg["eval_steps"], total_steps))   # always evaluate at least once (else no best checkpoint)
    args = TrainingArguments(
        output_dir=out_dir, seed=cfg["seed"], data_seed=cfg["seed"],
        per_device_train_batch_size=cfg["batch"], per_device_eval_batch_size=cfg["batch"],
        gradient_accumulation_steps=cfg["grad_accum"], learning_rate=cfg["lr"],
        lr_scheduler_type="cosine", warmup_steps=max(1, int(cfg["warmup_frac"] * total_steps)),
        num_train_epochs=cfg["epochs"], max_steps=cfg["max_steps"],
        logging_steps=10, eval_strategy="steps", eval_steps=cfg["eval_steps"],
        save_strategy="steps", save_steps=cfg["eval_steps"], save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        gradient_checkpointing=cfg["grad_ckpt"] and torch.cuda.is_available(),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none", remove_unused_columns=False, dataloader_num_workers=0,  # data is pre-tokenised; workers add nothing but fragility
        push_to_hub=bool(hub_id), hub_model_id=hub_id, hub_strategy="checkpoint", hub_private_repo=cfg["private"],
        **prec_kwargs,
    )
    trainer = Trainer(model=model, args=args, train_dataset=ListDataset(tr), eval_dataset=ListDataset(va),
                      data_collator=make_collator(tok.pad_token_id))

    # resume from the Hub after a Kaggle/Colab disconnect
    resume = None
    if hub_id:
        try:
            from huggingface_hub import snapshot_download

            p = snapshot_download(hub_id, allow_patterns=["last-checkpoint/*"])
            if os.path.isdir(os.path.join(p, "last-checkpoint")):
                resume = os.path.join(p, "last-checkpoint")
                print("  resuming from", resume)
        except Exception:
            pass
    t_train = time.time()
    trainer.train(resume_from_checkpoint=resume)
    train_secs = time.time() - t_train

    # generation-based validation F1 with the best checkpoint
    model = trainer.model
    model.config.use_cache = True
    msgs = [H.build_messages(r["sentence"]) for r in val_gen_rows]
    outs, gen_secs, peak = H.generate_batch(model, tok, msgs, batch_size=16)
    golds = [json.loads(r["target"])["entities"] for r in val_gen_rows]
    parsed = [H.parse_output(o) for o in outs]
    val_strict = H.score(golds, [p[0] for p in parsed])
    val_lenient = H.score(golds, [H.parse_output(o, lenient=True)[0] for o in outs])

    hist = trainer.state.log_history
    metrics = {
        "config": cfg, "gpu": gpu, "precision": prec_label, "eot": eot,
        "train_rows_used": len(tr), "train_rows_dropped_too_long": n_too_long,
        "trainable_params": n_train, "total_params": n_all, "steps": trainer.state.global_step,
        "best_checkpoint": trainer.state.best_model_checkpoint, "best_eval_loss": trainer.state.best_metric,
        "train_seconds": round(train_secs, 1), "val_gen_seconds": round(gen_secs, 1), "peak_gpu_gb_gen": round(peak, 2),
        "total_gpu_seconds": round(time.time() - t_start, 1),
        "val_invalid_rate": float(np.mean([p[1] != "ok" for p in parsed])),
        "val_f1_strict": val_strict, "val_f1_lenient": val_lenient, "base": base,
        "train_loss": [{"step": h["step"], "loss": h["loss"]} for h in hist if "loss" in h],
        "eval_loss": [{"step": h["step"], "eval_loss": h["eval_loss"]} for h in hist if "eval_loss" in h],
        "val_gen_outputs": outs,
    }
    adapter_dir = os.path.join(out_dir, "final_adapter")
    model.save_pretrained(adapter_dir)
    tok.save_pretrained(adapter_dir)
    json.dump(metrics, open(os.path.join(adapter_dir, "metrics.json"), "w"), ensure_ascii=False, indent=1)
    with open(os.path.join(adapter_dir, "README.md"), "w", encoding="utf-8") as fh:
        fh.write(model_card(cfg, metrics))
    if hub_id:
        from huggingface_hub import HfApi

        HfApi().upload_folder(folder_path=adapter_dir, repo_id=hub_id, repo_type="model",
                              commit_message=f"final adapter (best val loss) for {cfg['run_name']}")
    o = val_strict["overall"]
    print(f"  done: {trainer.state.global_step} steps, best val loss {trainer.state.best_metric:.4f}, "
          f"val F1 {o['f1']:.3f} (P {o['precision']:.3f} R {o['recall']:.3f}), invalid {metrics['val_invalid_rate']:.1%}, "
          f"train {train_secs/60:.1f} min" + (f" | pushed to {hub_id}" if hub_id else ""))
    return metrics


def build_loss_filtered(a):
    """Loss-filter arm (RESEARCH_BRIEF Q2, small-loss selection): score candidate rows with the pilot adapter,
    keep the n_keep lowest answer-loss rows, write them as JSONL (and upload to the dataset repo).
    a: model_id, adapter (Hub id or path), candidates, data_repo, n_keep, out_file, upload (bool)."""
    import data_rules as R
    from peft import PeftModel
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a["model_id"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype, _, label = precision_policy(a["model_id"])
    model = PeftModel.from_pretrained(H.load_causal_lm(a["model_id"], dtype), a["adapter"]).eval()
    rows = read_jsonl(a["candidates"], a.get("data_repo"))
    t0 = time.time()
    losses = answer_losses(model, tok, rows, chat_eot(tok))
    ok = [i for i, l in enumerate(losses) if l is not None]
    keep = sorted(ok, key=lambda i: losses[i])[: a["n_keep"]]
    keep_set = set(keep)
    # diagnostic: do the high-loss (dropped) rows coincide with the rows our hand rules flag?
    flagged = [bool(R.flags(r["tokens"], r["tags"]) & set(R.DROP_RULES + R.FIX_RULES)) for r in rows]
    dropped = [i for i in ok if i not in keep_set]
    stats = {"candidates": len(rows), "scored": len(ok), "kept": len(keep), "dropped": len(dropped),
             "loss_quantiles_10_50_90_99": [float(x) for x in np.percentile([losses[i] for i in ok], [10, 50, 90, 99])],
             "loss_threshold": float(losses[keep[-1]]) if keep else None,
             "rule_flagged_share_kept": float(np.mean([flagged[i] for i in keep])) if keep else None,
             "rule_flagged_share_dropped": float(np.mean([flagged[i] for i in dropped])) if dropped else None,
             "highest_loss_examples": [{"loss": losses[i], "sentence": rows[i]["sentence"], "target": rows[i]["target"]}
                                       for i in sorted(ok, key=lambda i: -losses[i])[:15]],
             "score_seconds": round(time.time() - t0, 1), "adapter": a["adapter"], "precision": label}
    os.makedirs(os.path.dirname(a["out_file"]) or ".", exist_ok=True)
    with open(a["out_file"], "w", encoding="utf-8") as fh:
        for i in sorted(keep):
            fh.write(json.dumps({**rows[i], "answer_loss": losses[i]}, ensure_ascii=False) + "\n")
    json.dump(stats, open(a["out_file"] + ".stats.json", "w"), ensure_ascii=False, indent=1)
    if a.get("upload") and a.get("data_repo"):
        from huggingface_hub import HfApi

        api = HfApi()
        name = os.path.basename(a["out_file"])
        api.upload_file(path_or_fileobj=a["out_file"], path_in_repo=name, repo_id=a["data_repo"], repo_type="dataset",
                        commit_message=f"loss-filtered arm: lowest-loss {len(keep)} of {len(ok)}, scored by {a['adapter']}")
        api.upload_file(path_or_fileobj=a["out_file"] + ".stats.json", path_in_repo=name + ".stats.json",
                        repo_id=a["data_repo"], repo_type="dataset")
    print(f"scored {len(ok)} rows in {stats['score_seconds']/60:.1f} min | kept {len(keep)} | rule-flagged share: "
          f"kept {stats['rule_flagged_share_kept']:.1%} vs dropped {stats['rule_flagged_share_dropped']:.1%}", flush=True)
    return stats


def model_card(cfg, m):
    o = m["val_f1_strict"]
    rows = "\n".join(f"| {t} | {o[t]['precision']:.3f} | {o[t]['recall']:.3f} | {o[t]['f1']:.3f} |" for t in ["PER", "ORG", "LOC", "overall"])
    return f"""---
base_model: {cfg['model_id']}
library_name: peft
license: apache-2.0
language: [hi]
tags: [ner, hindi, lora, naamapadam]
---
# {cfg['run_name']}: LoRA adapter for Hindi NER as JSON

Base model `{cfg['model_id']}`, LoRA r={cfg['r']}, alpha={cfg['alpha']}, dropout={cfg['dropout']}, all linear layers.
Trained on `{cfg['train_file']}` ({m['train_rows_used']} rows) from the processed naamapadam-hi dataset{f" `{cfg['data_repo']}`" if cfg['data_repo'] else ''}.
lr {cfg['lr']}, cosine, effective batch {cfg['batch'] * cfg['grad_accum']}, {m['steps']} steps, seed {cfg['seed']}, precision {m['precision']}, GPU {m['gpu']},
train time {m['train_seconds'] / 60:.1f} min, total GPU time {m['total_gpu_seconds'] / 60:.1f} min.

Checkpoint chosen by validation loss (best {m['best_eval_loss']:.4f}); test data never used.
Validation (machine-labelled, {len(m['val_gen_outputs'])} sentences, strict exact match) - invalid JSON {m['val_invalid_rate']:.1%}:

| type | P | R | F1 |
|---|---|---|---|
{rows}

Output: `{{"entities": [{{"text": ..., "type": "PER|ORG|LOC"}}]}}`. Prompt: see `hindi_ner.build_messages` in the project repo.
"""
