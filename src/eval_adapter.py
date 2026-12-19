"""eval_adapter.py - score one trained LoRA adapter (or the untrained base model) on a validation sample or on the test split.

Validation: N rows of validation_clean that were NOT used while training (the 500 rows behind the checkpoint
choice and the 300 rows behind the model comparison are excluded, so this is a fresh sample).
Test: all 867 rows of the hand-corrected test split, in the original order. A row with no words is not sent to the
model; its answer is {"entities": []}. The test split is for REPORTING a model that was chosen on validation. It is
never used to choose a model, a setting or a checkpoint.
"""
import json
import os
import random
import time

import numpy as np

import hindi_ner as H

EVAL_SEED = 4321


def used_rows(n_rows):
    """Indices of validation_clean rows that train_lora.train_run used for checkpoint choice (loss) and for the
    generation score. Same seed and same sizes as train_run, so the same rows."""
    import train_lora as T

    n_loss = min(T.DEFAULTS["n_val_loss"], n_rows // 2)
    n_gen = min(T.DEFAULTS["n_val_gen"], n_rows - n_loss)
    return set(random.Random(1234).sample(range(n_rows), n_loss + n_gen))


def build_validation(val_file, n):
    rows = [json.loads(l) for l in open(val_file, encoding="utf-8")]
    used = used_rows(len(rows))
    rest = [i for i in range(len(rows)) if i not in used]
    pick = sorted(random.Random(EVAL_SEED).sample(rest, min(n, len(rest))))
    return ([rows[i]["id"] for i in pick], [rows[i]["sentence"] for i in pick],
            [json.loads(rows[i]["target"])["entities"] for i in pick])


def read_test_split():
    """The test split as (sentences, tag strings), read straight from the dataset zip. Nothing is unpacked to disk,
    so jobs running at the same time cannot overwrite each other's files (unpacking into one shared folder made a
    reader see a half-written file)."""
    import zipfile

    from data_analysis import SOURCE_REVISION
    from huggingface_hub import hf_hub_download

    zp = hf_hub_download("ai4bharat/naamapadam", "data/hi_IndicNER_v1.0.zip", repo_type="dataset", revision=SOURCE_REVISION)
    with zipfile.ZipFile(zp) as zf:
        name = next(n for n in zf.namelist() if os.path.basename(n) == "hi_test.json")
        S, T = [], []
        for line in zf.read(name).decode("utf-8").splitlines():
            r = json.loads(line)
            assert len(r["words"]) == len(r["ner"])
            S.append(" ".join(r["words"]))
            T.append(" ".join(r["ner"]))
    return S, T


def build_test(raw_dir=None):   # raw_dir is kept only so old calls still work; it is not used
    S, T = read_test_split()
    golds = [[{"text": e["text"], "type": e["type"]} for e in H.bio_to_entities(s.split(" "), t.split(" "))] if s else [] for s, t in zip(S, T)]
    return [f"test-{i}" for i in range(len(S))], list(S), golds


def eval_run(a):
    """a: model_id, adapter (Hub id or folder; None = the untrained base model), shots ('none' or 'hand' = the 6 hand-written
    few-shot examples in the prompt), split ('validation'|'test'), tag, out_dir, n, val_file, raw_dir,
    optional batch, limit (smoke tests only: first `limit` rows plus every empty row)."""
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer

    import train_lora as T

    split = a["split"]
    if split == "validation":
        ids, sentences, golds = build_validation(a["val_file"], a["n"])
    elif split == "test":
        ids, sentences, golds = build_test(a["raw_dir"])
    else:
        raise ValueError(f"unknown split {split!r}")
    if a.get("limit"):
        keep = sorted(set(range(a["limit"])) | {i for i, s in enumerate(sentences) if not s.strip()})
        ids, sentences, golds = [ids[i] for i in keep], [sentences[i] for i in keep], [golds[i] for i in keep]
    empty = [not s.strip() for s in sentences]
    os.makedirs(a["out_dir"], exist_ok=True)

    tok = AutoTokenizer.from_pretrained(a["model_id"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype, _, label = T.precision_policy(a["model_id"])
    base = H.load_causal_lm(a["model_id"], dtype)
    model = (PeftModel.from_pretrained(base, a["adapter"]) if a.get("adapter") else base).eval()
    shots = tuple(H.hand_shots()) if a.get("shots", "none") == "hand" else ()
    todo = [i for i, e in enumerate(empty) if not e]
    outs = ['{"entities": []}'] * len(sentences)       # empty sentences are answered without the model
    gen, secs, peak = H.generate_batch(model, tok, [H.build_messages(sentences[i], shots) for i in todo], batch_size=a.get("batch", 16))
    for i, o in zip(todo, gen):
        outs[i] = o
    parsed = [H.parse_output(o) for o in outs]
    preds = [p[0] for p in parsed]
    m = H.count_matrix(golds, preds)
    res = {"model_id": a["model_id"], "adapter": a.get("adapter"), "shots": a.get("shots", "none"), "split": split, "tag": a["tag"], "precision": label,
           "n_sentences": len(todo), "n_empty": int(sum(empty)), "smoke": bool(a.get("limit")),
           "invalid_rate": float(np.mean([parsed[i][1] != "ok" for i in todo])) if todo else 0.0,
           "strict": H.prf_from_matrix(m), "lenient": H.score(golds, [H.parse_output(o, lenient=True)[0] for o in outs]),
           "seconds": round(secs, 1), "sec_per_sentence": secs / max(1, len(todo)), "peak_gpu_gb": round(peak, 2),
           "counts": m.tolist(), "ids": ids, "sentences": sentences, "golds": golds, "outputs": outs}
    stem = os.path.join(a["out_dir"], f"{a['tag']}.{split}" + (".smoke" if a.get("limit") else ""))
    if split == "test":   # the file format the task asks for: one line per test sentence, in order
        with open(stem + ".predictions.jsonl", "w", encoding="utf-8") as fh:
            for p in preds:
                fh.write(json.dumps({"entities": p or []}, ensure_ascii=False) + "\n")
    json.dump(res, open(stem + ".json.tmp", "w", encoding="utf-8"), ensure_ascii=False)
    os.replace(stem + ".json.tmp", stem + ".json")   # atomic: a crash never leaves a half-written result
    o = res["strict"]["overall"]
    print(f"[{a['tag']}] {split}: F1 {o['f1']:.3f} (P {o['precision']:.3f} R {o['recall']:.3f}) on {len(todo)} sentences | "
          f"invalid {res['invalid_rate']:.1%} | {secs/60:.1f} min", flush=True)
    return {"tag": a["tag"], "split": split, "f1": o["f1"], "n": len(todo), "file": stem + ".json"}


def bootstrap_f1(m, n_boot=2000, seed=0):
    """95% percentile interval of overall F1, resampling sentences. m: count matrix [n, 3, 3]."""
    rng = np.random.default_rng(seed)
    f = [H.prf_from_matrix(m[rng.integers(0, len(m), len(m))])["overall"]["f1"] for _ in range(n_boot)]
    return float(np.quantile(f, 0.025)), float(np.quantile(f, 0.975))


def paired_bootstrap(m_a, m_b, n_boot=2000, seed=0):
    """F1(a) - F1(b) on the SAME resampled sentences. m_a, m_b: count matrices over the same sentences."""
    assert len(m_a) == len(m_b), "both systems must be scored on the same sentences"
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(m_a), len(m_a))
        d.append(H.prf_from_matrix(m_a[idx])["overall"]["f1"] - H.prf_from_matrix(m_b[idx])["overall"]["f1"])
    diff = H.prf_from_matrix(m_a)["overall"]["f1"] - H.prf_from_matrix(m_b)["overall"]["f1"]
    return {"diff": float(diff), "lo": float(np.quantile(d, 0.025)), "hi": float(np.quantile(d, 0.975))}
