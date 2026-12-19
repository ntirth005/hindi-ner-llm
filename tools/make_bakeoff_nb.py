"""Builds notebooks/01_model_bakeoff.ipynb from src/hindi_ner.py (so the notebook and the
tested module can never drift apart).   Usage: python3 tools/make_bakeoff_nb.py"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODULE = (ROOT / "src" / "hindi_ner.py").read_text()
EXTRA = {n: (ROOT / "src" / f"{n}.py").read_text() for n in ["bakeoff", "gpu_pool", "run_job"]}

MD_TITLE = """# 01 - Model bake-off (few-shot, no training)

Compares candidate <2B models on **Hindi NER -> JSON** using one prompt and one scorer.
**Everything here is scored on a sample of the VALIDATION split, never on test.**
(Validation labels are machine-generated, so absolute F1 is pessimistic/noisy - use this only to *rank* models.)

**Kaggle setup (once):** Accelerator = GPU T4 x2 (or P100) - Internet = On - Add-ons > Secrets: `HF_TOKEN` (tick *Attached*).
Gemma and Llama need your access request approved on their Hugging Face pages.

**Gate (pass/fail) before ranking:** total params < 2B on the model card / Hub - licence allows research - weights downloadable - tokenizer loads.
**Ranking columns:** few-shot strict F1 (primary) - zero-shot F1 - invalid-JSON rate - per-type F1 - Hindi tokens/word and tokens/sentence - seconds/sentence - peak GPU GB.
The final pick is confirmed with a short LoRA pilot on the top 2-3 (next notebook).

Results are saved per model, so if the session dies just re-run: finished models are skipped."""

CELL_ENV = """import sys, subprocess, torch, transformers
print("python", sys.version.split()[0], "| torch", torch.__version__, "| transformers", transformers.__version__)
print(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True, capture_output=True, text=True).stdout or "NO GPU - enable an accelerator!")
if torch.cuda.is_available():
    cc = torch.cuda.get_device_capability()
    print("compute capability", cc, "-> real bf16:", cc[0] >= 8, "(T4/P100 = False, so fp16/fp32 is used)")"""

CELL_LOGIN = """import os
def hf_login():
    from huggingface_hub import login, whoami
    tok = None
    try:
        from kaggle_secrets import UserSecretsClient
        tok = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        try:
            from google.colab import userdata
            tok = userdata.get("HF_TOKEN")
        except Exception:
            tok = os.environ.get("HF_TOKEN")
    if not tok:
        raise RuntimeError("HF_TOKEN not found: add it as a Kaggle/Colab secret (never paste it into the notebook).")
    login(tok, add_to_git_credential=False)
    print("HF login OK as:", whoami()["name"])
hf_login()"""

CELL_CONFIG = """import hindi_ner as H, json, os
MODELS = [
    "meta-llama/Llama-3.2-1B-Instruct",     # 1.24B, Hindi officially listed on card (gated)
    "google/gemma-3-1b-it",                 # 1.00B, no language list on card (gated)
    "Qwen/Qwen3-0.6B",                      # 0.75B on Hub
    "Qwen/Qwen2.5-1.5B-Instruct",           # 1.54B
    "Qwen/Qwen3-1.7B",                      # card says 1.7B but Hub total is 2.03B -> REFERENCE ONLY, borderline on the <2B rule
    "HuggingFaceTB/SmolLM2-1.7B-Instruct",  # 1.71B, English-centric
    "LiquidAI/LFM2-1.2B",                   # 1.17B, licence 'other' (LFM Open License) - check terms before choosing
]
N_EVAL = 300          # validation sentences scored per model
SEED = 0
SHOT_MODE = "hand"   # "hand" = 6 hand-written clean examples (default) | "train" = auto-picked noisy train rows
MODES = ("zero", "few")
OUT = "/kaggle/working/bakeoff" if os.path.isdir("/kaggle/working") else "bakeoff"
os.makedirs(OUT, exist_ok=True)"""

CELL_DATA = """import pandas as pd, numpy as np
from huggingface_hub import hf_hub_download

def pq(name):  # the Hub's auto-converted parquet branch (the original repo uses a loading script that datasets>=4 refuses)
    return pd.read_parquet(hf_hub_download("ai4bharat/naamapadam", name, repo_type="dataset", revision="refs/convert/parquet"))

val, test, pool = pq("hi/validation/0000.parquet"), pq("hi/test/0000.parquet"), pq("hi/train/0001.parquet")
rows = lambda df: [(list(t), [int(x) for x in g]) for t, g in zip(df["tokens"], df["ner_tags"])]
val_rows, test_rows, pool_rows = rows(val), rows(test), rows(pool)
print(f"validation {len(val_rows)} | test {len(test_rows)} (expected 13460 / 867) | few-shot pool (train shard 1) {len(pool_rows)}")

test_sents = {H.sentence_of(t) for t, _ in test_rows}                    # test TEXT only, used only to EXCLUDE rows
print("validation rows whose sentence also appears in test:", sum(H.sentence_of(t) in test_sents for t, _ in val_rows))
print("pool rows whose sentence also appears in test      :", sum(H.sentence_of(t) in test_sents for t, _ in pool_rows))

# validation sample: not in test, unique sentences, seeded
seen, cand = set(), []
for i, (t, g) in enumerate(val_rows):
    s = H.sentence_of(t)
    if s in test_sents or s in seen: continue
    seen.add(s); cand.append(i)
rng = np.random.default_rng(SEED)
eval_idx = sorted(rng.choice(cand, size=N_EVAL, replace=False).tolist())
eval_rows = [val_rows[i] for i in eval_idx]
sentences = [H.sentence_of(t) for t, _ in eval_rows]
golds = [H.bio_to_entities(t, g) for t, g in eval_rows]
json.dump(eval_idx, open(f"{OUT}/eval_val_indices.json", "w"))
from collections import Counter
c = Counter(e["type"] for g in golds for e in g)
print(f"eval sample: {len(eval_rows)} rows | entities {dict(c)} | rows with no entities: {sum(not g for g in golds)}")

SHOTS = H.hand_shots() if SHOT_MODE == "hand" else H.pick_shots(pool_rows, exclude_sentences=test_sents | set(sentences), seed=SEED)
print(f"\\n=== few-shot examples (SHOT_MODE={SHOT_MODE}) - please eyeball these ===")
for s, j in SHOTS: print(s, "\\n  ->", j)"""

CELL_RUN = """import gpu_pool
# each model runs in its own process on ONE GPU; with 2 GPUs (Kaggle T4 x2) two models run at once
json.dump({"sentences": sentences, "golds": golds, "shots": [list(x) for x in SHOTS], "modes": list(MODES)},
          open(f"{OUT}/eval_set.json", "w"), ensure_ascii=False)
jobs = [{"name": "bakeoff-" + mid.split("/")[-1], "kind": "bakeoff",
         "args": {"model_id": mid, "eval_file": f"{OUT}/eval_set.json", "out_dir": OUT}}
        for mid in MODELS if not os.path.exists(f"{OUT}/{mid.replace('/', '__')}.json")]
print("already done:", [m for m in MODELS if os.path.exists(f"{OUT}/{m.replace('/', '__')}.json")])
results = gpu_pool.run_jobs(jobs, work_dir=f"{OUT}/jobs")
print("failed models:", [n for n, r in results.items() if r is None] or "none")"""

CELL_SUMMARY = """import glob, shutil
recs = [json.load(open(f)) for f in sorted(glob.glob(f"{OUT}/*__*.json"))]
tbl = pd.DataFrame([{
    "model": r["model"].split("/")[-1], "params_B": round(r["params_b"], 2), "dtype": r["dtype"].replace("torch.", ""),
    "tok/word": round(r["tok_per_word"], 2), "tok/sent": round(r["tok_per_sent"], 1),
    "zero F1": round(r["zero"]["strict"]["overall"]["f1"], 3), "few F1": round(r["few"]["strict"]["overall"]["f1"], 3),
    "few PER": round(r["few"]["strict"]["PER"]["f1"], 3), "few ORG": round(r["few"]["strict"]["ORG"]["f1"], 3), "few LOC": round(r["few"]["strict"]["LOC"]["f1"], 3),
    "few invalid%": round(100 * r["few"]["invalid_rate"], 1), "few F1 lenient": round(r["few"]["lenient"]["overall"]["f1"], 3),
    "s/sent": round(r["few"]["sec_per_sent"], 2), "peak GB": round(r["few"]["peak_gb"], 1)} for r in recs]).sort_values("few F1", ascending=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(tbl.to_string(index=False))
tbl.to_csv(f"{OUT}/summary.csv", index=False)
shutil.make_archive(f"{OUT}_results", "zip", OUT); print("\\nsaved:", f"{OUT}_results.zip", "- paste the table above back into the chat")"""


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src.splitlines(keepends=True)}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


nb = {
    "cells": [
        md(MD_TITLE),
        code(CELL_ENV),
        code("%%writefile hindi_ner.py\n" + MODULE),
        *[code(f"%%writefile {n}.py\n" + src) for n, src in EXTRA.items()],
        code(CELL_LOGIN),
        code(CELL_CONFIG),
        code(CELL_DATA),
        code(CELL_RUN),
        code(CELL_SUMMARY),
    ],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
    "nbformat": 4,
    "nbformat_minor": 4,
}
out = ROOT / "notebooks" / "01_model_bakeoff.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print("wrote", out, f"({out.stat().st_size/1024:.1f} KB)")
