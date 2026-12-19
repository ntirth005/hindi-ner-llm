"""Builds the training notebooks from the tested modules in src/.
Usage: python3 tools/make_train_nbs.py
Current run order: 03_pilot -> 06_three_models_30k. 04 and 05 live in notebooks/archive/ (old plan, reused later for the seed repeat and the data ablation).
  03_pilot.ipynb            3 models on 5k rows: 3 learning rates, then rank / batch / dropout one at a time; validation only
  04_train_main_seed0.ipynb main run: rules-filtered 30k, seed 0
  05_train_main_seed1.ipynb same, seed 1 (variance)
  06_ablation_none.ipynb    ablation arm: unfiltered 30k (same size, still leak-free and de-duplicated)
  07_ablation_loss.ipynb    ablation arm: score 40k candidates with the pilot model, keep the lowest-loss 30k, train
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = {n: (ROOT / "src" / f"{n}.py").read_text() for n in ["hindi_ner", "train_lora", "data_rules", "gpu_pool", "run_job", "bakeoff", "data_prep", "data_analysis", "eval_adapter"]}

SETUP_MD = """**Kaggle setup:** Accelerator GPU T4 x2 (or P100) - Internet On - Add-ons > Secrets: `HF_TOKEN` (a WRITE token, tick *Attached*).
The training data is built from the original source inside the notebook (pinned commit, ~1 min); nothing needs to be published first.
If the session dies, just Run All again: finished runs are skipped and an interrupted run resumes from its last Hub checkpoint."""

ENV = """import importlib, subprocess, sys
if importlib.util.find_spec("peft") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "peft"], check=True)
# Kaggle ships torchao 0.10; recent peft raises ImportError on any torchao that old while adding LoRA layers. We do not use torchao.
if importlib.util.find_spec("torchao") is not None:
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=True)
import torch, transformers, peft
print("torch", torch.__version__, "| transformers", transformers.__version__, "| peft", peft.__version__)
print(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True, capture_output=True, text=True).stdout or "NO GPU - enable an accelerator!")"""

LOGIN = """import os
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

COMMON_CFG = """import os
HF_USER = "ntirth005"                                  # your Hugging Face username
DATA_REPO = None   # data is built from the source in the next cell (pinned commit); publishing is a separate step
DATA_DIR = "/kaggle/working/data" if os.path.isdir("/kaggle/working") else "data/processed"
OUT_ROOT = "/kaggle/working/runs" if os.path.isdir("/kaggle/working") else "runs"
os.makedirs(OUT_ROOT, exist_ok=True)
VAL_FILE = f"{DATA_DIR}/validation_clean.jsonl"
"""

DONE_HELPER = """import json, gc, torch
from huggingface_hub import HfApi, hf_hub_download
api = HfApi()
def finished(run_name):
    \"\"\"metrics.json of a run that already completed and was pushed, else None (so Run All skips it).\"\"\"
    try:
        if api.file_exists(f"{HF_USER}/{run_name}", "metrics.json"):
            return json.load(open(hf_hub_download(f"{HF_USER}/{run_name}", "metrics.json")))
    except Exception:
        pass
    return None
def free():
    gc.collect(); torch.cuda.empty_cache()
def row(m):
    o = m["val_f1_strict"]["overall"]
    return {"run": m["config"]["run_name"], "model": m["config"]["model_id"].split("/")[-1], "lr": m["config"]["lr"],
            "train_file": m["config"]["train_file"], "seed": m["config"]["seed"], "best_val_loss": round(m["best_eval_loss"], 4),
            "val_F1": round(o["f1"], 3), "val_P": round(o["precision"], 3), "val_R": round(o["recall"], 3),
            **{f"val_{t}": round(m["val_f1_strict"][t]["f1"], 3) for t in ("PER", "ORG", "LOC")},
            "invalid%": round(100 * m["val_invalid_rate"], 1), "train_min": round(m["train_seconds"] / 60, 1),
            "gpu_min": round(m["total_gpu_seconds"] / 60, 1), "precision": m["precision"], "gpu": m["gpu"]}"""

PILOT_CFG = COMMON_CFG + """
# Every model is tried at three learning rates, so each one enters the 30k run (notebook 06) with its own best rate.
# Why these three (bake-off, results/bakeoff_result.csv):
#   Qwen3-1.7B    1.72B, few-shot F1 0.507, invalid JSON 10% - best start
#   SmolLM2-1.7B  1.71B, few-shot F1 0.228, invalid JSON 30% - same size as Qwen, weak start
#   Gemma-3-1b    1.00B, few-shot F1 0.391, invalid JSON 32% - smaller, cheapest Hindi tokenizer, same format problem as SmolLM2
PILOT_MODELS = ["Qwen/Qwen3-1.7B", "google/gemma-3-1b-it", "HuggingFaceTB/SmolLM2-1.7B-Instruct"]
LRS = [2e-4, 1e-4, 5e-4, 1e-3]   # the one hyperparameter we tune (RESEARCH_BRIEF Q4); 2e-4 runs first. 1e-3 added after 5e-4 won for every model (edge of the range)
RUN_VARIANTS = False   # rank / batch / dropout were already tested at 5e-4: none helped by more than noise. True re-runs that step.
FIRST_LR = LRS[0]          # the untrained model is scored once per model, in this run
GRID = [(m, lr) for lr in LRS for m in PILOT_MODELS]
TRAIN_FILE = f"{DATA_DIR}/train_pilot_5k.jsonl"
print(len(GRID), "learning-rate runs" + (f" + {3 * len(PILOT_MODELS)} runs for other settings" if RUN_VARIANTS else "") + "; finished ones are skipped, two at a time on T4 x2")"""

PILOT_RUN = """import gpu_pool, pandas as pd
results, jobs = [], []
for mid, lr in GRID:
    name = f"pilot-{mid.split('/')[-1].lower()}-lr{lr:g}"
    m = finished(name)
    if m: print("skip (done):", name); results.append(m); continue
    jobs.append({"name": name, "kind": "train", "args": dict(model_id=mid, train_file=TRAIN_FILE, data_repo=DATA_REPO, val_file=VAL_FILE, run_name=name,
                 seed=0, lr=lr, epochs=1, eval_steps=50, score_base=(lr == FIRST_LR), hub_user=HF_USER, out_root=OUT_ROOT)})
# one run per GPU, two at a time on T4 x2; every run is a plain single-GPU run (effective batch 16)
results += [m for m in gpu_pool.run_jobs(jobs, work_dir=f"{OUT_ROOT}/jobs").values() if m]"""

PILOT_SUMMARY = """assert results, "no pilot run finished - read the FAILED lines above"
tbl = pd.DataFrame([row(m) for m in results])
# untrained score of each model: same 300 validation sentences, same prompt (measured once per model, in its FIRST_LR run)
base = {m["config"]["model_id"].split("/")[-1]: m["base"] for m in results if m.get("base")}
tbl.insert(3, "F1_before", [round(base[k]["f1_strict"]["overall"]["f1"], 3) if k in base else None for k in tbl["model"]])
tbl.insert(4, "F1_after", tbl.pop("val_F1"))
tbl.insert(5, "gain", (tbl["F1_after"] - tbl["F1_before"]).round(3))
tbl.insert(6, "invalid%_before", [round(100 * base[k]["invalid_rate"], 1) if k in base else None for k in tbl["model"]])
tbl.insert(7, "invalid%_after", tbl.pop("invalid%"))
tbl["rows_dropped"] = [m["train_rows_dropped_too_long"] for m in results]
tbl = tbl.sort_values("F1_after", ascending=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(tbl.to_string(index=False))
tbl.to_csv(f"{OUT_ROOT}/pilot_summary.csv", index=False)
print("\\nCompare models on F1_after; gain shows how much training helped. best_val_loss is NOT comparable between models (different tokenizers).")
print("Paste this table back into the chat.")"""

PILOT_PICK = """# Best learning rate PER MODEL: highest validation F1; if several are within 0.02 (noise on 300 sentences), the lowest validation loss among them.
# Loss is comparable here because the rows being compared share one model and tokenizer.
picks = {}
for mid in PILOT_MODELS:
    t = tbl[tbl["model"] == mid.split("/")[-1]]
    if len(t) < len(LRS): print(f"WARNING: {mid}: only {len(t)} of {len(LRS)} learning rates finished")
    if t.empty: continue
    close = t[t["F1_after"] >= t["F1_after"].max() - 0.02 - 1e-9]
    b = close.sort_values("best_val_loss").iloc[0]
    picks[mid] = float(b["lr"])
    edge = " (at the edge of the tested range)" if b["lr"] in (min(LRS), max(LRS)) else ""
    print(f"{mid}: lr {b['lr']:g}{edge} | F1 {b['F1_after']} | {len(close)} rate(s) within 0.02 of the best")
print("\\nBEST_LR =", picks)"""

PILOT_OTHER = """# STEP 2 - other settings, one change at a time, each model at its own best learning rate from step 1.
# Defaults: rank 16 / alpha 32, dropout 0.05, effective batch 16. The step 1 run at the best rate is the 'default' row.
# Epochs are not tested here: on 5k rows a second epoch mostly means more steps, which the 30k run has anyway.
VARIANTS = {
    "rank64":    dict(r=64, alpha=128),           # more trainable weights (same alpha/rank scale)
    "batch8":    dict(batch=4, grad_accum=2),     # smaller batch = twice as many weight updates
    "dropout10": dict(dropout=0.1),               # more regularisation, might help against label noise
}
if not RUN_VARIANTS: VARIANTS = {}
MIN_GAIN = 0.02    # keep the default unless a change beats it by more than this (noise on 300 sentences)
short = lambda mid: mid.split("/")[-1].lower()
var_results, jobs = {}, []
for tag, change in VARIANTS.items():
    for mid, lr in picks.items():
        name = f"pilot-{short(mid)}-lr{lr:g}-{tag}"
        m = finished(name)
        if m: print("skip (done):", name); var_results[name] = m; continue
        jobs.append({"name": name, "kind": "train", "args": dict(model_id=mid, train_file=TRAIN_FILE, data_repo=DATA_REPO, val_file=VAL_FILE, run_name=name,
                     seed=0, lr=lr, epochs=1, eval_steps=50, hub_user=HF_USER, out_root=OUT_ROOT, **change)})
var_results.update({n: m for n, m in gpu_pool.run_jobs(jobs, work_dir=f"{OUT_ROOT}/jobs").items() if m})"""

PILOT_FINAL = """by_name = {**{m["config"]["run_name"]: m for m in results}, **var_results}
rows, best_settings = [], {}
for mid, lr in picks.items():
    base_name = f"pilot-{short(mid)}-lr{lr:g}"
    group = {"default": row(by_name[base_name])}
    for tag in VARIANTS:
        if f"{base_name}-{tag}" in by_name: group[tag] = row(by_name[f"{base_name}-{tag}"])
        else: print(f"WARNING: {base_name}-{tag} did not finish")
    f0 = group["default"]["val_F1"]
    rows += [{"model": r["model"], "lr": lr, "setting": t, "F1": r["val_F1"], "vs_default": round(r["val_F1"] - f0, 3), "val_loss": r["best_val_loss"],
              "invalid%": r["invalid%"], "train_min": r["train_min"]} for t, r in group.items()]
    top = max(group, key=lambda t: group[t]["val_F1"])
    change = VARIANTS[top] if top != "default" and group[top]["val_F1"] - f0 > MIN_GAIN + 1e-9 else {}
    best_settings[mid] = {"lr": lr, **change}
other = pd.DataFrame(rows)
print(other.to_string(index=False))
other.to_csv(f"{OUT_ROOT}/pilot_other_settings.csv", index=False)
print("\\nOnly the single best change is taken per model; combinations were not tested.")
print("Paste both tables back into the chat, and copy this line into notebook 06:\\nBEST_SETTINGS =", best_settings)"""

THREE_CFG = COMMON_CFG + """
# The same three models as the pilot (notebook 03), each trained on the full 30k rules-filtered set. Only the model differs.
# One notebook on T4 x2 trains two models at a time. To split across notebooks, leave one model in this list per notebook.
MODELS = ["Qwen/Qwen3-1.7B", "HuggingFaceTB/SmolLM2-1.7B-Instruct", "google/gemma-3-1b-it"]
# Learning rate per model, from the pilot (notebook 03). Defaults = the 5e-4 that won every model at 2e-4 / 1e-4 / 5e-4.
# After the 1e-3 check: change a model's value to 1e-3 ONLY if its F1 at 1e-3 beat its F1 at 5e-4 by more than 0.02 (and invalid% stayed low).
BEST_SETTINGS = {"Qwen/Qwen3-1.7B": {"lr": 5e-4}, "google/gemma-3-1b-it": {"lr": 5e-4}, "HuggingFaceTB/SmolLM2-1.7B-Instruct": {"lr": 5e-4}}
SEED = 0
RUN_PREFIX = "full30k"   # start of each Hugging Face repo name, e.g. ntirth005/full30k-qwen3-1.7b-lr0.0005. Change it freely; a new prefix means a fresh start (old runs are not skipped or resumed).
assert all(m in BEST_SETTINGS for m in MODELS), "Paste BEST_SETTINGS from notebook 03 first."
TRAIN_FILE = f"{DATA_DIR}/train_rules_30k.jsonl"
GRID = [(m, BEST_SETTINGS[m]["lr"]) for m in MODELS]
print(len(GRID), "full runs on 30k rows, two at a time on T4 x2 (finished ones are skipped)")"""

THREE_RUN = PILOT_RUN.replace('f"pilot-{', 'f"{RUN_PREFIX}-{').replace("seed=0, ", "seed=SEED, ").replace("eval_steps=50, score_base=(lr == FIRST_LR)", "eval_steps=200, score_base=True")
THREE_RUN = THREE_RUN.replace('-lr{lr:g}"', '-lr{lr:g}" + "".join(f"-{k}{v}" for k, v in extra.items())').replace("    name = f", "    extra = {k: v for k, v in BEST_SETTINGS[mid].items() if k != 'lr'}   # rank / batch / dropout change, if any\n    name = f", 1).replace("out_root=OUT_ROOT)", "out_root=OUT_ROOT, **extra)")
assert "{RUN_PREFIX}-" in THREE_RUN and "score_base=True" in THREE_RUN and "eval_steps=200" in THREE_RUN and "seed=SEED" in THREE_RUN
THREE_SUMMARY = PILOT_SUMMARY.split('print("Paste this table')[0].replace("pilot_summary", "full30k_summary").replace("no pilot run", "no run") + 'print("Paste this table back into the chat.")'

EVAL_CFG = COMMON_CFG + """
# Repo names of the 30k adapters from notebook 06 (change them if you changed RUN_PREFIX there).
ADAPTERS = {"Qwen/Qwen3-1.7B": "full30k-qwen3-1.7b-lr0.0005",
            "google/gemma-3-1b-it": "full30k-gemma-3-1b-it-lr0.0005",
            "HuggingFaceTB/SmolLM2-1.7B-Instruct": "full30k-smollm2-1.7b-instruct-lr0.0005"}
VAL_MODELS = list(ADAPTERS)                                   # larger validation: all three
TEST_MODELS = list(ADAPTERS)                                  # hand-corrected test split: all three, for the report. The model is chosen on VALIDATION (rule printed at the end), never from these scores.
N_VAL = 2000                  # fresh validation sentences (not the 500 used to pick checkpoints or the 300 used to compare models)
RUN_TEST = True               # the test split is REPORTED, never used to choose a model or setting. A finished test result is never re-run.
RAW_DIR = "/tmp/raw_naamapadam"
EVAL_DIR = f"{OUT_ROOT}/eval"
print(len(VAL_MODELS), "validation scorings" + (f" + {len(TEST_MODELS)} test scorings" if RUN_TEST else "") + "; finished ones are skipped")"""

EVAL_RUN = """import gpu_pool
# Choosing the model uses VALIDATION only (rule printed in the last cell). Test scores below are reported, never used to choose.
def eval_job(mid, split):
    tag = ADAPTERS[mid]
    return {"name": f"eval-{split}-{tag}", "kind": "eval", "args": dict(model_id=mid, adapter=f"{HF_USER}/{tag}", split=split, tag=tag,
            n=N_VAL, val_file=VAL_FILE, raw_dir=RAW_DIR, out_dir=EVAL_DIR)}
jobs = [eval_job(m, "validation") for m in VAL_MODELS] + ([eval_job(m, "test") for m in TEST_MODELS] if RUN_TEST else [])
jobs = [j for j in jobs if not os.path.exists(f"{EVAL_DIR}/{j['args']['tag']}.{j['args']['split']}.json")]   # already scored: skip
gpu_pool.run_jobs(jobs, work_dir=f"{OUT_ROOT}/jobs")"""

EVAL_SUMMARY = """import glob, json
import numpy as np, pandas as pd
import eval_adapter as E
R = {}
for f in sorted(glob.glob(f"{EVAL_DIR}/*.json")):
    r = json.load(open(f))
    if not r.get("smoke"): R[(r["split"], r["tag"])] = r
rows = []
for (split, tag), r in sorted(R.items()):
    lo, hi = E.bootstrap_f1(np.array(r["counts"])); o = r["strict"]
    rows.append({"split": split, "run": tag, "n": r["n_sentences"], "F1": round(o["overall"]["f1"], 3), "95% CI": f"{lo:.3f}-{hi:.3f}",
                 "P": round(o["overall"]["precision"], 3), "R": round(o["overall"]["recall"], 3), "PER": round(o["PER"]["f1"], 3),
                 "ORG": round(o["ORG"]["f1"], 3), "LOC": round(o["LOC"]["f1"], 3), "invalid%": round(100 * r["invalid_rate"], 1),
                 "s/sent": round(r["sec_per_sentence"], 2)})
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).to_string(index=False))
Q, G = ADAPTERS["Qwen/Qwen3-1.7B"], ADAPTERS["google/gemma-3-1b-it"]
S = ADAPTERS["HuggingFaceTB/SmolLM2-1.7B-Instruct"]
for split, x, y, name in [("validation", G, Q, "Gemma minus Qwen"), ("validation", S, Q, "SmolLM2 minus Qwen"), ("validation", S, G, "SmolLM2 minus Gemma"), ("test", G, Q, "Gemma minus Qwen"), ("test", S, Q, "SmolLM2 minus Qwen"), ("test", S, G, "SmolLM2 minus Gemma")]:
    if (split, x) in R and (split, y) in R:
        d = E.paired_bootstrap(np.array(R[(split, x)]["counts"]), np.array(R[(split, y)]["counts"]))
        print(f"{split}: {name} F1 = {d['diff']:+.3f} (95% CI {d['lo']:+.3f} to {d['hi']:+.3f})" + ("  <- the CI includes 0: a tie" if d["lo"] <= 0 <= d["hi"] else ""))
if ("validation", Q) in R and ("validation", G) in R:
    gap = R[("validation", Q)]["strict"]["overall"]["f1"] - R[("validation", G)]["strict"]["overall"]["f1"]
    print(f"\\nRULE (fixed before looking, uses VALIDATION only): choose Gemma unless Qwen leads by more than 0.03. Qwen leads by {gap:+.3f} -> choose",
          "QWEN" if gap > 0.03 else "GEMMA")
print("Test scores are for reporting. They are not used to choose. Paste this table back into the chat.")"""

BASE_CFG = COMMON_CFG + """
# Scores, on the hand-corrected TEST split and in this one run: (a) the untrained model with no examples, (b) the untrained model with
# 6 hand-written examples, (c) the fine-tuned 30k adapter. Everything is loaded from Hugging Face and scored by the same code on the same
# sentences, so the differences are paired. This is a baseline comparison; nothing here is used to choose a model.
ADAPTERS = {"Qwen/Qwen3-1.7B": "full30k-qwen3-1.7b-lr0.0005",
            "google/gemma-3-1b-it": "full30k-gemma-3-1b-it-lr0.0005",
            "HuggingFaceTB/SmolLM2-1.7B-Instruct": "full30k-smollm2-1.7b-instruct-lr0.0005"}
MODELS = list(ADAPTERS)       # remove the models you do not need (each one costs about 30-60 min)
RAW_DIR = "/tmp/raw_naamapadam"
EVAL_DIR = f"{OUT_ROOT}/eval_base"
SYSTEMS = [("base-zero", None, "none"), ("base-few", None, "hand"), ("tuned", "ADAPTER", "none")]   # (label, adapter, prompt examples)
print(len(MODELS) * len(SYSTEMS), "test scorings; finished ones are skipped")"""

BASE_RUN = """import gpu_pool
def tag_of(mid, label): return f"{mid.split('/')[-1].lower()}.{label}"
jobs = []
for mid in MODELS:
    for label, adapter, shots in SYSTEMS:
        tag = tag_of(mid, label)
        if os.path.exists(f"{EVAL_DIR}/{tag}.test.json"): continue          # already scored: skip
        jobs.append({"name": f"basecmp-{tag}", "kind": "eval", "args": dict(model_id=mid, adapter=(f"{HF_USER}/{ADAPTERS[mid]}" if adapter else None),
                     shots=shots, split="test", tag=tag, n=0, val_file=VAL_FILE, raw_dir=RAW_DIR, out_dir=EVAL_DIR)})
gpu_pool.run_jobs(jobs, work_dir=f"{OUT_ROOT}/jobs")"""

BASE_SUMMARY = """import glob, json
import numpy as np, pandas as pd
import eval_adapter as E
R = {}
for f in sorted(glob.glob(f"{EVAL_DIR}/*.test.json")):
    r = json.load(open(f))
    if not r.get("smoke"): R[r["tag"]] = r
rows = []
for mid in MODELS:
    for label, _, _ in SYSTEMS:
        r = R.get(tag_of(mid, label))
        if not r: continue
        lo, hi = E.bootstrap_f1(np.array(r["counts"])); o = r["strict"]
        rows.append({"model": mid.split("/")[-1], "system": label, "n": r["n_sentences"], "F1": round(o["overall"]["f1"], 3), "95% CI": f"{lo:.3f}-{hi:.3f}",
                     "P": round(o["overall"]["precision"], 3), "R": round(o["overall"]["recall"], 3), "PER": round(o["PER"]["f1"], 3), "ORG": round(o["ORG"]["f1"], 3),
                     "LOC": round(o["LOC"]["f1"], 3), "invalid%": round(100 * r["invalid_rate"], 1), "s/sent": round(r["sec_per_sentence"], 2)})
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).to_string(index=False))
print()
for mid in MODELS:
    t = R.get(tag_of(mid, "tuned"))
    for label in ("base-zero", "base-few"):
        b = R.get(tag_of(mid, label))
        if t and b:
            d = E.paired_bootstrap(np.array(t["counts"]), np.array(b["counts"]))
            print(f"{mid.split('/')[-1]}: fine-tuned minus {label} F1 = {d['diff']:+.3f} (95% CI {d['lo']:+.3f} to {d['hi']:+.3f})")
print("Paste this back into the chat. The fine-tuned rows should match the test rows of notebook 07 (greedy decoding is deterministic).")"""

MAIN_CFG = COMMON_CFG + """
MODEL_ID = None   # <- from the pilot (notebook 03): best validation F1
LR = None         # <- from the pilot
TRAIN_FILE = f"{DATA_DIR}/train_rules_30k.jsonl"
SEEDS = [0, 1]    # run in parallel, one per GPU
assert MODEL_ID and LR, "Set MODEL_ID and LR from the pilot results (notebook 03) before running."
"""

MAIN_RUN = """import gpu_pool, pandas as pd
runs, jobs = [], []
for seed in SEEDS:
    name = f"main-rules-seed{seed}"
    m = finished(name)
    if m: print("already finished:", name); runs.append(m); continue
    jobs.append({"name": name, "kind": "train", "args": dict(model_id=MODEL_ID, train_file=TRAIN_FILE, data_repo=DATA_REPO, val_file=VAL_FILE,
                 run_name=name, seed=seed, lr=LR, epochs=1, eval_steps=200, hub_user=HF_USER, out_root=OUT_ROOT)})
runs += [m for m in gpu_pool.run_jobs(jobs, work_dir=f"{OUT_ROOT}/jobs").values() if m]
print(pd.DataFrame([row(m) for m in runs]).to_string(index=False))
for m in runs: print(m["config"]["run_name"], "validation loss:", [(e["step"], round(e["eval_loss"], 4)) for e in m["eval_loss"]])
print("Paste this back into the chat.")"""

ABL_CFG = COMMON_CFG + """
MODEL_ID = None    # <- from the pilot
LR = None          # <- from the pilot
PILOT_RUN = None   # <- the pilot run of MODEL_ID at LR, e.g. "pilot-qwen2.5-1.5b-instruct-lr0.0002" (its adapter scores rows)
SEED = 0           # compare against main-rules-seed0 (notebook 04): same seed, same size, only the data differs
N_KEEP = 30000
assert MODEL_ID and LR and PILOT_RUN, "Set MODEL_ID, LR and PILOT_RUN from the pilot results first."
"""

ABL_RUN = """import gpu_pool, pandas as pd
LOSS_FILE = f"{OUT_ROOT}/train_loss_30k.jsonl"
common = dict(model_id=MODEL_ID, data_repo=DATA_REPO, val_file=VAL_FILE, seed=SEED, lr=LR, epochs=1, eval_steps=200, hub_user=HF_USER, out_root=OUT_ROOT)
runs, jobs = [], []
if (m := finished(f"ablation-none-seed{SEED}")): runs.append(m)
else: jobs.append({"name": f"ablation-none-seed{SEED}", "kind": "train",
                   "args": dict(common, train_file=f"{DATA_DIR}/train_none_30k.jsonl", run_name=f"ablation-none-seed{SEED}")})
if (m := finished(f"ablation-loss-seed{SEED}")): runs.append(m)
else:
    have_file = os.path.exists(LOSS_FILE)
    if not have_file:   # score the 40k candidates with the pilot adapter, keep the lowest-loss 30k
        jobs.append({"name": "loss-filter", "kind": "loss_filter", "args": dict(model_id=MODEL_ID, adapter=f"{HF_USER}/{PILOT_RUN}",
                     candidates=f"{DATA_DIR}/train_loss_candidates_40k.jsonl", data_repo=None, n_keep=N_KEEP, out_file=LOSS_FILE, upload=False)})
    jobs.append({"name": f"ablation-loss-seed{SEED}", "kind": "train", "after": [] if have_file else ["loss-filter"],
                 "args": dict(common, train_file=LOSS_FILE, run_name=f"ablation-loss-seed{SEED}")})
# GPU 0: loss scoring then the loss-arm training; GPU 1: the unfiltered arm, all at once
res = gpu_pool.run_jobs(jobs, work_dir=f"{OUT_ROOT}/jobs")
if res.get("loss-filter"):
    st = res["loss-filter"]
    print(f"loss filter: kept {st['kept']} of {st['scored']} | threshold {st['loss_threshold']:.3f} | rule-flagged share kept "
          f"{st['rule_flagged_share_kept']:.1%} vs dropped {st['rule_flagged_share_dropped']:.1%}")
    for e in st["highest_loss_examples"][:8]: print(f"  {e['loss']:.2f} | {e['sentence'][:80]} -> {e['target'][:100]}")
runs += [m for n, m in res.items() if m and n.startswith("ablation")]
print(pd.DataFrame([row(m) for m in runs]).to_string(index=False))
print("Paste this back into the chat.")"""


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src.splitlines(keepends=True)}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def nb(title, cells, modules=("hindi_ner", "train_lora")):
    head = [md(title + "\n\n" + SETUP_MD), code(ENV)] + [code(f"%%writefile {m}.py\n" + SRC[m]) for m in modules] + [code(LOGIN), code(DONE_HELPER)]
    return {"cells": head + cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                                 "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}


BUILD = """import subprocess, sys, json, os
# Build the training data from the ORIGINAL source (ai4bharat/naamapadam, pinned commit) - about 1 minute on CPU.
if not os.path.exists(f"{DATA_DIR}/stats.json"):
    subprocess.run([sys.executable, "data_prep.py", "--out", DATA_DIR, "--raw-dir", "/tmp/raw_naamapadam"], check=True)
st = json.load(open(f"{DATA_DIR}/stats.json"))
print("source", st["source"], "@", st["source_revision"][:8])
for f, x in st["files"].items(): print(f"  {f:35s} rows {x['rows']:>6,}  sha256 {x['sha256'][:16]}")
print("Compare these fingerprints with the local build (data/processed/stats.json): identical = identical training data.")"""

POOL = ("hindi_ner", "train_lora", "data_rules", "gpu_pool", "run_job", "data_analysis", "data_prep")
EVAL_POOL = POOL + ("eval_adapter",)
books = {
    "03_pilot.ipynb": nb("# 03 - LoRA pilot: 3 models (5k rows): learning rate first, then rank, batch size and dropout. Selected on validation only. Two runs at a time, one per GPU.",
                         [code(PILOT_CFG), code(BUILD), code(PILOT_RUN), code(PILOT_SUMMARY), code(PILOT_PICK), code(PILOT_OTHER), code(PILOT_FINAL)], modules=POOL),
    "06_three_models_30k.ipynb": nb("# 06 - Three models on the full 30k rows, scored before and after training (validation only)",
                                    [code(THREE_CFG), code(BUILD), code(THREE_RUN), code(THREE_SUMMARY)], modules=POOL),
    "07_evaluate.ipynb": nb("# 07 - Evaluate the 30k adapters: larger validation sample and the hand-corrected test split (all three; test is reported, not used to choose)",
                            [code(EVAL_CFG), code(BUILD), code(EVAL_RUN), code(EVAL_SUMMARY)], modules=EVAL_POOL),
    "08_baseline_vs_tuned.ipynb": nb("# 08 - Untrained vs fine-tuned on the test split, scored in one run from Hugging Face (zero-shot, 6-shot, fine-tuned 30k)",
                                     [code(BASE_CFG), code(BUILD), code(BASE_RUN), code(BASE_SUMMARY)], modules=EVAL_POOL),
    "04_train_main.ipynb": nb("# 04 - Main training: rules-filtered 30k, seeds 0 and 1 in parallel (one per GPU)",
                              [code(MAIN_CFG), code(BUILD), code(MAIN_RUN)], modules=POOL),
    "05_ablation.ipynb": nb("# 05 - Ablation at equal size (30k, seed 0): unfiltered vs loss-filtered; the rules arm is main-rules-seed0 from notebook 04",
                            [code(ABL_CFG), code(BUILD), code(ABL_RUN)], modules=POOL),
}
ARCHIVED = {"04_train_main.ipynb", "05_ablation.ipynb"}   # first plan, kept for later (seed repeat, data ablation); not part of the current run order
for name, book in books.items():
    path = ROOT / "notebooks" / ("archive" if name in ARCHIVED else "") / name
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(book, ensure_ascii=False, indent=1))
    print("wrote", path.relative_to(ROOT), f"({len(book['cells'])} cells)")
