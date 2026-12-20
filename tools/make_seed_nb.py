"""Builds notebooks/09_second_seed.ipynb: Qwen3-1.7B and Gemma-3-1b trained again with seed 1, then scored.

Usage: python3 tools/make_seed_nb.py
The setup, source-code and data cells are copied from notebooks/07_evaluate.ipynb, so the code is the same as before.
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
old = json.load(open(ROOT / "notebooks" / "07_evaluate.ipynb"))["cells"]


def find(start):
    hits = [c for c in old if c["cell_type"] == "code" and "".join(c["source"]).startswith(start)]
    assert hits, start
    return hits[0]


setup = [find("import importlib")] + [c for c in old if "".join(c["source"]).startswith("%%writefile")]
login = [c for c in old if "def hf_login" in "".join(c["source"])] + [find("import json, gc, torch")]
build = find("import subprocess, sys, json, os")


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src.splitlines(keepends=True)}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


TITLE = """# 09 - Second seed: Qwen3-1.7B and Gemma-3-1b (train, then score)

**Kaggle setup:** Accelerator GPU T4 x2, Internet On, Add-ons > Secrets: `HF_TOKEN` (a WRITE token, *Attached*). Then **Save Version > Save & Run All**. Expect about 4.5 hours.

**Only the seed changes** (0 -> 1). Same 30,000 rows, settings, scoring code and sentences. SmolLM2 is left out.

**Decided before running:** both seeds are reported whatever they show. The test split is for reporting only, and `predictions.jsonl` stays the seed 0 one.

If the session stops, Run All again: finished runs are skipped and an unfinished one resumes from its last Hub checkpoint."""

CFG = """import os
HF_USER = "ntirth005"
SEED = 1
MODELS = ["Qwen/Qwen3-1.7B", "google/gemma-3-1b-it"]
NAMES = {m: f"seed{SEED}-{m.split('/')[-1].lower()}-lr0.0005" for m in MODELS}
N_VAL = 2000
DATA_REPO = None
DATA_DIR = "/kaggle/working/data" if os.path.isdir("/kaggle/working") else "data/processed"
OUT_ROOT = "/kaggle/working/runs" if os.path.isdir("/kaggle/working") else "runs"
VAL_FILE = f"{DATA_DIR}/validation_clean.jsonl"
TRAIN_FILE = f"{DATA_DIR}/train_rules_30k.jsonl"
EVAL_DIR = f"{OUT_ROOT}/eval_seed{SEED}"
os.makedirs(OUT_ROOT, exist_ok=True)"""

TRAIN = """import gpu_pool
jobs = []
for mid, name in NAMES.items():
    if finished(name):
        print("skip (done):", name); continue
    jobs.append({"name": name, "kind": "train", "args": dict(model_id=mid, train_file=TRAIN_FILE, data_repo=DATA_REPO, val_file=VAL_FILE,
                 run_name=name, seed=SEED, lr=5e-4, epochs=1, eval_steps=200, hub_user=HF_USER, out_root=OUT_ROOT)})
gpu_pool.run_jobs(jobs, work_dir=f"{OUT_ROOT}/jobs")
missing = [n for n in NAMES.values() if not finished(n)]
assert not missing, f"not finished: {missing} - read the FAILED lines above, then Run All again" """

EVAL = """jobs = []
for split in ("validation", "test"):
    for mid, name in NAMES.items():
        if os.path.exists(f"{EVAL_DIR}/{name}.{split}.json"):
            continue
        jobs.append({"name": f"eval-{split}-{name}", "kind": "eval", "args": dict(model_id=mid, adapter=f"{HF_USER}/{name}", split=split,
                     tag=name, n=N_VAL, val_file=VAL_FILE, raw_dir=None, out_dir=EVAL_DIR)})
gpu_pool.run_jobs(jobs, work_dir=f"{OUT_ROOT}/jobs")"""

SUMMARY = """import numpy as np
import eval_adapter as E
SEED0 = {"validation": {"Qwen/Qwen3-1.7B": 0.740, "google/gemma-3-1b-it": 0.718},   # from notebook 07, for comparison
         "test": {"Qwen/Qwen3-1.7B": 0.799, "google/gemma-3-1b-it": 0.770}}
Q, G = NAMES["Qwen/Qwen3-1.7B"], NAMES["google/gemma-3-1b-it"]
for split in ("validation", "test"):
    R = {n: json.load(open(f"{EVAL_DIR}/{n}.{split}.json")) for n in (Q, G)}
    print(f"\\n== {split} ==")
    for mid, name in NAMES.items():
        r = R[name]; lo, hi = E.bootstrap_f1(np.array(r["counts"])); o = r["strict"]["overall"]; s0 = SEED0[split][mid]
        print(f"{mid.split('/')[-1]:15s} seed1 F1 {o['f1']:.3f} ({lo:.3f}-{hi:.3f}) P {o['precision']:.3f} R {o['recall']:.3f} "
              f"| seed0 {s0:.3f} | change {o['f1'] - s0:+.3f} | invalid {r['invalid_rate']:.1%}")
    d = E.paired_bootstrap(np.array(R[G]["counts"]), np.array(R[Q]["counts"]))
    print(f"Gemma minus Qwen, seed 1: {d['diff']:+.3f} ({d['lo']:+.3f} to {d['hi']:+.3f})")
for name in NAMES.values():
    m = finished(name)
    print(name, "train min", round(m["train_seconds"] / 60), "| GPU", m["gpu"])
print("\\nDownload only the files in", EVAL_DIR, "and paste this output into the chat.")"""

cells = [md(TITLE)] + setup + login + [code(CFG), build, code(TRAIN), code(EVAL), code(SUMMARY)]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
json.dump(nb, open(ROOT / "notebooks" / "09_second_seed.ipynb", "w"), indent=1, ensure_ascii=False)
print("wrote notebooks/09_second_seed.ipynb,", len(cells), "cells")
