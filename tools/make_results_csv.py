"""Builds the merged result tables from the raw run outputs. Nothing is typed in by hand: every number is read from a file.

    python3 tools/fetch_raw.py            # once: downloads the raw outputs into results/raw/
    python3 tools/make_results_csv.py     # -> results/all_results.csv, results/paired_differences.csv, results/loss_curves.csv
    python3 tools/make_graphs.py && node tools/export_figures.js

Sources (all under results/raw/ unless noted):
  results/bakeoff_result.csv                         the 7-model bake-off (notebook 01)
  <run>.metrics.json   (Hugging Face)                pilot runs (notebook 03) and the three 30k runs (notebook 06): scores, loss curves, timings
  kaggle_nb07/**/<run>.<split>.json   (Kaggle)       2,000-sentence validation and test scores with per-sentence counts (notebook 07)
  kaggle_nb08/**/<model>.<system>.test.json (Kaggle) untrained vs fine-tuned on the test split (notebook 08)
  kaggle_nb09/**/seed1-<model>.<split>.json  (Kaggle) Qwen and Gemma retrained with training seed 1 (notebook 09)
Confidence intervals and paired differences are recomputed here from the per-sentence counts with the same functions the notebooks used
(src/eval_adapter.py: 2,000 bootstrap resamples, seed 0). Scores are strict F1 (exact text and type).
Nothing is written unless every source is present, so a half-built table can never replace a good one.
"""
import argparse
import csv
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import eval_adapter as E  # noqa: E402  (needs numpy only)

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default=str(ROOT / "results" / "raw"))
ap.add_argument("--out", default=str(ROOT / "results"))
A = ap.parse_args()
RAW, OUT = pathlib.Path(A.raw), pathlib.Path(A.out)

FIELDS = ["source", "model", "system", "split", "n", "f1", "ci_lo", "ci_hi", "precision", "recall", "f1_per", "f1_org", "f1_loc",
          "p_per", "r_per", "p_org", "r_org", "p_loc", "r_loc",
          "invalid_pct", "sec_per_sentence", "train_min", "note"]
SHORT = {"qwen3-1.7b": "Qwen3-1.7B", "gemma-3-1b-it": "Gemma-3-1b", "smollm2-1.7b-instruct": "SmolLM2-1.7B"}
MODELS = list(SHORT)
LRS = {"0.0001": "1e-4", "0.0002": "2e-4", "0.0005": "5e-4", "0.001": "1e-3"}
VARIANTS = ["rank64", "batch8", "dropout10"]
V3 = "validation-300"
rows = []


def add(source, model, system, split, n, f1, **kw):
    rows.append({"source": source, "model": model, "system": system, "split": split, "n": n, "f1": f1, **kw})


def need(path, hint):
    if not path.exists():
        sys.exit(f"missing {path}\n{hint}\nRun: python3 tools/fetch_raw.py")
    return path


def metrics(name):
    return json.load(open(need(RAW / f"{name}.metrics.json", f"{name}.metrics.json is a Hugging Face output (notebook 03 or 06)."), encoding="utf-8"))


def per_type(strict):
    return dict(precision=round(strict["overall"]["precision"], 3), recall=round(strict["overall"]["recall"], 3),
                f1_per=round(strict["PER"]["f1"], 3), f1_org=round(strict["ORG"]["f1"], 3), f1_loc=round(strict["LOC"]["f1"], 3),
                **{f"{k}_{t.lower()}": round(strict[t][name], 3) for t in ("PER", "ORG", "LOC") for k, name in (("p", "precision"), ("r", "recall"))})


# ---- bake-off (notebook 01), untrained, 300 validation sentences -------------------------------------------------------------------
BAKE_NAMES = {"Qwen3-1.7B": SHORT["qwen3-1.7b"], "gemma-3-1b-it": SHORT["gemma-3-1b-it"], "SmolLM2-1.7B-Instruct": SHORT["smollm2-1.7b-instruct"]}
for r in csv.DictReader(open(need(ROOT / "results" / "bakeoff_result.csv", "the bake-off table"), encoding="utf-8")):
    name = BAKE_NAMES.get(r["model"], r["model"])
    add("notebook 01", name, "untrained-6-shot", "validation-300-bakeoff", 300, float(r["few F1"]), invalid_pct=float(r["few invalid%"]))
    add("notebook 01", name, "untrained-zero-shot", "validation-300-bakeoff", 300, float(r["zero F1"]))

# ---- pilot (notebook 03): learning-rate sweep and rank / batch / dropout variants, 5,000 training rows, 300 validation sentences -----------
for m in MODELS:
    for lr, lr_txt in LRS.items():
        d = metrics(f"pilot-{m}-lr{lr}")
        f1, inv, tmin = round(d["val_f1_strict"]["overall"]["f1"], 3), round(100 * d["val_invalid_rate"], 1), round(d["train_seconds"] / 60, 1)
        add("notebook 03", SHORT[m], f"lr-sweep-{lr_txt}", V3, 300, f1, invalid_pct=inv, train_min=tmin,
            note=f"5k rows, lr {lr_txt}, validation loss {d['best_eval_loss']:.4f}", **per_type(d["val_f1_strict"]))
        if lr == "0.0005":
            add("notebook 03", SHORT[m], "fine-tuned-5k", V3, 300, f1, invalid_pct=inv, train_min=tmin, note="lr 5e-4, default settings", **per_type(d["val_f1_strict"]))
    for v in VARIANTS:
        d = metrics(f"pilot-{m}-lr0.0005-{v}")
        add("notebook 03", SHORT[m], f"fine-tuned-5k-{v}", V3, 300, round(d["val_f1_strict"]["overall"]["f1"], 3), invalid_pct=round(100 * d["val_invalid_rate"], 1),
            train_min=round(d["train_seconds"] / 60, 1), note=f"lr 5e-4, {v}", **per_type(d["val_f1_strict"]))

# ---- 30k training (notebook 06), the same 300 validation sentences, before and after --------------------------------------------------
for m in MODELS:
    d = metrics(f"full30k-{m}-lr0.0005")
    b = d["base"]
    add("notebook 06", SHORT[m], "untrained-zero-shot", V3, 300, round(b["f1_strict"]["overall"]["f1"], 3), invalid_pct=round(100 * b["invalid_rate"], 1))
    add("notebook 06", SHORT[m], "fine-tuned-30k", V3, 300, round(d["val_f1_strict"]["overall"]["f1"], 3), invalid_pct=round(100 * d["val_invalid_rate"], 1),
        train_min=round(d["train_seconds"] / 60, 1), note=f"validation loss {d['best_eval_loss']:.4f}; {d['trainable_params']:,} trainable parameters",
        **per_type(d["val_f1_strict"]))

# ---- notebooks 07 and 08: scored files with per-sentence counts ----------------------------------------------------------------------
found = {}
for f in sorted([*RAW.glob("kaggle_nb0*/**/*.test.json"), *RAW.glob("kaggle_nb0*/**/*.validation.json")]):   # only the scored files, not models or tokenizers
    try:
        r = json.load(open(f, encoding="utf-8"))
    except Exception:
        continue
    if isinstance(r, dict) and "counts" in r and "tag" in r and not r.get("smoke"):
        found[(r["tag"], r["split"])] = r
if not found:
    sys.exit(f"no scored files (*.test.json, *.validation.json) under {RAW}/kaggle_nb07 and kaggle_nb08.\nSee the list printed by: python3 tools/fetch_raw.py")


def ev(tag, split):
    if (tag, split) not in found:
        sys.exit(f"missing the scored file for '{tag}' on '{split}' (output of notebook { {'full30k': '07', 'seed1': '09'}.get(tag.split('-')[0], '08')}).\nRun: python3 tools/fetch_raw.py")
    r = found[(tag, split)]
    return r, np.array(r["counts"])


def eval_row(source, m, system, split, r, cm):
    lo, hi = E.bootstrap_f1(cm)
    add(source, SHORT[m], system, split, r["n_sentences"], round(r["strict"]["overall"]["f1"], 3), ci_lo=round(lo, 3), ci_hi=round(hi, 3),
        invalid_pct=round(100 * r["invalid_rate"], 1), sec_per_sentence=round(r["sec_per_sentence"], 2), **per_type(r["strict"]))


paired = []
for m in MODELS:
    run = f"full30k-{m}-lr0.0005"
    r, cm = ev(run, "validation")
    eval_row("notebook 07", m, "fine-tuned-30k", "validation-2000", r, cm)
    # test split: notebook 08 scored the untrained models and the tuned adapter in one run; the tuned score must equal notebook 07's
    counts = {}
    for label, system in [("base-zero", "untrained-zero-shot"), ("base-few", "untrained-6-shot"), ("tuned", "fine-tuned-30k")]:
        r8, cm8 = ev(f"{m}.{label}", "test")
        eval_row("notebook 08", m, system, "test", r8, cm8)
        counts[label] = cm8
    _, cm7 = ev(run, "test")
    assert np.array_equal(cm7, counts["tuned"]), f"{m}: the fine-tuned test counts of notebooks 07 and 08 differ (greedy scoring should be deterministic)"
    for label, name in [("base-zero", "no examples"), ("base-few", "6 examples")]:
        d = E.paired_bootstrap(counts["tuned"], counts[label])
        paired.append(dict(kind=f"fine-tuned minus untrained ({name})", a=SHORT[m], b=SHORT[m], split="test", diff=round(d["diff"], 3), lo=round(d["lo"], 3), hi=round(d["hi"], 3)))

for split in ("validation", "test"):
    cms = {m: ev(f"full30k-{m}-lr0.0005", split)[1] for m in MODELS}
    for a, b in [("gemma-3-1b-it", "qwen3-1.7b"), ("smollm2-1.7b-instruct", "qwen3-1.7b"), ("smollm2-1.7b-instruct", "gemma-3-1b-it")]:
        d = E.paired_bootstrap(cms[a], cms[b])
        paired.append(dict(kind="model comparison", a=SHORT[a], b=SHORT[b], split=split, diff=round(d["diff"], 3), lo=round(d["lo"], 3), hi=round(d["hi"], 3)))

# ---- notebook 09: Qwen and Gemma retrained with training seed 1, same rows and settings, same evaluation sentences -------------------
for split, label in (("validation", "validation-2000"), ("test", "test")):
    cms = {}
    for m in ("qwen3-1.7b", "gemma-3-1b-it"):
        r, cms[m] = ev(f"seed1-{m}-lr0.0005", split)
        assert r["ids"] == ev(f"full30k-{m}-lr0.0005", split)[0]["ids"], f"{m} {split}: seed 0 and seed 1 were not scored on the same sentences"
        eval_row("notebook 09", m, "fine-tuned-30k-seed1", label, r, cms[m])
    d = E.paired_bootstrap(cms["gemma-3-1b-it"], cms["qwen3-1.7b"])
    paired.append(dict(kind="model comparison, seed 1", a=SHORT["gemma-3-1b-it"], b=SHORT["qwen3-1.7b"], split=split,
                       diff=round(d["diff"], 3), lo=round(d["lo"], 3), hi=round(d["hi"], 3)))

# ---- loss curves of the three 30k runs ---------------------------------------------------------------------------------------------------
loss = []
for m in MODELS:
    d = metrics(f"full30k-{m}-lr0.0005")
    loss += [[SHORT[m], "train", e["step"], round(e["loss"], 5)] for e in d["train_loss"]]
    loss += [[SHORT[m], "validation", e["step"], round(e["eval_loss"], 5)] for e in d["eval_loss"]]

# ---- everything was read: write the files -----------------------------------------------------------------------------------------------------
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / "all_results.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=FIELDS)
    w.writeheader()
    w.writerows(rows)
with open(OUT / "paired_differences.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=["kind", "a", "b", "split", "diff", "lo", "hi"])
    w.writeheader()
    w.writerows(paired)
with open(OUT / "loss_curves.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["model", "kind", "step", "loss"])
    w.writerows(loss)
print(f"wrote {len(rows)} rows to all_results.csv, {len(paired)} to paired_differences.csv, {len(loss)} to loss_curves.csv in {OUT}")
