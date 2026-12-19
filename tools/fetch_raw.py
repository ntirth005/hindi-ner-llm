r"""Downloads the raw run outputs that every number in the README is built from, into results/raw/ (git-ignored).

    python3 tools/fetch_raw.py                  # Hugging Face metrics.json files, then checks the Kaggle files of notebooks 07 and 08
    python3 tools/fetch_raw.py --skip-kaggle    # Hugging Face only

1. Hugging Face (public repos, no login needed): the `metrics.json` of the 3 final runs and the 21 pilot runs
   -> results/raw/<repo name>.metrics.json   (scores before and after training, per-type F1, loss curves, timings)
2. Kaggle: only the small scored files of notebooks 07 and 08 are needed (NOT the adapters or checkpoints in the same output).
   Download them by hand from each notebook's Output tab into results/raw/kaggle_nb07/ and results/raw/kaggle_nb08/;
   this script checks that all 27 expected files are there and lists any that are missing.
   With the Kaggle CLI logged in (`kaggle auth login`) the same files can be fetched without the models:
   kaggle kernels output naumisharanyatirth/hindi-ner-07-larger-validation-and-test -p results/raw/kaggle_nb07 --file-pattern '\.(validation|test)\.json$|\.predictions\.jsonl$'
   kaggle kernels output naumisharanyatirth/hindi-ner-08-untrained-vs-fine-tuned -p results/raw/kaggle_nb08 --file-pattern '\.(validation|test)\.json$|\.predictions\.jsonl$'

Then: python3 tools/make_results_csv.py && python3 tools/make_graphs.py && node tools/export_figures.js
"""
import argparse
import pathlib
import shutil
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
HF_USER = "ntirth005"
MODELS = ["qwen3-1.7b", "gemma-3-1b-it", "smollm2-1.7b-instruct"]
LRS = ["0.0001", "0.0002", "0.0005", "0.001"]
VARIANTS = ["rank64", "batch8", "dropout10"]


def run_names():
    names = [f"full30k-{m}-lr0.0005" for m in MODELS]
    names += [f"pilot-{m}-lr{lr}" for m in MODELS for lr in LRS]
    names += [f"pilot-{m}-lr0.0005-{v}" for m in MODELS for v in VARIANTS]
    return names


def fetch_hf():
    from huggingface_hub import hf_hub_download

    RAW.mkdir(parents=True, exist_ok=True)
    for name in run_names():
        dest = RAW / f"{name}.metrics.json"
        if dest.exists():
            print("have", dest.name)
            continue
        shutil.copy(hf_hub_download(f"{HF_USER}/{name}", "metrics.json"), dest)
        print("downloaded", dest.name)


def expected_kaggle():
    out = {"kaggle_nb07": [], "kaggle_nb08": []}
    for m in MODELS:
        run = f"full30k-{m}-lr0.0005"
        out["kaggle_nb07"] += [f"{run}.validation.json", f"{run}.test.json", f"{run}.test.predictions.jsonl"]
        for label in ("base-zero", "base-few", "tuned"):
            out["kaggle_nb08"] += [f"{m}.{label}.test.json", f"{m}.{label}.test.predictions.jsonl"]
    return out


def check_kaggle():
    ok = True
    for d, names in expected_kaggle().items():
        have = {p.name for p in (RAW / d).rglob("*") if p.is_file()}
        missing = [n for n in names if n not in have]
        ok &= not missing
        print(f"{d}: {len(names) - len(missing)}/{len(names)} files present")
        for n in missing:
            print("   missing", n)
    if not ok:
        print("\nDownload the missing files from the notebooks' Output tabs (runs/eval/ for 07, runs/eval_base/ for 08) into the folders above.")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-kaggle", action="store_true")
    a = ap.parse_args()
    fetch_hf()
    if not a.skip_kaggle:
        sys.exit(0 if check_kaggle() else 1)
