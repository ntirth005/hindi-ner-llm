r"""Fetches the run outputs that the tables, figures and error analysis are built from.

    python3 tools/fetch_raw.py
        The author's results: metrics.json files from Hugging Face, then a check that the Kaggle files of notebooks 07, 08 and 09 are present.
        The bake-off and pilot tables are already in the repo and are not touched.

    python3 tools/fetch_raw.py --hf-user YOU --kaggle-user YOU
        Your own rerun of the notebooks: everything is fetched from your accounts, and results/bakeoff_result.csv and
        results/pilot_summary.csv are REPLACED with yours. Needs the Kaggle command-line tool, logged in (`kaggle auth login`).
        If Kaggle gave your notebooks other names, add e.g. --slug 07=my-evaluation-notebook (repeatable).

What is fetched:
  Hugging Face   metrics.json of the 3 final runs, the 21 pilot runs and the 2 second-seed runs -> results/raw/<repo name>.metrics.json
  Kaggle 01      summary.csv       -> results/bakeoff_result.csv      (only with --kaggle-user)
  Kaggle 03      pilot_summary.csv -> results/pilot_summary.csv       (only with --kaggle-user)
  Kaggle 07, 08, 09  scored answers and predictions, never the models -> results/raw/kaggle_nb07/, kaggle_nb08/ and kaggle_nb09/

Then: python3 tools/make_results_csv.py && python3 tools/make_graphs.py && node tools/export_figures.js && python3 tools/error_analysis.py
"""
import argparse
import csv
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
HF_USER = "ntirth005"
KAGGLE_USER = "naumisharanyatirth"
SLUGS = {"01": "hindi-ner-01-model-bake-off", "03": "hindi-ner-03-lora-pilot-grid-search",
         "07": "hindi-ner-07-larger-validation-and-test", "08": "hindi-ner-08-untrained-vs-fine-tuned",
         "09": "hindi-ner-09-second-seed/1"}          # /1: the version that has saved output
SCORED = r"\.(validation|test)\.json$|\.predictions\.jsonl$"
# notebook -> (file it writes, where it goes in the repo, a column that proves it is the right table)
TABLES = {"01": ("summary.csv", ROOT / "results" / "bakeoff_result.csv", "few F1"),
          "03": ("pilot_summary.csv", ROOT / "results" / "pilot_summary.csv", "F1_after")}
MODELS = ["qwen3-1.7b", "gemma-3-1b-it", "smollm2-1.7b-instruct"]
LRS = ["0.0001", "0.0002", "0.0005", "0.001"]
VARIANTS = ["rank64", "batch8", "dropout10"]
SEED_MODELS = ["qwen3-1.7b", "gemma-3-1b-it"]          # second training seed (notebook 09)


def run_names():
    names = [f"full30k-{m}-lr0.0005" for m in MODELS]
    names += [f"pilot-{m}-lr{lr}" for m in MODELS for lr in LRS]
    names += [f"pilot-{m}-lr0.0005-{v}" for m in MODELS for v in VARIANTS]
    names += [f"seed1-{m}-lr0.0005" for m in SEED_MODELS]
    return names


def fetch_hf(user):
    from huggingface_hub import hf_hub_download

    RAW.mkdir(parents=True, exist_ok=True)
    for name in run_names():          # always copied again, so files of another account are never left behind
        shutil.copy(hf_hub_download(f"{user}/{name}", "metrics.json"), RAW / f"{name}.metrics.json")
        print("fetched", f"{user}/{name}")


def kaggle_output(user, slug, dest, pattern):
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Kaggle: {user}/{slug} -> {dest.relative_to(ROOT)}")
    subprocess.run(["kaggle", "kernels", "output", f"{user}/{slug}", "-p", str(dest), "-o", "--file-pattern", pattern], check=True)


def fetch_kaggle(user, slugs):
    if not shutil.which("kaggle"):
        sys.exit("The Kaggle command-line tool is missing. Install it (`pip install kaggle`), then `kaggle auth login`.")
    for nb in ("07", "08", "09"):
        dest = RAW / f"kaggle_nb{nb}"
        shutil.rmtree(dest, ignore_errors=True)       # no files left over from an earlier account
        kaggle_output(user, slugs[nb], dest, SCORED)
    for nb, (name, target, column) in TABLES.items():
        dest = RAW / f"kaggle_nb{nb}"
        shutil.rmtree(dest, ignore_errors=True)
        kaggle_output(user, slugs[nb], dest, name.replace(".", r"\.") + "$")
        found = [p for p in dest.rglob(name) if p.is_file()]
        if not found:
            sys.exit(f"{name} was not in the output of {user}/{slugs[nb]}; {target.name} was left unchanged.")
        with open(found[0], encoding="utf-8") as fh:
            if column not in next(csv.reader(fh), []):
                sys.exit(f"{found[0]} has no '{column}' column; {target.name} was left unchanged.")
        shutil.copy(found[0], target)
        print("replaced", target.relative_to(ROOT))


def expected_kaggle():
    out = {"kaggle_nb07": [], "kaggle_nb08": [], "kaggle_nb09": []}
    for m in SEED_MODELS:
        run = f"seed1-{m}-lr0.0005"
        out["kaggle_nb09"] += [f"{run}.validation.json", f"{run}.test.json", f"{run}.test.predictions.jsonl"]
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
        print("\nGet the missing files with `--kaggle-user <name>`, or from the notebooks' Output tabs "
              "(runs/eval/ for 07, runs/eval_base/ for 08, runs/eval_seed1/ for 09) into the folders above.")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Fetch run outputs from Hugging Face and Kaggle (see the top of this file).")
    ap.add_argument("--hf-user", default=HF_USER, help="Hugging Face account that holds the trained runs")
    ap.add_argument("--kaggle-user", help="also download from this Kaggle account and replace the bake-off and pilot tables")
    ap.add_argument("--slug", action="append", default=[], metavar="NB=NAME", help="Kaggle notebook name for 01, 03, 07, 08 or 09")
    ap.add_argument("--skip-kaggle", action="store_true", help="Hugging Face only")
    a = ap.parse_args()
    slugs = dict(SLUGS)
    for item in a.slug:
        nb, _, name = item.partition("=")
        if nb not in slugs or not name:
            ap.error(f"--slug must look like 07=notebook-name, got '{item}'")
        slugs[nb] = name
    if a.kaggle_user and a.kaggle_user != KAGGLE_USER and a.hf_user == HF_USER:
        ap.error("you gave your own --kaggle-user; give your own --hf-user too, so two people's results are not mixed")
    fetch_hf(a.hf_user)
    if a.skip_kaggle:
        sys.exit(0)
    if a.kaggle_user:
        fetch_kaggle(a.kaggle_user, slugs)
    sys.exit(0 if check_kaggle() else 1)
