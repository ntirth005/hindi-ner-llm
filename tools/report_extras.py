"""Extra test-split numbers for the report, from the saved results of notebook 08 (results/raw/kaggle_nb08/).

    python3 tools/report_extras.py

Writes results/test_by_type.csv  (untrained and fine-tuned: precision, recall, F1 per type and overall, 95% bootstrap intervals)
and    results/test_cost.csv     (tokens per test sentence of each model's tokenizer; inference time over the whole test split).
Intervals resample sentences with the same method and seed as src/eval_adapter.bootstrap_f1.
"""
import csv
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import hindi_ner as H  # noqa: E402

RAW = ROOT / "results" / "raw" / "kaggle_nb08" / "runs" / "eval_base"
MODELS = {"qwen3-1.7b": "Qwen/Qwen3-1.7B", "gemma-3-1b-it": "google/gemma-3-1b-it",
          "smollm2-1.7b-instruct": "HuggingFaceTB/SmolLM2-1.7B-Instruct"}
SYSTEMS = {"base-zero": "untrained, no examples", "base-few": "untrained, 6 examples", "tuned": "fine-tuned"}
TYPES = ("PER", "ORG", "LOC", "overall")


def main():
    from transformers import AutoTokenizer

    rows, cost = [], []
    for short, model_id in MODELS.items():
        tok = AutoTokenizer.from_pretrained(model_id)
        seconds = {}
        for key, system in SYSTEMS.items():
            path = RAW / f"{short}.{key}.test.json"
            if not path.exists():
                sys.exit(f"missing {path}\nRun: python3 tools/fetch_raw.py")
            r = json.load(open(path, encoding="utf-8"))
            m = np.array(r["counts"])
            point = H.prf_from_matrix(m)
            rng = np.random.default_rng(0)
            boot = [H.prf_from_matrix(m[rng.integers(0, len(m), len(m))]) for _ in range(2000)]
            for t in TYPES:
                f = [b[t]["f1"] for b in boot]
                rows.append(dict(model=short, system=system, type=t,
                                 **{k: round(point[t][k], 3) for k in ("precision", "recall", "f1")},
                                 f1_lo=round(float(np.quantile(f, 0.025)), 3), f1_hi=round(float(np.quantile(f, 0.975)), 3)))
            seconds[key] = r["seconds"]
        sentences = [s for s in r["sentences"] if s.strip()]
        tokens = [len(tok(s, add_special_tokens=False)["input_ids"]) for s in sentences]
        words = sum(len(s.split()) for s in sentences)
        cost.append(dict(model=short, sentences=len(sentences), tokens_per_sentence=round(sum(tokens) / len(tokens), 1),
                         tokens_per_word=round(sum(tokens) / words, 2), seconds_untrained_no_examples=seconds["base-zero"],
                         seconds_untrained_6_examples=seconds["base-few"], seconds_fine_tuned=seconds["tuned"]))
    for name, data in (("test_by_type.csv", rows), ("test_cost.csv", cost)):
        with open(ROOT / "results" / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    print(f"wrote test_by_type.csv ({len(rows)} rows) and test_cost.csv ({len(cost)} rows)")


if __name__ == "__main__":
    main()
