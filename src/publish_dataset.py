"""publish_dataset.py - writes the dataset card and uploads data/processed to the Hugging Face Hub.

Usage (needs a WRITE token: run `hf auth login` once):
    python3 src/publish_dataset.py --repo <your-username>/naamapadam-hi-ner [--private] [--files a.jsonl b.jsonl ...]
"""
import argparse
import json
import os

CARD = """---
license: cc0-1.0
language: [hi]
task_categories: [token-classification, text-generation]
tags: [ner, hindi, naamapadam, json]
pretty_name: Naamapadam Hindi NER as JSON (cleaned, leak-free)
size_categories: [10K<n<100K]
configs:
- config_name: default
  data_files:
{configs}
---
# Naamapadam Hindi NER as JSON (cleaned, leak-free)

Built from [`ai4bharat/naamapadam`](https://huggingface.co/datasets/ai4bharat/naamapadam) config `hi` (CC0), from the raw
`data/hi_IndicNER_v1.0.zip`. The train and validation labels are **machine-generated** (English NER projected onto Hindi
through word alignment) and noisy. **Nothing here comes from the test split, and no row's sentence appears in it**
(checked by exact match and by a letters-only match that ignores punctuation and spacing).

Code: `src/data_prep.py`, rules in `src/data_rules.py`, analysis in `src/data_analysis.py` (project repo).

## Each row
| field | meaning |
|---|---|
| `id` | `train-<row index in the original train file>` or `val-<index>` |
| `sentence` | tokens joined by one space (the model input) |
| `tokens`, `tags` | original tokens and BIO tags (after fixes, for the rules files) |
| `target` | the required output: `{{"entities": [{{"text": ..., "type": "PER|ORG|LOC"}}]}}`, entities in sentence order, text = entity tokens joined by one space |
| `n_entities` | number of entities in `target` |
| `fixes` | label fixes applied to this row (rules files only) |

## How it was built (row counts)
**validation_clean** (used to choose checkpoints, learning rate and model; never test):
{val_table}

**train pools**:
{train_table}

**Rules** (`src/data_rules.py`). DROP the row if a PER entity is longer than 5 tokens, an ORG longer than 8 or a LOC longer than 7
(clause-long spans from alignment failure: {drop_long} rows), or if a PER entity consists only of titles such as "राष्ट्रपति"
({drop_title} rows). FIX: strip a leading honorific (श्री, डॉ, ...) from a PER span ({fix_hon} rows); set a pronoun or adverb tagged as an entity
(यहां, वहीं, उन्होंने ...) to O ({fix_pro} rows). A row can be hit by both DROP rules; {drop_total} rows were dropped in total.
Disclosure: the per-type length limits and the honorific decision were informed by aggregate statistics of the hand-labelled
test split (no test sentence was used). See the project README.

## Files
{file_table}

Sampling is seeded (seed {seed}). {sampling_note}

## Known remaining noise
The rules do not catch wrong types or non-entities tagged as entities (e.g. a market name "हुनर हाट" tagged PER). Reading
60 random train rows found at least one clear error in about 35% of them.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--dir", default="data/processed")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--card-only", action="store_true", help="write README.md, do not upload")
    ap.add_argument("--files", nargs="*", default=None, help="only these .jsonl files go on the card and are uploaded (default: all in the stats file)")
    a = ap.parse_args()
    st = json.load(open(os.path.join(a.dir, "stats.json")))
    keep = set(a.files) if a.files else set(st["files"])
    missing = keep - set(st["files"])
    assert not missing, f"not in stats.json: {missing}"
    configs = "\n".join(f"  - {{split: {k[:-6]}, path: {k}}}" for k in st["files"] if k in keep)
    if {"train_none_30k.jsonl", "train_loss_candidates_40k.jsonl"} <= keep:
        sampling_note = ("`train_rules_30k` and `train_none_30k` are equal-size arms for the filtering ablation; `train_loss_candidates_40k` is scored by a "
                         "pilot model and its lowest-loss 30k rows form the third arm.")
    else:
        sampling_note = ("`train_pilot_5k` (5,000 rows) and `train_rules_30k` (30,000 rows) are random samples of the `rules` pool; "
                         "`validation_clean` is the whole cleaned validation split. The two training samples were drawn independently, so about 3.7% "
                         "of the pilot rows (183 of 5,000) also appear in `train_rules_30k`.")
    v, t = st["validation_clean"], st["train"]
    val_table = "\n".join(["| step | rows |", "|---|---|", f"| validation rows | {v['rows_in']:,} |",
                           f"| - sentence also in test | -{v['removed_in_test']:,} |", f"| - near-duplicate | -{v['removed_duplicate']:,} |",
                           f"| **validation_clean** | **{v['rows_out']:,}** |"])
    train_table = "\n".join(["| step | rows |", "|---|---|", f"| train rows | {t['rows_in']:,} |",
                             f"| - sentence also in test | -{t['removed_in_test']:,} |", f"| - sentence also in validation | -{t['removed_in_validation']:,} |",
                             f"| - near-duplicate (letters-only key, first kept) | -{t['removed_duplicate']:,} |",
                             f"| **pool `none`** | **{t['pool_none']:,}** |", f"| - DROP rules | -{t['rules_drop_rows_total']:,} |",
                             f"| **pool `rules`** (then FIX rules applied) | **{t['pool_rules']:,}** |"])
    file_table = "\n".join(["| file | rows | entities | rows with no entity |", "|---|---|---|---|"] +
                           [f"| `{k}` | {x['rows']:,} | {x['entities']:,} | {x['rows_without_entities_%']}% |" for k, x in st["files"].items() if k in keep])
    card = CARD.format(configs=configs, sampling_note=sampling_note, val_table=val_table, train_table=train_table, file_table=file_table, seed=st["seed"],
                       drop_long=t["rules_drop_hits_per_rule"]["long_span_typed"], drop_title=t["rules_drop_hits_per_rule"]["title_only_PER"],
                       drop_total=t["rules_drop_rows_total"], fix_hon=t["rules_fix_rows_per_rule"]["honorific_in_span"],
                       fix_pro=t["rules_fix_rows_per_rule"]["pronoun_or_adverb"])
    open(os.path.join(a.dir, "README.md"), "w", encoding="utf-8").write(card)
    print("wrote", os.path.join(a.dir, "README.md"))
    if a.card_only:
        return
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(a.repo, repo_type="dataset", private=a.private, exist_ok=True)
    api.upload_folder(folder_path=a.dir, repo_id=a.repo, repo_type="dataset", commit_message="processed naamapadam-hi NER-as-JSON data",
                      allow_patterns=sorted(keep) + ["README.md"] if a.files else None)
    print(f"uploaded to https://huggingface.co/datasets/{a.repo}")


if __name__ == "__main__":
    main()
