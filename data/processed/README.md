---
license: cc0-1.0
language: [hi]
task_categories: [token-classification, text-generation]
tags: [ner, hindi, naamapadam, json]
pretty_name: Naamapadam Hindi NER as JSON (cleaned, leak-free)
size_categories: [10K<n<100K]
configs:
- config_name: default
  data_files:
  - {split: train_rules_30k, path: train_rules_30k.jsonl}
  - {split: train_pilot_5k, path: train_pilot_5k.jsonl}
  - {split: validation_clean, path: validation_clean.jsonl}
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
| `target` | the required output: `{"entities": [{"text": ..., "type": "PER|ORG|LOC"}]}`, entities in sentence order, text = entity tokens joined by one space |
| `n_entities` | number of entities in `target` |
| `fixes` | label fixes applied to this row (rules files only) |

## How it was built (row counts)
**validation_clean** (used to choose checkpoints, learning rate and model; never test):
| step | rows |
|---|---|
| validation rows | 13,460 |
| - sentence also in test | -359 |
| - near-duplicate | -13 |
| **validation_clean** | **13,088** |

**train pools**:
| step | rows |
|---|---|
| train rows | 985,787 |
| - sentence also in test | -47 |
| - sentence also in validation | -1,875 |
| - near-duplicate (letters-only key, first kept) | -59,420 |
| **pool `none`** | **924,445** |
| - DROP rules | -19,201 |
| **pool `rules`** (then FIX rules applied) | **905,244** |

**Rules** (`src/data_rules.py`). DROP the row if a PER entity is longer than 5 tokens, an ORG longer than 8 or a LOC longer than 7
(clause-long spans from alignment failure: 17861 rows), or if a PER entity consists only of titles such as "राष्ट्रपति"
(1377 rows). FIX: strip a leading honorific (श्री, डॉ, ...) from a PER span (12060 rows); set a pronoun or adverb tagged as an entity
(यहां, वहीं, उन्होंने ...) to O (2372 rows). A row can be hit by both DROP rules; 19201 rows were dropped in total.
Disclosure: the per-type length limits and the honorific decision were informed by aggregate statistics of the hand-labelled
test split (no test sentence was used). See the project README.

## Files
| file | rows | entities | rows with no entity |
|---|---|---|---|
| `train_rules_30k.jsonl` | 30,000 | 64,828 | 10.16% |
| `train_pilot_5k.jsonl` | 5,000 | 10,672 | 10.56% |
| `validation_clean.jsonl` | 13,088 | 29,746 | 9.57% |

Sampling is seeded (seed 0). `train_pilot_5k` (5,000 rows) and `train_rules_30k` (30,000 rows) are random samples of the `rules` pool; `validation_clean` is the whole cleaned validation split. The two training samples were drawn independently, so about 3.7% of the pilot rows (183 of 5,000) also appear in `train_rules_30k`.

## Known remaining noise
The rules do not catch wrong types or non-entities tagged as entities (e.g. a market name "हुनर हाट" tagged PER). Reading
60 random train rows found at least one clear error in about 35% of them.
