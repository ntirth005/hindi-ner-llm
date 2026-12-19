# Hindi NER (`naamapadam`) with `<2B` Language Models

Generative Hindi Named Entity Recognition (people `PER`, organisations `ORG`, places `LOC`) framed as strict JSON extraction, on [`ai4bharat/naamapadam`](https://huggingface.co/datasets/ai4bharat/naamapadam) (`hi`), using LoRA fine-tuning of open-weight models under 2 billion parameters.

The model reads one Hindi sentence and must answer only with JSON:

```json
{"entities": [{"text": "नरेंद्र मोदी", "type": "PER"}, {"text": "दिल्ली", "type": "LOC"}]}
```

<!-- REMOVE THIS NOTE (the next quote line) once every `TO FILL` below is done -->
> **How to read this file.** Sections 1–12 are the write-up. Parts marked **`TO FILL`** need a result or a decision that is not in the project yet. Appendix A keeps the full model bake-off. Appendix B explains the terms in plain words. Section 14 is the live project status.

## Contents

1. [Summary and headline result](#1-summary-and-headline-result)
2. [Task and data](#2-task-and-data)
3. [Data preparation](#3-data-preparation)
4. [Models considered (bake-off)](#4-models-considered-bake-off)
5. [Method: how the models were trained](#5-method-how-the-models-were-trained)
6. [Experiments, step by step](#6-experiments-step-by-step)
7. [How results are scored](#7-how-results-are-scored)
8. [Results in detail](#8-results-in-detail)
9. [Choosing the final model](#9-choosing-the-final-model)
10. [Limitations and honest caveats](#10-limitations-and-honest-caveats)
11. [How to reproduce](#11-how-to-reproduce)
12. [Repository layout](#12-repository-layout)
13. [Reference points](#13-reference-points)
14. [Project status](#14-project-status)
- [Appendix A: Model bake-off in full](#appendix-a-model-bake-off-in-full)
- [Appendix B: Plain-word glossary](#appendix-b-plain-word-glossary)

---

## 1. Summary and headline result

Three small models (Qwen3-1.7B, Gemma-3-1b-it, SmolLM2-1.7B-Instruct) were fine-tuned with LoRA on **30,000** cleaned Hindi training sentences (1 epoch, one run each). Each was then scored on a **held-out test set** of 864 sentences with human-corrected labels. **A name counts as correct only if its text and its type both match exactly (strict F1).**

| Model | No training, no examples | No training, 6 examples | **Fine-tuned** | Gain over 6 examples |
|---|---|---|---|---|
| **Qwen3-1.7B** | 0.359 | 0.534 | **0.799** (0.775–0.821) | +0.264 |
| Gemma-3-1b-it | 0.000 | 0.411 | **0.770** (0.746–0.792) | +0.358 |
| SmolLM2-1.7B | 0.126 | 0.210 | **0.737** (0.711–0.763) | +0.527 |

*(Test set, strict F1, 95% interval in brackets. Gains are from the paired bootstrap in notebook 08.)*

![Untrained vs fine-tuned F1 on the test set](results/figures/fig1_untrained_vs_finetuned.svg)

*Source: `results/raw/kaggle_nb08/runs/eval_base/*.test.json` (Kaggle output of notebook 08); intervals and gains recomputed by `tools/make_results_csv.py` (`results/all_results.csv`, `results/paired_differences.csv`).*

- **Fine-tuning is what makes these models usable.** Untrained, they often do not even return valid JSON (Gemma: 99.9% of answers invalid with no examples). After training, 0.2–1.9% are invalid.
- **Qwen3-1.7B is best on every check:** validation (2,000 sentences) 0.740 vs Gemma 0.718 vs SmolLM2 0.684; test 0.799 vs 0.770 vs 0.737. The order never changed.
- **Organisations (`ORG`) are the hardest type** for every model (see section 8).
- **Final model:** `TO FILL` (see section 9: Qwen3-1.7B is recommended; the pre-written rule, taken literally, says Gemma).
- For scale: the published IndicNER encoder reaches about 83 F1 on this test set when trained on about 1 million rows, and annotators agree with each other at about 94 F1. These small models used 3% of the training rows.

### 1.1 The project in four steps

| Step | What was done | Training rows | Models | Scored on | Main result | Kaggle notebook | Saved on Hugging Face |
|---|---|---|---|---|---|---|---|
| **A. Bake-off** (section 4) | 7 untrained models, zero-shot and 6-shot | none | 7 | 300 validation | Qwen3-1.7B best untrained (0.507 few-shot) | [`01_model_bakeoff`](https://www.kaggle.com/code/naumisharanyatirth/hindi-ner-01-model-bake-off) | not saved (no training) |
| **B. Pilot / grid search** (section 6.1) | Learning rate (4 values), then rank, batch, dropout | 5,000 | 3 | 300 validation | lr **5e-4** best for all three; other settings within noise | [`03_pilot`](https://www.kaggle.com/code/naumisharanyatirth/hindi-ner-03-lora-pilot-grid-search) | `pilot-*` adapters |
| **C. Final training** (section 6.2) | One run per model at the best settings | 30,000 | 3 | 300 validation | 0.701 / 0.705 / 0.650 (Qwen / Gemma / SmolLM2) | [`06_three_models_30k`](https://www.kaggle.com/code/naumisharanyatirth/hindi-ner-06-train-3-models-on-30k) | `full30k-*` adapters (**the final models**) |
| **D. Evaluation** (sections 6.3–6.4) | Bigger validation, test, untrained baselines | none (scoring only) | 3 | 2,000 validation, 864 test | Test F1 0.799 / 0.770 / 0.737 | [`07_evaluate`](https://www.kaggle.com/code/naumisharanyatirth/hindi-ner-07-larger-validation-and-test), [`08_baseline_vs_tuned`](https://www.kaggle.com/code/naumisharanyatirth/hindi-ner-08-untrained-vs-fine-tuned) | reads the `full30k-*` adapters |

### 1.2 Links

All three final adapters and all 21 pilot adapters (12 learning-rate runs, 9 rank / batch / dropout runs) are public on Hugging Face. Each repo holds the LoRA adapter, `metrics.json` and the training checkpoints. (New runs from the notebooks are created private by default, `private=True` in `src/train_lora.py`.)

| What | Link |
|---|---|
| Kaggle: model bake-off (`01_model_bakeoff`) | [Hindi NER 01 - Model bake-off](https://www.kaggle.com/code/naumisharanyatirth/hindi-ner-01-model-bake-off) |
| Kaggle: pilot / grid search (`03_pilot`) | [Hindi NER 03 - LoRA pilot (grid search)](https://www.kaggle.com/code/naumisharanyatirth/hindi-ner-03-lora-pilot-grid-search) |
| Kaggle: 30K training of three models (`06_three_models_30k`) | [Hindi NER 06 - Train 3 models on 30K](https://www.kaggle.com/code/naumisharanyatirth/hindi-ner-06-train-3-models-on-30k) |
| Kaggle: larger validation and test (`07_evaluate`) | [Hindi NER 07 - Larger validation and test](https://www.kaggle.com/code/naumisharanyatirth/hindi-ner-07-larger-validation-and-test) |
| Kaggle: untrained vs fine-tuned (`08_baseline_vs_tuned`) | [Hindi NER 08 - Untrained vs fine-tuned](https://www.kaggle.com/code/naumisharanyatirth/hindi-ner-08-untrained-vs-fine-tuned) |
| Hugging Face: **Qwen3-1.7B final adapter** | [`ntirth005/full30k-qwen3-1.7b-lr0.0005`](https://huggingface.co/ntirth005/full30k-qwen3-1.7b-lr0.0005) |
| Hugging Face: **Gemma-3-1b final adapter** | [`ntirth005/full30k-gemma-3-1b-it-lr0.0005`](https://huggingface.co/ntirth005/full30k-gemma-3-1b-it-lr0.0005) |
| Hugging Face: **SmolLM2-1.7B final adapter** | [`ntirth005/full30k-smollm2-1.7b-instruct-lr0.0005`](https://huggingface.co/ntirth005/full30k-smollm2-1.7b-instruct-lr0.0005) |
| Hugging Face: pilot adapters (learning-rate grid) | named `ntirth005/pilot-<model>-lr<value>`, e.g. [`pilot-qwen3-1.7b-lr0.0005`](https://huggingface.co/ntirth005/pilot-qwen3-1.7b-lr0.0005) |
| Hugging Face: pilot adapters (rank / batch / dropout) | named `ntirth005/pilot-<model>-lr0.0005-<rank64 \| batch8 \| dropout10>`, e.g. [`pilot-qwen3-1.7b-lr0.0005-rank64`](https://huggingface.co/ntirth005/pilot-qwen3-1.7b-lr0.0005-rank64) |
| Hugging Face: **processed dataset** (3 files: pilot 5K, train 30K, clean validation) | [`ntirth005/naamapadam-hi-ner`](https://huggingface.co/datasets/ntirth005/naamapadam-hi-ner) |

Each adapter repo also holds `metrics.json` (training and validation loss per step, final scores, timings), which is the data for the loss-curve figure.

---

## 2. Task and data

**Task.** Given a Hindi sentence, list every person, organisation and place, copied exactly as written in the sentence, with its type. The answer must be a JSON object in a fixed shape. Invalid JSON is scored as "found nothing".

**Dataset.** [`ai4bharat/naamapadam`](https://huggingface.co/datasets/ai4bharat/naamapadam), Hindi (`hi`), read from the raw archive `data/hi_IndicNER_v1.0.zip` at pinned revision `9d4f21ac57d11ed4f9ea64854fdc9f5618e61acc`.

| Split | Rows | How its labels were made |
|---|---|---|
| Train | 985,787 | Projected automatically from English (noisy) |
| Validation | 13,460 | Projected automatically (noisy) |
| Test | 867 (864 with at least one entity) | Annotated and corrected by humans |

Consequence: **validation scores are lower than test scores** for the same model, because the validation answers themselves contain mistakes. Compare models within one split, never across.

Entity counts: the test set has 1,929 gold entities. About 10% of training rows have no entity at all; they are kept on purpose so the model learns to answer `{"entities": []}`. For the 3 empty test rows the answer is fixed to empty without asking the model.

---

## 3. Data preparation

Code: `src/data_prep.py`, `src/data_rules.py`, `src/data_analysis.py`. Output: `data/processed/` (rebuildable in about 40 seconds; the large `.jsonl` files are git-ignored).

**Step 1. Check the raw data.** The raw archive was verified row by row against the Hugging Face parquet copy, because the dataset loading script is not supported by `datasets` 5.x. Result file: `results/stage1_data_analysis.txt`.

**Step 2. Remove leakage.** Any training or validation sentence that also appears in the test set (or a training sentence that appears in validation) is removed, by exact string match and by a letters-only match that ignores spacing and punctuation. Near-duplicates inside training are also removed.

| Pool | Rows | How |
|---|---|---|
| Raw train | 985,787 | |
| − overlap with test | −47 | exact + letters-only match |
| − overlap with validation | −1,875 | exact + letters-only match |
| − near-duplicates | −59,420 | |
| **Pool `none`** | **924,445** | cleaned, no label rules |
| − rows dropped by noise rules | −19,201 | `long_span_typed` 17,861; `title_only_PER` 1,377 |
| **Pool `rules`** | **905,244** | cleaned and rule-filtered; training rows come from here |
| `validation_clean` | 13,088 | 13,460 − 359 overlapping test − 13 duplicates |

**Step 3. Noise rules (`src/data_rules.py`).** Because training labels were projected automatically, some are wrong. Cheap rules catch the clearest cases:

- **DROP** the row if an entity is implausibly long for its type (`PER` over 5 words, `ORG` over 8, `LOC` over 7), or if the only "person" is a title such as "श्री".
- **FIX** (keep the row, repair the label): strip an honorific from the front of a name (12,060 rows); set a pronoun or adverb wrongly tagged as an entity back to "not an entity" (2,372 rows).

**Step 4. Seeded samples** (fixed random seed, so they can be rebuilt exactly):

| File | Rows | Used for |
|---|---|---|
| `train_pilot_5k.jsonl` | 5,000 | Pilot (section 6) |
| `train_rules_30k.jsonl` | 30,000 | Final training of all three models |
| `train_none_30k.jsonl` | 30,000 | Planned ablation: no rules (not run) |
| `train_loss_candidates_40k.jsonl` | 40,000 | Planned ablation: keep lowest-loss rows (not run) |

**Published data.** The three files that were actually used (`train_pilot_5k`, `train_rules_30k`, `validation_clean`) are on Hugging Face with a dataset card: [`ntirth005/naamapadam-hi-ner`](https://huggingface.co/datasets/ntirth005/naamapadam-hi-ner). The test split is not included. The two ablation files (`train_none_30k`, `train_loss_candidates_40k`) can be rebuilt locally but were not published, because those experiments were not run.

> **Disclosure.** The rule thresholds (length caps, honorific stripping, which rules to reject as over-eager) were partly informed by **aggregate statistics** of the human-labelled test split. No test sentence is used in training, in choosing a checkpoint, or in choosing a model.

---

## 4. Models considered (bake-off)

Seven open models under 2 billion parameters were tried **without any training** on 300 validation sentences: once with only the instruction (zero-shot) and once with 6 hand-written examples (few-shot). Full table, prompt and tokenizer notes are in [Appendix A](#appendix-a-model-bake-off-in-full).

| Model | Params | Zero-shot F1 | Few-shot F1 | Invalid JSON (few-shot) | Hindi tokens per word |
|---|---|---|---|---|---|
| Qwen3-1.7B | 1.72B | 0.276 | **0.507** | 10.3% | 4.51 |
| Gemma-3-1b-it | 1.00B | 0.000 | 0.391 | 32.0% | **1.28** |
| Qwen3-0.6B | 0.60B | 0.066 | 0.388 | 8.3% | 4.51 |
| Llama-3.2-1B-Instruct | 1.24B | 0.155 | 0.383 | 10.3% | 2.61 |
| Qwen2.5-1.5B-Instruct | 1.54B | 0.195 | 0.378 | 6.7% | 4.51 |
| SmolLM2-1.7B-Instruct | 1.71B | 0.152 | 0.228 | 30.3% | 5.34 |
| LFM2-1.2B | 1.17B | 0.008 | 0.052 | 76.0% | 6.05 |

**Why these three were fine-tuned.** Qwen3-1.7B was the best untrained model. Gemma-3-1b was kept because it had the cheapest Hindi tokenizer (1.28 tokens per word) but scored 0 zero-shot, so it shows how much fine-tuning alone can add. SmolLM2-1.7B was kept as a weak-baseline comparison from a different model family. Weak untrained scores were treated as room to improve, not a reason to drop a model.

**Kaggle notebook:** [`01_model_bakeoff`](https://www.kaggle.com/code/naumisharanyatirth/hindi-ner-01-model-bake-off). **Saved on Hugging Face:** nothing; no model was trained in this step.

*Source: `results/bakeoff_result.csv` is the summary table this notebook writes (`/kaggle/working/bakeoff/summary.csv`), kept in the repo; the per-model answers stay in the Kaggle output and were not downloaded.*

---

## 5. Method: how the models were trained

Code: `src/train_lora.py`, `src/hindi_ner.py`. Everything ran on Kaggle (2 × T4 GPUs, about 15 GB each; one job per GPU), through notebooks `03`, `06`, `07` and `08` (links in section 1.2).

**LoRA in one paragraph.** The base model's weights stay frozen. Small extra matrices ("adapters") are attached to every linear layer and only those are trained: about **17.4 million** numbers, roughly 1% of Qwen3-1.7B. The result is a small adapter file instead of a whole new model.

| Setting | Value | Meaning |
|---|---|---|
| Method | LoRA (PEFT) | train small adapters, freeze the base |
| Where | `target_modules="all-linear"` | every linear layer in attention and the feed-forward blocks |
| Rank `r` | 16 | adapter size (bigger = more capacity) |
| `lora_alpha` | 32 | scales adapter strength (scale = alpha / r = 2) |
| `lora_dropout` | 0.05 | randomly ignores 5% of adapter inputs while training, to reduce overfitting |
| Epochs | 1 | one pass over the 30,000 rows |
| Batch | 4 per step × 4 accumulation = 16 | 30,000 / 16 ≈ **1,875 optimizer steps** |
| Learning rate | 5e-4 (picked in the pilot) | step size |
| Schedule | cosine decay, 3% warm-up | rises for the first 3% of steps, then falls smoothly |
| `max_len` | 1024 tokens | 512 cut 8–9% of entities for Qwen's tokenizer (see below) |
| Optimizer | AdamW (Hugging Face Trainer default; the fused kernel on torch 2.8 or newer), betas 0.9 / 0.999, epsilon 1e-8, **weight decay 0**, gradient clipping 1.0 | **not set in the code**; values checked against the `transformers` 5.27.1 source |
| Seed | 0 | |
| Checkpoints | evaluated every 200 steps (50 in the pilot); best by validation loss kept | |
| Precision | fp16 for Qwen and SmolLM2; **fp32 for Gemma** | fp16 overflows on Gemma 3; fp32 makes it slower |
| Gradient checkpointing | on | saves GPU memory |

**Answer-only loss.** The model sees `system prompt + sentence + JSON answer`, but the loss is computed **only on the JSON answer tokens**. Prompt tokens are masked (`-100`), so the model is not rewarded for copying the prompt.

**Same prompt everywhere.** One fixed `SYSTEM_PROMPT` followed by the sentence is used in training and in every scoring run (`CHAT_KW = {"enable_thinking": False, "date_string": "26 Jul 2024"}`). Few-shot runs prepend the 6 hand-written `HAND_SHOTS`, which do not occur in the test split.

**Why `max_len` is 1024.** At 512 tokens about 2% of rows (but **8–9% of all entities**, because long rows hold many entities) were cut off for Qwen's tokenizer. At 1024, 0 rows were dropped for Qwen and Gemma and 14 for SmolLM2. Batch size 4 with 4 accumulation steps keeps memory in range.

---

## 6. Experiments, step by step

This section covers steps B to D of the table in section 1.1 (step A, the bake-off, is section 4).

### 6.1 Step B: pilot and grid search on 5,000 rows (`notebooks/03_pilot.ipynb`)

**What and why.** Before spending hours on the big run, the three models were trained on a small sample (`train_pilot_5k`, 5,000 rows, one epoch) to find settings that work. All scoring used the same 300 validation sentences, and validation only. The search was done in two passes: first the learning rate (the setting that matters most), then, at each model's best learning rate, one change at a time to rank, batch size and dropout.

**Kaggle notebook:** [`03_pilot`](https://www.kaggle.com/code/naumisharanyatirth/hindi-ner-03-lora-pilot-grid-search). **Saved on Hugging Face:** every pilot run was pushed as `ntirth005/pilot-<model>-lr<value>` (and `...-rank64`, `-batch8`, `-dropout10` for pass 2); see section 1.2.

**Pass 1: learning rate (grid search).** Four values: 1e-4, 2e-4, 5e-4 and 1e-3, for each of the three models (12 runs). The first three values ran first; 1e-3 was added afterwards, because 5e-4 had won for every model and the next value up had to be checked.

| Model | lr 1e-4 | lr 2e-4 | **lr 5e-4** | lr 1e-3 | Best |
|---|---|---|---|---|---|
| Qwen3-1.7B | 0.639 | 0.653 | **0.676** | 0.673 | 5e-4 |
| Gemma-3-1b-it | 0.596 | 0.613 | **0.649** | 0.635 | 5e-4 |
| SmolLM2-1.7B | 0.481 | 0.524 | **0.544** | 0.541 | 5e-4 |

*(F1 on 300 validation sentences, strict. Source: `results/raw/<run>.metrics.json` (Hugging Face, downloaded by `tools/fetch_raw.py`), all 12 runs; the same numbers are in `results/pilot_summary.csv`, the table notebook 03 writes to its Kaggle output, which I cross-checked against the Hugging Face files, 36 values, no differences. It also lists validation loss, invalid-JSON rate and training time.)*

![F1 against learning rate for each model](results/figures/fig7_learning_rate.svg)

*Source: `results/raw/<run>.metrics.json` (Hugging Face, downloaded by `tools/fetch_raw.py`), the 12 `pilot-*-lr<value>` runs.*

Reading: F1 rises steadily from 1e-4 to 5e-4 for every model, then is flat or slightly lower at 1e-3 (Qwen −0.003, Gemma −0.014, SmolLM2 −0.003). The 5e-4 value therefore sits at the top of a plateau, and the 1e-3 check did not find a better value above it. SmolLM2's validation loss was marginally lower at 1e-3 (0.0754 vs 0.0771) but its F1 was not better, so **5e-4 was used for all three models**. Rule used: switch away from the default only if another value gains more than **0.02** F1 (the noise level of a 300-sentence score is about ±0.03). Invalid-JSON rates stayed between 0.3% and 1.3% at every learning rate.

**Pass 2: rank, batch size and dropout.** At lr 5e-4, each model was re-trained three more times, changing one setting at a time and keeping everything else the same. What each change means:

| Change | Exact setting | What it tests | Why it might help |
|---|---|---|---|
| **Default** | rank 16, alpha 32; batch 4 × 4 accumulation = effective 16; dropout 0.05 | the reference run (the 5e-4 run from pass 1) | |
| **Rank 64** | rank 64, alpha 128 (alpha / rank stays 2) | 4× more trainable adapter weights | more capacity to learn the task |
| **Batch 8** | batch 4 × 2 accumulation = effective 8 | twice as many weight updates in the same epoch | faster learning on a small sample |
| **Dropout 0.1** | dropout 0.1 instead of 0.05 | stronger regularisation | may resist noisy labels |

| Model | Default | Rank 64 | Batch 8 | Dropout 0.1 |
|---|---|---|---|---|
| Qwen3-1.7B | 0.676 | 0.663 (−0.013) | 0.685 (+0.009) | 0.679 (+0.003) |
| Gemma-3-1b-it | 0.649 | 0.634 (−0.015) | 0.649 (0.000) | 0.635 (−0.014) |
| SmolLM2-1.7B | 0.544 | 0.559 (+0.015) | 0.565 (+0.021) | 0.537 (−0.007) |

*(F1 on the same 300 validation sentences; difference from the default in brackets. Source: `results/raw/<run>.metrics.json` (Hugging Face, downloaded by `tools/fetch_raw.py`), the `pilot-*-rank64`, `-batch8` and `-dropout10` runs.)*

Reading: nearly every change is inside the ±0.03 noise of 300 sentences, and the direction is not consistent across models (rank 64 helped SmolLM2 and hurt the other two). Rank 64 also trains more weights for no reliable gain. The one value above the 0.02 bar is **SmolLM2 with batch 8 (+0.021)**; it clears the bar only by 0.001 and was not repeated, so it was treated as noise and the **defaults were kept for all three models**. That keeps the three final runs identical except for the model, which is what makes the comparison fair. It also costs about 30% more training time (batch 8 means twice as many updates), which was a further reason not to adopt it.

Pilot training time for the default run (5,000 rows): Qwen 34.5 min, Gemma 49.9 min, SmolLM2 35.3 min.

**Not tried (left at defaults on purpose, to keep the project simple):** more than one epoch, a different optimizer, weight decay, a different learning-rate schedule. See section 10.

### 6.2 Step C: final training on 30,000 rows (`notebooks/06_three_models_30k.ipynb`)

**Kaggle notebook:** [`06_three_models_30k`](https://www.kaggle.com/code/naumisharanyatirth/hindi-ner-06-train-3-models-on-30k). **Saved on Hugging Face (the final models):** [`full30k-qwen3-1.7b-lr0.0005`](https://huggingface.co/ntirth005/full30k-qwen3-1.7b-lr0.0005), [`full30k-gemma-3-1b-it-lr0.0005`](https://huggingface.co/ntirth005/full30k-gemma-3-1b-it-lr0.0005), [`full30k-smollm2-1.7b-instruct-lr0.0005`](https://huggingface.co/ntirth005/full30k-smollm2-1.7b-instruct-lr0.0005).

Same three models, `train_rules_30k`, lr 5e-4, one epoch (about 1,875 steps). Scored on the same 300 validation sentences before and after training:

| Model | F1 before training | F1 after training | Invalid JSON after | Train time |
|---|---|---|---|---|
| Qwen3-1.7B | 0.280 | 0.701 | 1.0% | 184 min |
| Gemma-3-1b-it | 0.000 | 0.705 | 0.3% | 230 min |
| SmolLM2-1.7B | 0.138 | 0.650 | 1.7% | 190 min |

*Source: `results/raw/<run>.metrics.json` (Hugging Face, downloaded by `tools/fetch_raw.py`), the three `full30k-*` runs (`base` = score before training, `val_f1_strict` = after, `train_seconds`).*

On 300 sentences Qwen and Gemma looked tied (0.701 vs 0.705). That turned out to be noise, which is why a larger validation was run (6.3).

**More data helped, most for the weakest model** (same 300 sentences, 5K → 30K rows):

![F1 after 5,000 and 30,000 training rows](results/figures/fig5_more_data.svg)

*Source: `results/raw/<run>.metrics.json` (Hugging Face, downloaded by `tools/fetch_raw.py`), the `pilot-*-lr0.0005` and `full30k-*` runs.*

| Model | 5,000 rows | 30,000 rows | Gain |
|---|---|---|---|
| Qwen3-1.7B | 0.676 | 0.701 | +0.025 |
| Gemma-3-1b-it | 0.649 | 0.705 | +0.056 |
| SmolLM2-1.7B | 0.544 | 0.650 | +0.106 |

**Loss curves** (from `metrics.json` of each run, saved in `results/raw/`; numbers in `results/loss_curves.csv`). Loss is the model's error on the answer tokens; lower is better. Validation loss was measured on 500 validation rows every 200 steps.

![Validation loss during the 30,000-row runs](results/figures/fig8_loss_curves.svg)

*Source: `train_loss` and `eval_loss` lists in the three `full30k-*` `metrics.json` files, exported to `results/loss_curves.csv`.*

| Step | Qwen3-1.7B | Gemma-3-1b-it | SmolLM2-1.7B |
|---|---|---|---|
| 200 (first check) | 0.0751 | 0.1711 | 0.0850 |
| 600 | 0.0697 | 0.1509 | 0.0717 |
| 1000 | 0.0595 | 0.1283 | 0.0682 |
| 1400 | 0.0543 | 0.1134 | 0.0605 |
| 1800 | 0.0526 | 0.1065 | 0.0586 |
| 1875 (end) | **0.0526** | **0.1064** | **0.0586** |
| Final as % of first check | 70% | 62% | 69% |
| Training loss, first 20 logged steps → last 20 | 0.098 → 0.048 | 0.211 → 0.094 | 0.107 → 0.051 |

Reading, with its limits:
- **Never overfit.** Validation loss fell at every check for all three models, and the best checkpoint was the **last one** (step 1,875) in every run. Within one epoch there was no sign the models memorised the training rows.
- **The curve flattens at the end, but that does not prove it converged.** Between step 1,600 and the end, validation loss moved by only 0.0005 (Qwen), 0.0008 (Gemma) and 0.0006 (SmolLM2). Part of this is by design: the cosine schedule reduces the learning rate to near zero at the end, so any run flattens there. Earlier the curve was still dropping clearly (for example Qwen 0.0595 at step 1,000 to 0.0531 at step 1,600).
- **So the honest conclusion:** one epoch did not overfit, and a longer run with a restarted schedule could still gain something, but this data cannot say how much. That is why "more epochs or more rows" is listed as untested in section 10.
- **Loss levels are not comparable between models** (different tokenizers split the same text into different numbers of pieces), so Gemma's higher loss does not mean it is worse; compare the shape, not the height.
- **Trainable LoRA parameters:** Qwen3-1.7B 17,432,576 (1.00% of the model), Gemma-3-1b 13,045,760 (1.29%), SmolLM2-1.7B 18,087,936 (1.05%).

### 6.3 Step D1: larger validation (`notebooks/07_evaluate.ipynb`)

**Kaggle notebook:** [`07_evaluate`](https://www.kaggle.com/code/naumisharanyatirth/hindi-ner-07-larger-validation-and-test). It loads the three `full30k-*` adapters from Hugging Face.

To separate close models, all three were scored on **2,000 fresh validation sentences** (random seed 4321; none of the 800 rows used for the pilot, loss checks or the 300-sentence F1). Using more than 2,000 was considered; 2,000 gave intervals about ±0.015 wide, enough to separate these models (all paired differences excluded zero), and kept the run short on a limited Kaggle quota. Scoring all 13,088 clean validation rows was not done.

### 6.4 Step D2: test and untrained baselines (`notebooks/07` and `notebooks/08`)

**Kaggle notebooks:** [`07_evaluate`](https://www.kaggle.com/code/naumisharanyatirth/hindi-ner-07-larger-validation-and-test) and [`08_baseline_vs_tuned`](https://www.kaggle.com/code/naumisharanyatirth/hindi-ner-08-untrained-vs-fine-tuned). Notebook 08 loads the untrained base models and the `full30k-*` adapters from Hugging Face.

All three fine-tuned models were scored **once** on the 864 test sentences with entities (3 empty rows answered by rule). Notebook 08 also scored the **untrained** models on the same test rows with the same prompt, once with no examples and once with the 6 hand-written examples, to measure what fine-tuning added. The tuned rows in 08 reproduced notebook 07 exactly, a check that scoring is deterministic.

---

## 7. How results are scored

Code: `src/hindi_ner.py`, `src/eval_adapter.py`; tests: `tests/test_scorer.py`.

- **Exact match.** A predicted entity is correct only if its text (after Unicode NFC and whitespace normalisation) **and** its type equal a gold entity. Partial overlaps count as wrong.
- **Per sentence, as a multiset.** If a name appears twice, it must be predicted twice.
- **Invalid JSON = empty prediction.** The answer is parsed strictly; a broken answer finds nothing.
- **Micro precision, recall, F1** over all entities in the split (precision = share of predictions that are right; recall = share of gold entities found; F1 = their harmonic mean).
- **95% intervals** come from bootstrapping over sentences (resampling the sentence list 2,000 times). **Differences between two systems** use a paired bootstrap on the same sentences, which is tighter than comparing two separate intervals.
- **Test-set discipline (a rule set by the project owner).** The test set was never used to pick a model, a setting or a checkpoint, and each system was scored once on it. Choosing used validation only; test numbers are reported.

---

## 8. Results in detail

### 8.1 Validation vs test, with intervals

| Model | Validation (2,000 sentences) | Test (864 sentences) |
|---|---|---|
| Qwen3-1.7B | **0.740** (0.724–0.755) | **0.799** (0.775–0.821) |
| Gemma-3-1b-it | 0.718 (0.702–0.733) | 0.770 (0.746–0.792) |
| SmolLM2-1.7B | 0.684 (0.667–0.701) | 0.737 (0.711–0.763) |

![Validation vs test F1 with 95% intervals](results/figures/fig2_validation_vs_test.svg)

*Source: `results/raw/kaggle_nb07/runs/eval/*.validation.json` and `*.test.json` (Kaggle output of notebook 07). Paired differences: `results/paired_differences.csv`, recomputed from the per-sentence counts in the same files.*

**Paired differences** (first minus second, 95% interval; an interval that excludes 0 means a real difference):

| Comparison | Validation | Test |
|---|---|---|
| Gemma − Qwen | −0.022 (−0.035, −0.009) | −0.029 (−0.049, −0.007) |
| SmolLM2 − Qwen | −0.056 (−0.066, −0.045) | −0.061 (−0.082, −0.041) |
| SmolLM2 − Gemma | −0.033 (−0.048, −0.019) | −0.032 (−0.061, −0.005) |

Every interval excludes zero, on both sets. Qwen > Gemma > SmolLM2 is a real ordering for this setup.

### 8.2 By entity type

| Model | PER (test) | ORG (test) | LOC (test) | PER (val) | ORG (val) | LOC (val) |
|---|---|---|---|---|---|---|
| Qwen3-1.7B | 0.820 | 0.744 | 0.820 | 0.790 | 0.633 | 0.796 |
| Gemma-3-1b-it | 0.814 | 0.680 | 0.793 | 0.764 | 0.594 | 0.791 |
| SmolLM2-1.7B | 0.779 | 0.657 | 0.757 | 0.726 | 0.572 | 0.753 |

![F1 by entity type on the test set](results/figures/fig3_f1_by_type.svg)

*Source: `results/raw/kaggle_nb07/runs/eval/*.validation.json` and `*.test.json` (Kaggle output of notebook 07).*

Organisations are hardest everywhere. Typical causes (not yet checked in an error analysis): organisation names are long and ambiguous, and the same word can be a place or an organisation.

### 8.3 Untrained vs fine-tuned (test, 864 sentences)

| Model | No examples | 6 examples | Fine-tuned |
|---|---|---|---|
| Qwen3-1.7B | 0.359 (0.326–0.394) | 0.534 (0.506–0.564) | **0.799** (0.775–0.821) |
| Gemma-3-1b-it | 0.000 | 0.411 (0.381–0.440) | **0.770** (0.746–0.792) |
| SmolLM2-1.7B | 0.126 (0.107–0.146) | 0.210 (0.187–0.232) | **0.737** (0.711–0.763) |

**Gain from fine-tuning** (fine-tuned minus untrained, paired 95% interval):

| Model | vs no examples | vs 6 examples |
|---|---|---|
| Qwen3-1.7B | +0.440 (+0.403, +0.476) | +0.264 (+0.237, +0.293) |
| Gemma-3-1b-it | +0.770 (+0.746, +0.792) | +0.358 (+0.328, +0.390) |
| SmolLM2-1.7B | +0.611 (+0.581, +0.640) | +0.527 (+0.499, +0.557) |

*Source: `results/raw/kaggle_nb08/runs/eval_base/*.test.json` (Kaggle output of notebook 08); gains in `results/paired_differences.csv`.*

### 8.4 Invalid JSON

Share of test answers that were not valid JSON (counted as "found nothing"):

| Model | No examples | 6 examples | Fine-tuned |
|---|---|---|---|
| Qwen3-1.7B | 17.9% | 9.5% | 0.2% |
| Gemma-3-1b-it | 99.9% | 33.6% | 1.9% |
| SmolLM2-1.7B | 41.6% | 35.2% | 0.7% |

![Invalid JSON share before and after fine-tuning](results/figures/fig4_invalid_answers.svg)

*Source: `results/raw/kaggle_nb08/runs/eval_base/*.test.json` (Kaggle output of notebook 08) (`invalid_rate`).*

Part of the F1 gain is simply learning the output format; the rest is learning the task. Separating the two (for example by scoring only valid answers) was not done.

### 8.5 Speed and cost

| Model | Test F1 | Seconds per sentence (T4) | Training time (30K rows) |
|---|---|---|---|
| Qwen3-1.7B | 0.799 | 0.67 | 184 min |
| Gemma-3-1b-it | 0.770 | 0.45 | 230 min |
| SmolLM2-1.7B | 0.737 | 0.60 | 190 min |

![Test F1 against seconds per sentence](results/figures/fig6_speed_vs_accuracy.svg)

*Source: seconds per sentence from `results/raw/kaggle_nb08/runs/eval_base/*.test.json` (Kaggle output of notebook 08); training minutes from the `full30k-*` `metrics.json` files.*

Gemma answers fastest but trains slowest (fp32). Speeds are from one Kaggle run and will differ on other hardware.

> All numbers above are collected in `results/all_results.csv`; the figures are built from it by `tools/make_graphs.py` and `tools/export_figures.js`. An interactive version (hover for exact values) is `results/graphs.html`.

---

## 9. Choosing the final model

**Rule written down before the 2,000-sentence run:** choose Gemma-3-1b unless Qwen3-1.7B leads by **more than 0.03** F1 on validation. The 0.03 margin was set when the 300-sentence result looked like a tie (Qwen 0.701 vs Gemma 0.705), as a bar Qwen had to clear. Gemma was the default because it starts weakest at the task (0.000 untrained, almost never valid JSON), so it shows most clearly how much fine-tuning adds (project owner's stated preference).

**Outcome:** the validation lead is **0.022**. Taken literally, the rule says **Gemma**.

**Why Qwen is still recommended:** the paired interval on that lead is 0.009–0.035, so Qwen is clearly ahead (not a tie); the test set ranks the two the same way (+0.029, interval 0.007–0.049); and Qwen also leads on every entity type. The 0.03 threshold was a judgement call made before seeing a tight interval.

**Final model: `TO FILL`** (Qwen3-1.7B recommended). If Qwen is chosen, the write-up should state plainly that this departs from the pre-written rule, and why.

**Deliverable:** the chosen model's test predictions, `<run>.test.predictions.jsonl` (867 lines in original order). All three are already downloaded in `results/raw/kaggle_nb07/runs/eval/` (the same answers are in `kaggle_nb08/runs/eval_base/<model>.tuned.test.predictions.jsonl`); after the choice, the chosen one is copied to the repo root as `predictions.jsonl`.

---

## 10. Limitations and honest caveats

- **One run per model.** No second seed, so run-to-run variation is unmeasured. The intervals cover sentence sampling, not training randomness.
- **One epoch on 30,000 of 905,244 rows (3.3%).** More data and more epochs probably help. The 5K → 30K gains (section 6.2) suggest the models were still improving; the loss curves (section 6.2) show no overfitting and a flattening end of the curve (partly caused by the learning rate falling to zero), so they cannot say how much more training would add.
- **Optimizer and schedule left at defaults.** Epochs, optimizer, weight decay and scheduler were not searched. They should have been put to the project owner as explicit decisions; this is acknowledged.
- **Coarse search.** Learning rate was tried at four values; other settings once each on 300 sentences (noise about ±0.03).
- **Noisy validation labels.** Validation answers are machine-made, so absolute validation scores understate quality and cannot be compared with test scores.
- **Small test set.** 864 sentences, 1,929 entities; intervals are about ±0.023.
- **Rule thresholds saw test statistics** (section 3 disclosure), though never test sentences.
- **Few-shot baseline uses 6 hand-written examples**, one fixed choice; another choice could move the untrained scores.
- **No error analysis yet** (Stage 6): which ORG errors are boundary errors vs type errors is not examined.
- **Planned but not run:** data ablation (rules vs none vs loss-filtered), second seed, continued training of the winner on more rows.

---

## 11. How to reproduce

Run on Kaggle (T4 × 2). Notebooks are generated by `tools/make_train_nbs.py` and `tools/make_bakeoff_nb.py` and contain the `src/` code inside them, so each one is self-contained.

| Order | Notebook | What it does | Approx. time |
|---|---|---|---|
| 1 | `notebooks/01_model_bakeoff.ipynb` | 7-model bake-off, 300 validation rows | 30.5 min for all seven (two T4 GPUs, two models at a time) |
| 2 | data prep: `python3 src/data_prep.py` (then `src/publish_dataset.py` to upload) | build leak-free splits | about 40 s locally |
| 3 | `notebooks/03_pilot.ipynb` | learning-rate grid, then rank / batch / dropout, on 5K rows | about 7.5 h for the first learning-rate grid |
| 4 | `notebooks/06_three_models_30k.ipynb` | train 3 models on 30K rows; `RUN_PREFIX = "full30k"` | 184–230 min each, run in parallel on 2 GPUs |
| 5 | `notebooks/07_evaluate.ipynb` | 2,000-sentence validation and test for all three | 49.0 min (6 scorings, two at a time on two T4 GPUs) |
| 6 | `notebooks/08_baseline_vs_tuned.ipynb` | untrained (no examples, 6 examples) vs fine-tuned on test | about 60 min |

Notes:
- Adapters are pushed to private Hugging Face repos `ntirth005/<run_name>` by default; `RUN_PREFIX` changes the names.
- The setup cell uninstalls `torchao` if present (Kaggle's version 0.10 breaks PEFT ≥ 0.19).
- Notebooks `notebooks/archive/04_*` and `05_*` belong to an older plan (stages 4 and 5 in section 14) and are kept for reference only.
- Local checks: `python3 tests/test_scorer.py && python3 tests/test_rules.py` (each prints PASSED).
- Install the packages: `pip install -e ".[all]"` (or `".[data]"` or `".[train]"` for one group; the base install is enough to rebuild the tables and figures). Dependencies are declared in `pyproject.toml`.
- **Rebuild every table and figure from the raw outputs** (no number is typed in by hand):
  1. `python3 tools/fetch_raw.py` downloads the `metrics.json` of all 24 runs from Hugging Face (public repos) and checks the Kaggle files. From Kaggle only the small scored files are needed, not the adapters or checkpoints: download `runs/eval/` of notebook 07 into `results/raw/kaggle_nb07/` and `runs/eval_base/` of notebook 08 into `results/raw/kaggle_nb08/` by hand (the script lists any missing file). Everything goes to `results/raw/`, which is git-ignored.
  2. `python3 tools/make_results_csv.py` builds `results/all_results.csv`, `results/paired_differences.csv` and `results/loss_curves.csv`. Confidence intervals and paired differences are recomputed from the per-sentence counts with the same code the notebooks used. It writes nothing unless every source file is present.
  3. `python3 tools/make_graphs.py && node tools/export_figures.js` builds `results/graphs.html` and `results/figures/*.svg`.

### Where each file comes from

| File or folder | Where it comes from | Used for |
|---|---|---|
| `data/processed/*.jsonl`, `stats.json` | generated locally from the raw archive by `src/data_prep.py` | training and validation data (section 3) |
| `results/stage1_data_analysis.txt` | generated by `src/data_analysis.py` | section 3 |
| `results/bakeoff_result.csv` | Kaggle, notebook 01 summary table, kept in the repo | section 4, Appendix A, bake-off rows of `all_results.csv` |
| `results/pilot_summary.csv` | Kaggle, notebook 03 output, kept in the repo | section 6.1 (cross-check of the Hugging Face numbers) |
| `results/raw/<run>.metrics.json` (24 files) | **downloaded** from Hugging Face by `tools/fetch_raw.py` | sections 5, 6.1, 6.2; figures 5, 7, 8 |
| `results/raw/kaggle_nb07/runs/eval/*.validation.json`, `*.test.json` | **downloaded** from the Kaggle output of notebook 07 | sections 8.1, 8.2, 9; figures 2, 3 |
| `results/raw/kaggle_nb08/runs/eval_base/*.test.json` | **downloaded** from the Kaggle output of notebook 08 | sections 8.3 to 8.5; figures 1, 4, 6 |
| `*.test.predictions.jsonl` (in both Kaggle folders) | **downloaded**, same outputs | the hand-in predictions file |
| `results/raw/kaggle_nb0*/*.log` | **downloaded**, notebook logs | run times in the table above |
| `results/all_results.csv`, `paired_differences.csv`, `loss_curves.csv` | **generated** by `tools/make_results_csv.py` from the files above | every table and figure |
| `results/graphs.html`, `results/figures/*.svg` | **generated** by `tools/make_graphs.py` and `tools/export_figures.js` | the figures in this README |

Only the small scored files are needed from Kaggle (about 12 MB), never the adapters or checkpoints in the same output. With the Kaggle command-line tool logged in, `kaggle kernels output naumisharanyatirth/<notebook name> -p results/raw/kaggle_nb07 --file-pattern '\.(validation|test)\.json$|\.predictions\.jsonl$'` fetches exactly those files (the same with the notebook 08 name and `kaggle_nb08`); otherwise download them by hand from the notebook's Output tab. Nothing is needed from notebooks 03 and 06 beyond the Hugging Face files, because each `metrics.json` already holds their scores and loss curves.

---

## 12. Repository layout

- `src/hindi_ner.py` — shared prompt builder, chat-template settings, BIO-to-JSON conversion, strict/lenient parser, micro-F1 scorer, batched greedy generation, bootstrap CIs.
- `src/data_analysis.py` — Stage 1 audit of the raw archive.
- `src/data_rules.py` — heuristic `DROP` and `FIX` rules for projected label noise.
- `src/data_prep.py` — builds leak-free, deduplicated JSONL splits under `data/processed/`.
- `src/publish_dataset.py` — writes `data/processed/README.md` and uploads the splits to the Hugging Face Hub.
- `src/bakeoff.py` — zero-shot and few-shot evaluation for one base model.
- `src/train_lora.py` — single-GPU LoRA training, validation scoring, small-loss filtering.
- `src/eval_adapter.py` — larger-validation and test scoring of an adapter or an untrained model; bootstrap and paired bootstrap.
- `src/gpu_pool.py`, `src/run_job.py` — local multi-GPU job queue (one job per GPU, so batches are not silently doubled).
- `tools/make_bakeoff_nb.py`, `tools/make_train_nbs.py` — generate the self-contained Kaggle notebooks.
- `tools/fetch_raw.py`, `tools/make_results_csv.py`, `tools/make_graphs.py`, `tools/export_figures.js` — download the raw run outputs, merge all scores into `results/all_results.csv` (plus paired differences and loss curves) and draw the figures.
- `pyproject.toml` — project metadata, dependencies (base, `data`, `train`).
- `results/` — `all_results.csv`, `pilot_summary.csv` (the 12 learning-rate runs), `paired_differences.csv`, `loss_curves.csv`, `raw/` (downloaded run outputs, git-ignored), `graphs.html` (interactive), `figures/*.svg` (used in this README), `bakeoff_result.csv`, `stage1_data_analysis.txt`.
- `docs/LAB_NOTEBOOK.md` — dated decisions, predictions and results as they happened; `docs/RESEARCH_BRIEF.md` — the original plan.
- `tests/test_rules.py`, `tests/test_scorer.py` — unit tests for the noise rules, JSON parser and scorer.

---

## 13. Reference points

| Reference | F1 on this test set | Note |
|---|---|---|
| IndicNER encoder (published) | about 83 | trained on about 1M rows, full data |
| Annotator agreement | about 94 | rough ceiling |
| **This project, best (Qwen3-1.7B)** | **79.9** | 30,000 rows, 1 epoch, generative JSON |

The comparison is indicative only: different model type, different training amount, and the exact-match scoring details may differ.

---

## 14. Project status

| Stage | Description | Status | Key files |
|---|---|---|---|
| **0** | Hardware checks, `<2B` eligibility, precision policy | Done | `docs/LAB_NOTEBOOK.md`, `docs/RESEARCH_BRIEF.md` |
| **1** | Raw zip check, leakage audit, noise rules | Done | `src/data_analysis.py`, `src/data_rules.py`, `results/stage1_data_analysis.txt` |
| **2** | 7-model bake-off | Done | `src/bakeoff.py`, `notebooks/01_model_bakeoff.ipynb`, `results/bakeoff_result.csv` |
| **2b** | Leak-free JSONL splits built; training pipeline smoke-tested | Done | `src/data_prep.py`, `data/processed/stats.json` |
| **3** | LoRA pilot on 5K rows (learning rate, rank, batch, dropout) | Done | `notebooks/03_pilot.ipynb`, `src/train_lora.py` |
| **3b** | 30K training of 3 models; 2,000-sentence validation; test scoring | Done: Qwen3-1.7B 0.799, Gemma 0.770, SmolLM2 0.737 | `notebooks/06_*`, `notebooks/07_*`, `src/eval_adapter.py` |
| **3c** | Untrained vs fine-tuned on test | Done | `notebooks/08_baseline_vs_tuned.ipynb` |
| **4** | Data ablation (rules vs none vs loss-filtered) | Not run | `notebooks/archive/05_ablation.ipynb` |
| **5** | Second seed for the winner | Not run | `notebooks/archive/04_train_main.ipynb` |
| **6** | Error analysis | Test scores done; error analysis not done | `docs/LAB_NOTEBOOK.md` |

---

## Appendix A: Model bake-off in full

The Stage 2 bake-off (`notebooks/01_model_bakeoff.ipynb`, `src/bakeoff.py`) evaluates 7 `<2B`-parameter base models on a fixed, leak-free sample of **`300` validation sentences** (`N_EVAL = 300`, `SEED = 0`, excluding any sentence present in `test` and deduplicated). Every model runs under the exact same prompt, few-shot demonstrations, tokenization pipeline, and strict exact-match scorer.

### A.1 Exact system prompt (`src/hindi_ner.py`)

```text
You are a named entity recognition system for Hindi. Find every person (PER), organisation (ORG) and location (LOC) in the sentence. Copy each entity's text exactly as it appears in the sentence, with the same spacing. Reply with only a JSON object of the form {"entities": [{"text": "...", "type": "PER|ORG|LOC"}]} and nothing else. If the sentence has no entities reply {"entities": []}.
```

### A.2 Exact few-shot Demonstrations (`HAND_SHOTS`, `SHOT_MODE = "hand"`)

Every model is evaluated in both `"zero"` (0-shot) and `"few"` (6-shot) modes via `hindi_ner.build_messages(sentence, shots)`. Originally, `pick_shots()` sampled 5 examples from the training split, but machine-projected training rows proved too noisy (e.g., a city tagged `ORG`, repeated `PER`), so 6 hand-written clean Hindi examples mirroring the dataset's space-separated punctuation style are prepended as alternating `user` and `assistant` turns:

1. **User:**
   ```text
   प्रधानमंत्री नरेंद्र मोदी ने सोमवार को दिल्ली में नई योजना की घोषणा की ।
   ```
   **Assistant:**
   ```json
   {"entities": [{"text": "नरेंद्र मोदी", "type": "PER"}, {"text": "दिल्ली", "type": "LOC"}]}
   ```

2. **User:**
   ```text
   टाटा मोटर्स ने पुणे में अपना नया संयंत्र शुरू किया ।
   ```
   **Assistant:**
   ```json
   {"entities": [{"text": "टाटा मोटर्स", "type": "ORG"}, {"text": "पुणे", "type": "LOC"}]}
   ```

3. **User:**
   ```text
   इस बार बारिश के कारण फसल को काफी नुकसान हुआ है ।
   ```
   **Assistant:**
   ```json
   {"entities": []}
   ```

4. **User:**
   ```text
   रिज़र्व बैंक ऑफ इंडिया की रिपोर्ट के अनुसार महंगाई दर घटी है ।
   ```
   **Assistant:**
   ```json
   {"entities": [{"text": "रिज़र्व बैंक ऑफ इंडिया", "type": "ORG"}]}
   ```

5. **User:**
   ```text
   यह ट्रेन जयपुर से अहमदाबाद तक जाती है ।
   ```
   **Assistant:**
   ```json
   {"entities": [{"text": "जयपुर", "type": "LOC"}, {"text": "अहमदाबाद", "type": "LOC"}]}
   ```

6. **User:**
   ```text
   सचिन तेंदुलकर का जन्म मुंबई में हुआ था ।
   ```
   **Assistant:**
   ```json
   {"entities": [{"text": "सचिन तेंदुलकर", "type": "PER"}, {"text": "मुंबई", "type": "LOC"}]}
   ```

### A.3 Shared tokenization & Chat-Template State (Identical Across All Models)

Although each model brings its own pretrained `AutoTokenizer` vocabulary, the **entire tokenization and formatting pipeline** in `src/hindi_ner.py` (`load_model`, `generate_batch`, `token_stats`) is identical for every model:

- **Input sentence representation:** Pre-tokenized dataset word lists are joined by single spaces (`" ".join(tokens)`), keeping punctuation separated by spaces.
- **Pad token fallback:** `if tok.pad_token is None: tok.pad_token = tok.eos_token` (required for models such as Llama 3.2 that omit a default pad token).
- **Padding side:** `tok.padding_side = "left"` is set in `load_model()` and explicitly re-enforced inside `generate_batch()` (decoder-only batched generation requires left padding, whereas `Collator` right-pads during LoRA training).
- **Chat template rendering (`CHAT_KW`):** Prompts are formatted as strings via:
  ```python
  tok.apply_chat_template(
      msgs,
      tokenize=False,
      add_generation_prompt=True,
      enable_thinking=False,
      date_string="26 Jul 2024",
  )
  ```
  - `enable_thinking=False` prevents Qwen3 models from generating `<think>` reasoning blocks before the JSON.
  - `date_string="26 Jul 2024"` pins the system-prompt date that Llama 3.2's chat template otherwise injects dynamically from the current date.
  - Tokenizers whose chat templates do not use a keyword ignore it.
- **Batch tokenization without duplicate special tokens:** Prompts are sorted by character length to minimize padding overhead and encoded with:
  ```python
  tok(batch_texts, return_tensors="pt", padding=True, add_special_tokens=False)
  ```
  `add_special_tokens=False` avoids duplicating BOS/control tokens already inserted by `apply_chat_template`.
- **Decoding & generation:** Batched greedy decoding (`do_sample=False`, `max_new_tokens=384`, `batch_size=16` with automatic halving on CUDA OOM), slicing off `enc["input_ids"].shape[1]` prefix tokens and decoding with `skip_special_tokens=True`.
- **Tokenizer cost measurement (`token_stats`):** Computes `tok_per_sent` and `tok_per_word` on the raw evaluation sentences using `tok(s, add_special_tokens=False)["input_ids"]`.

### A.4 Bake-off results (`results/bakeoff_result.csv`)

Scored with strict exact match on `(NFC + whitespace-normalized text, type)` using per-sentence multiset matching; invalid JSON counts as an empty prediction (`[]`).

| Model | Params (Unique) | Dtype | Tok/word | Zero F1 | Few F1 | Few PER / ORG / LOC | Invalid % | s/sent | Peak GB |
|---|---|---|---|---|---|---|---|---|---|
| `Qwen/Qwen3-1.7B` | 1.72B | float16 | 4.51 | 0.276 | **0.507** | 0.605 / 0.436 / 0.486 | 10.3% | 0.90 | 5.9 |
| `google/gemma-3-1b-it` | 1.00B | float32 | **1.28** | 0.000 | 0.391 | 0.476 / 0.343 / 0.351 | 32.0% | 0.51 | 5.2 |
| `Qwen/Qwen3-0.6B` | 0.60B | float16 | 4.51 | 0.066 | 0.388 | 0.397 / 0.298 / 0.442 | 8.3% | 0.84 | 3.6 |
| `meta-llama/Llama-3.2-1B-Instruct` | 1.24B | float16 | 2.61 | 0.155 | 0.383 | 0.514 / 0.316 / 0.335 | 10.3% | **0.45** | 3.6 |
| `Qwen/Qwen2.5-1.5B-Instruct` | 1.54B | float16 | 4.51 | 0.195 | 0.378 | 0.450 / 0.327 / 0.360 | 6.7% | 0.81 | 4.5 |
| `HuggingFaceTB/SmolLM2-1.7B-Instruct` | 1.71B | float16 | 5.34 | 0.152 | 0.228 | 0.245 / 0.175 / 0.288 | 30.3% | 1.41 | 8.0 |
| `LiquidAI/LFM2-1.2B` | 1.17B | float16 | 6.05 | 0.008 | 0.052 | 0.048 / 0.056 / 0.052 | 76.0% | 0.74 | 3.9 |

**Key bake-off findings:**
- `Qwen3-1.7B` leads by `~0.12` F1 (its `2.03B` Hub parameter figure double-counts tied input/output embeddings; unique weights are `1.72B`).
- Tokenizer efficiency did not predict base F1: `gemma-3-1b-it` had by far the cheapest Hindi tokenizer (`1.28` tokens/word) but suffered `32.0%` invalid JSON (`0.000` zero-shot), which fine-tuning directly addresses (note: Gemma 3 runs in `fp32` due to `fp16` overflow on T4/P100).
- `ORG` was the hardest entity type across all models.

---

## Appendix B: Plain-word glossary

| Term | Meaning |
|---|---|
| **NER** | Named entity recognition: finding names of people, organisations and places in text. |
| **PER / ORG / LOC** | Person, organisation, location. |
| **F1** | One score from 0 to 1 combining precision and recall. 1 = perfect. |
| **Strict / exact match** | A prediction is right only if text and type are both identical to the gold answer. |
| **Zero-shot / few-shot** | Asking an untrained model with only the instruction / with a few worked examples in the prompt. |
| **Fine-tuning** | Training a model further on task examples so it does the task by default. |
| **LoRA** | Fine-tuning that trains only small added matrices and freezes the original model. |
| **Rank (r), alpha** | Size of the LoRA matrices, and a multiplier on their effect (strength = alpha / r). |
| **Dropout** | Randomly switching off some values during training to reduce memorising. |
| **Epoch** | One full pass over the training rows. |
| **Batch / accumulation** | Rows processed per update; accumulation adds up several small batches before one update. |
| **Learning rate** | How big each update step is. Too high is unstable, too low is slow. |
| **Loss** | The training error number; lower is better. Validation loss is the same on rows not trained on. |
| **Loss mask** | Telling training to ignore the prompt and learn only from the answer tokens. |
| **Checkpoint** | A saved copy of the adapter during training; the best by validation loss is kept. |
| **Validation set** | Rows used to compare and choose settings. |
| **Test set** | Rows used only once at the end to report the final score. |
| **Leakage** | The same sentence appearing in both training and test, which inflates scores. |
| **Bootstrap interval (95% CI)** | Range obtained by re-sampling sentences many times; wider means less certain. |
| **Paired bootstrap** | Same re-sampling applied to two systems on the same sentences, to test their difference. |
| **Invalid JSON** | An answer that cannot be parsed in the required shape; scored as "found nothing". |
| **fp16 / fp32** | Half- and full-precision numbers. fp16 is faster but Gemma 3 overflows in it. |
| **Token** | A piece of text the model reads; Hindi can take many tokens per word depending on the tokenizer. |
