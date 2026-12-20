# Hindi NER (`naamapadam`) with `<2B` Language Models

**Resume:** [Link](https://drive.google.com/file/d/13LK0S7fdBnV5NcWJdVg15TmpNG-sFbqg/view?usp=drive_link)

Generative Hindi Named Entity Recognition (people `PER`, organisations `ORG`, places `LOC`) framed as strict JSON extraction, on [`ai4bharat/naamapadam`](https://huggingface.co/datasets/ai4bharat/naamapadam) (`hi`), using LoRA fine-tuning of open-weight models under 2 billion parameters.

The model reads one Hindi sentence and must answer only with JSON:

```json
{"entities": [{"text": "नरेंद्र मोदी", "type": "PER"}, {"text": "दिल्ली", "type": "LOC"}]}
```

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
10. [What did not work](#10-what-did-not-work)
11. [Limitations and honest caveats](#11-limitations-and-honest-caveats)
12. [Next week, or with a bigger GPU](#12-next-week-or-with-a-bigger-gpu)
13. [How to reproduce](#13-how-to-reproduce)
14. [Resources cited](#14-resources-cited)

---

## 1. Summary and headline result

Three small models (Qwen3-1.7B, Gemma-3-1b-it, SmolLM2-1.7B-Instruct) were fine-tuned with LoRA on **30,000** cleaned Hindi training sentences (1 epoch). The table is from the first training run (seed 0); Qwen and Gemma were later retrained with a second seed (below). Each was then scored on a **held-out test set** of 864 sentences with human-corrected labels. **A name counts as correct only if its text and its type both match exactly (strict F1).**

| Model | No training, no examples | No training, 6 examples | **Fine-tuned** | Gain over 6 examples |
|---|---|---|---|---|
| **Qwen3-1.7B** | 0.359 | 0.534 | **0.799** (0.775–0.821) | +0.264 |
| Gemma-3-1b-it | 0.000 | 0.411 | **0.770** (0.746–0.792) | +0.358 |
| SmolLM2-1.7B | 0.126 | 0.210 | **0.737** (0.711–0.763) | +0.527 |

*(Test set, strict F1, 95% interval in brackets. Gains are from the paired bootstrap in notebook 08.)*

![Untrained vs fine-tuned F1 on the test set](results/figures/fig1_untrained_vs_finetuned.svg)

*Source: `results/raw/kaggle_nb08/runs/eval_base/*.test.json` (Kaggle output of notebook 08); intervals and gains recomputed by `tools/make_results_csv.py` (`results/all_results.csv`, `results/paired_differences.csv`).*

- **Fine-tuning is what makes these models usable.** Untrained, they often do not even return valid JSON (Gemma: 99.9% of answers invalid with no examples). After training, 0.2–1.9% are invalid.
- **Qwen3-1.7B is best on every check:** validation (2,000 sentences) 0.740 vs Gemma 0.718 vs SmolLM2 0.684; test 0.799 vs 0.770 vs 0.737.
- **A second training seed gave nearly the same scores** (Qwen and Gemma only): test F1 0.795 and 0.773. Qwen stayed ahead, but by less: the seed-1 test interval for Gemma minus Qwen just includes zero (section 8.1).
- **Organisations (`ORG`) are the hardest type** for every model (see section 8).
- **Final model: Qwen3-1.7B** (test F1 0.799). This departs from the rule written before the run, which taken literally says Gemma; section 9 gives the reasons.
- For scale: the published IndicNER encoder reaches about 83 F1 on this test set when trained on about 1 million rows, and annotators agree with each other at about 94 F1. These small models used 3% of the training rows.

### 1.1 The project in five steps

| Step | What was done | Training rows | Models | Scored on | Main result | Kaggle notebook | Saved on Hugging Face |
|---|---|---|---|---|---|---|---|
| **A. Bake-off** (section 4) | 7 untrained models, zero-shot and 6-shot | none | 7 | 300 validation | Qwen3-1.7B best untrained (0.507 few-shot) | [`01_model_bakeoff`](https://www.kaggle.com/code/naumisharanyatirth/hindi-ner-01-model-bake-off) | not saved (no training) |
| **B. Pilot / grid search** (section 6.1) | Learning rate (4 values), then rank, batch, dropout | 5,000 | 3 | 300 validation | lr **5e-4** best for all three; other settings within noise | [`03_pilot`](https://www.kaggle.com/code/naumisharanyatirth/hindi-ner-03-lora-pilot-grid-search) | `pilot-*` adapters |
| **C. Final training** (section 6.2) | One run per model at the best settings | 30,000 | 3 | 300 validation | 0.701 / 0.705 / 0.650 (Qwen / Gemma / SmolLM2) | [`06_three_models_30k`](https://www.kaggle.com/code/naumisharanyatirth/hindi-ner-06-train-3-models-on-30k) | `full30k-*` adapters (**the final models**) |
| **D. Evaluation** (sections 6.3–6.4) | Bigger validation, test, untrained baselines | none (scoring only) | 3 | 2,000 validation, 864 test | Test F1 0.799 / 0.770 / 0.737 | [`07_evaluate`](https://www.kaggle.com/code/naumisharanyatirth/hindi-ner-07-larger-validation-and-test), [`08_baseline_vs_tuned`](https://www.kaggle.com/code/naumisharanyatirth/hindi-ner-08-untrained-vs-fine-tuned) | reads the `full30k-*` adapters |
| **E. Second seed** (section 8.1) | Qwen and Gemma retrained with training seed 1, then scored | 30,000 | 2 | 2,000 validation, 864 test | Test F1 0.795 / 0.773 (Qwen / Gemma) | [`09_second_seed`](https://www.kaggle.com/code/naumisharanyatirth/hindi-ner-09-second-seed) | [`seed1-qwen3-1.7b`](https://huggingface.co/ntirth005/seed1-qwen3-1.7b-lr0.0005), [`seed1-gemma-3-1b-it`](https://huggingface.co/ntirth005/seed1-gemma-3-1b-it-lr0.0005) |

### 1.2 Links

All three final adapters and all 21 pilot adapters (12 learning-rate runs, 9 rank / batch / dropout runs) are public on Hugging Face. Each repo holds the LoRA adapter, `metrics.json` and the training checkpoints. (New runs from the notebooks are created private by default, `private=True` in `src/train_lora.py`.)

| What | Link |
|---|---|
| Kaggle: model bake-off (`01_model_bakeoff`) | [Hindi NER 01 - Model bake-off](https://www.kaggle.com/code/naumisharanyatirth/hindi-ner-01-model-bake-off) |
| Kaggle: pilot / grid search (`03_pilot`) | [Hindi NER 03 - LoRA pilot (grid search)](https://www.kaggle.com/code/naumisharanyatirth/hindi-ner-03-lora-pilot-grid-search) |
| Kaggle: 30K training of three models (`06_three_models_30k`) | [Hindi NER 06 - Train 3 models on 30K](https://www.kaggle.com/code/naumisharanyatirth/hindi-ner-06-train-3-models-on-30k) |
| Kaggle: larger validation and test (`07_evaluate`) | [Hindi NER 07 - Larger validation and test](https://www.kaggle.com/code/naumisharanyatirth/hindi-ner-07-larger-validation-and-test) |
| Kaggle: untrained vs fine-tuned (`08_baseline_vs_tuned`) | [Hindi NER 08 - Untrained vs fine-tuned](https://www.kaggle.com/code/naumisharanyatirth/hindi-ner-08-untrained-vs-fine-tuned) |
| Kaggle: second training seed (`09_second_seed`) | [Hindi NER 09 - Second seed](https://www.kaggle.com/code/naumisharanyatirth/hindi-ner-09-second-seed) |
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
| Test | 867 (864 non-empty; 3 rows have no tokens) | Annotated and corrected by humans |

**Dataset card against the data.** The [dataset card](https://huggingface.co/datasets/ai4bharat/naamapadam) lists **437** Hindi test rows; the data has **867** (864 with words, 3 empty). Its train (985,787) and validation (13,460) counts match. The card's own note says its split table is "to be updated". Its usage snippet, `load_dataset('ai4bharat/naamapadam')`, fails on `datasets` 5.x because script loading is no longer supported, so this project reads the raw zip.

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
| − rows dropped by noise rules | −19,201 | `long_span_typed` 17,861; `title_only_PER` 1,377 (37 rows hit both) |
| **Pool `rules`** | **905,244** | cleaned and rule-filtered; training rows come from here |
| `validation_clean` | 13,088 | 13,460 − 359 overlapping test − 13 duplicates |

**Step 3. Noise rules (`src/data_rules.py`).** Because training labels were projected automatically, some are wrong. Cheap rules catch the clearest cases:

- **DROP** the row if an entity is implausibly long for its type (`PER` over 5 words, `ORG` over 8, `LOC` over 7), or if the only "person" is a title such as "श्री".
- **FIX** (keep the row, repair the label): strip an honorific from the front of a name (12,060 rows); set a pronoun or adverb wrongly tagged as an entity back to "not an entity" (2,372 rows).

**Real examples of the label errors** (from the training split):

| Error | Sentence id and wrong label | What happens |
|---|---|---|
| **Name far too long** | `train-840550`: "जम्मू - कश्मीर में विधानसभा होगी जबकि लद्दाख" tagged one `LOC` | row dropped |
| **Title tagged as a person** | `train-46915`: "राष्ट्रपति" (president) tagged `PER` | row dropped |
| **Honorific inside a name** | `train-74261`: "श्री कपिल सिब्बल" tagged `PER` | "श्री" removed |
| **Pronoun tagged as a person** | `train-320113`: "उन्होंने" (they) tagged `PER` | label removed |
| **Not caught by any rule** | `train-205165`: "कौशल विकास केंद्र" (skill development centre) tagged `PER` | stays in training |

**Step 4. Seeded samples** (fixed random seed, so they can be rebuilt exactly):

| File | Rows | Used for |
|---|---|---|
| `train_pilot_5k.jsonl` | 5,000 | Pilot (section 6) |
| `train_rules_30k.jsonl` | 30,000 | Final training of all three models |
| `train_none_30k.jsonl` | 30,000 | Planned ablation: no rules (not run) |
| `train_loss_candidates_40k.jsonl` | 40,000 | Planned ablation: keep lowest-loss rows (not run) |

**Why 30,000 rows.** It is what fits the free GPU budget: one run on 30,000 rows took 3 to 4 hours per model, and three models were compared. Using all 905,244 rows would take about 30 times as long.

**Published data.** The three files that were actually used (`train_pilot_5k`, `train_rules_30k`, `validation_clean`) are on Hugging Face with a dataset card: [`ntirth005/naamapadam-hi-ner`](https://huggingface.co/datasets/ntirth005/naamapadam-hi-ner). The test split is not included. The two ablation files (`train_none_30k`, `train_loss_candidates_40k`) can be rebuilt locally but were not published, because those experiments were not run.

> **Disclosure.** The rule thresholds (length caps, honorific stripping, which rules to reject as over-eager) were partly informed by **aggregate statistics** of the human-labelled test split. No test sentence is used in training, in choosing a checkpoint, or in choosing a model.

---

## 4. Models considered (bake-off)

Seven open models under 2 billion parameters were tried **without any training** on 300 validation sentences: once with only the instruction (zero-shot) and once with 6 hand-written examples (few-shot). Full table, prompt and tokenizer notes are in [`docs/BAKEOFF.md`](docs/BAKEOFF.md).

**The prompt, step by step.**

*Step 1: the instruction* (system prompt), given to every model:

```text
You are a named entity recognition system for Hindi. Find every person (PER), organisation (ORG) and location (LOC) in the sentence. Copy each entity's text exactly as it appears in the sentence, with the same spacing. Reply with only a JSON object of the form {"entities": [{"text": "...", "type": "PER|ORG|LOC"}]} and nothing else. If the sentence has no entities reply {"entities": []}.
```

*Step 2, zero-shot:* the instruction, then the sentence.

*Step 3, few-shot:* the instruction, then these 6 hand-written examples as earlier question and answer turns, then the sentence. Each answer was given as JSON in the required format.

| # | Example sentence | Answer |
|---|---|---|
| 1 | प्रधानमंत्री नरेंद्र मोदी ने सोमवार को दिल्ली में नई योजना की घोषणा की । | नरेंद्र मोदी `PER`, दिल्ली `LOC` |
| 2 | टाटा मोटर्स ने पुणे में अपना नया संयंत्र शुरू किया । | टाटा मोटर्स `ORG`, पुणे `LOC` |
| 3 | इस बार बारिश के कारण फसल को काफी नुकसान हुआ है । | none |
| 4 | रिज़र्व बैंक ऑफ इंडिया की रिपोर्ट के अनुसार महंगाई दर घटी है । | रिज़र्व बैंक ऑफ इंडिया `ORG` |
| 5 | यह ट्रेन जयपुर से अहमदाबाद तक जाती है । | जयपुर `LOC`, अहमदाबाद `LOC` |
| 6 | सचिन तेंदुलकर का जन्म मुंबई में हुआ था । | सचिन तेंदुलकर `PER`, मुंबई `LOC` |

The same instruction was later used for training and for all scoring. The examples were written by hand because examples picked from the training data had wrong labels.

**Results.**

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

**Licences.** All three allow research use: `Qwen/Qwen3-1.7B` (Apache-2.0), `google/gemma-3-1b-it` (Gemma licence; its terms of use apply) and `HuggingFaceTB/SmolLM2-1.7B-Instruct` (Apache-2.0). The final model is `Qwen/Qwen3-1.7B`, with 1.72B unique parameters (the Hub page shows 2.03B because it counts the shared input and output embedding twice).

---

## 5. Method: how the models were trained

Code: `src/train_lora.py`, `src/hindi_ner.py`. Everything ran on Kaggle (2 × T4 GPUs, about 15 GB each; one job per GPU), through notebooks `03`, `06`, `07` and `08` (links in section 1.2).

**LoRA in one paragraph.** The base model's weights stay frozen. Small extra matrices ("adapters") are attached to every linear layer and only those are trained: about **17.4 million** numbers, roughly 1% of Qwen3-1.7B. The result is a small adapter file instead of a whole new model.

| Setting | Value | Meaning |
|---|---|---|
| Method | LoRA (PEFT) | train small adapters, freeze the base |
| Where | `target_modules="all-linear"` (from a paper) | every linear layer in attention and the feed-forward blocks |
| Rank `r` | 16 (our choice; 64 tried in the pilot, no reliable gain) | adapter size (bigger = more capacity) |
| `lora_alpha` | 32 (2 × rank, from a paper) | scales adapter strength (scale = alpha / r = 2) |
| `lora_dropout` | 0.05 (our choice; 0.1 tried in the pilot, no reliable gain) | randomly ignores 5% of adapter inputs while training, to reduce overfitting |
| Epochs | 1 (our choice, GPU budget) | one pass over the 30,000 rows |
| Batch | 4 per step × 4 accumulation = 16 (paper advises small to medium; 8 tried in the pilot, not adopted) | 30,000 / 16 ≈ **1,875 optimizer steps** |
| Learning rate | 5e-4 (picked in the pilot) | step size |
| Schedule | cosine decay, 3% warm-up (our choice) | rises for the first 3% of steps, then falls smoothly |
| `max_len` | 1024 tokens | 512 cut 8–9% of entities for Qwen's tokenizer (see below) |
| Optimizer | AdamW (Hugging Face Trainer default; the fused kernel on torch 2.8 or newer), betas 0.9 / 0.999, epsilon 1e-8, **weight decay 0**, gradient clipping 1.0 | **not set in the code**; values checked against the `transformers` 5.27.1 source |
| Seed | 0 | |
| Checkpoints | evaluated every 200 steps (50 in the pilot); best by validation loss kept | |
| Precision | fp16 for Qwen and SmolLM2; **fp32 for Gemma** | fp16 overflows on Gemma 3; fp32 makes it slower |
| Gradient checkpointing | on | saves GPU memory |

**Where these values come from** (shown in brackets above). "Our choice" means we set the value before the first training run; it is not from a paper and is not a tuned optimum. "From a paper" means Biderman et al., [*LoRA Learns Less and Forgets Less*](https://arxiv.org/html/2405.09673). The advice on batch size, and the reason learning rate got the grid search, come from Lee et al., [*Learning Rate Matters*](https://arxiv.org/html/2602.04998). The pilot runs are in section 6.1.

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

**Not tried (left at defaults on purpose, to keep the project simple):** more than one epoch, a different optimizer, weight decay, a different learning-rate schedule. See section 11.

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
- **So the honest conclusion:** one epoch did not overfit, and a longer run with a restarted schedule could still gain something, but this data cannot say how much. That is why "more epochs or more rows" is listed as untested in section 11.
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
- **Test-set discipline.** The test set was never used to pick a model, a setting or a checkpoint, and each system was scored once on it. Choosing used validation only; test numbers are reported.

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

Every interval excludes zero, on both sets. For these three trained adapters, Qwen > Gemma > SmolLM2 is not a result of which sentences were picked.

#### Second training seed

The intervals above cover which sentences were scored, not the randomness of training. So Qwen and Gemma were retrained with training seed 1 ([`09_second_seed`](https://www.kaggle.com/code/naumisharanyatirth/hindi-ner-09-second-seed)): same 30,000 rows, same settings and the same evaluation sentences. SmolLM2 was not retrained.

| Model | Set | Seed | F1 (95% interval) | Precision | Recall | PER / ORG / LOC F1 | Invalid JSON |
|---|---|---|---|---|---|---|---|
| Qwen3-1.7B | Validation | 0 | 0.740 (0.724–0.755) | 0.729 | 0.752 | 0.790 / 0.633 / 0.796 | 0.2% |
| Qwen3-1.7B | Validation | 1 | 0.738 (0.721–0.753) | 0.730 | 0.745 | 0.792 / 0.623 / 0.795 | 0.2% |
| Gemma-3-1b-it | Validation | 0 | 0.718 (0.702–0.733) | 0.705 | 0.731 | 0.764 / 0.594 / 0.791 | 1.7% |
| Gemma-3-1b-it | Validation | 1 | 0.720 (0.705–0.736) | 0.711 | 0.730 | 0.760 / 0.607 / 0.789 | 1.8% |
| Qwen3-1.7B | Test | 0 | 0.799 (0.775–0.821) | 0.771 | 0.829 | 0.820 / 0.744 / 0.820 | 0.2% |
| Qwen3-1.7B | Test | 1 | 0.795 (0.772–0.817) | 0.774 | 0.816 | 0.818 / 0.743 / 0.810 | 0.2% |
| Gemma-3-1b-it | Test | 0 | 0.770 (0.746–0.792) | 0.745 | 0.796 | 0.814 / 0.680 / 0.793 | 1.9% |
| Gemma-3-1b-it | Test | 1 | 0.773 (0.749–0.794) | 0.749 | 0.798 | 0.811 / 0.701 / 0.786 | 1.9% |

| Gemma − Qwen | Validation | Test |
|---|---|---|
| Seed 0 | −0.022 (−0.035, −0.009) | −0.029 (−0.049, −0.007) |
| Seed 1 | −0.017 (−0.030, −0.005) | −0.022 (−0.043, +0.0002) |

![Seed 0 vs seed 1, F1 with 95% intervals](results/figures/fig11_second_seed.svg)

*Source: `results/raw/kaggle_nb09/runs/eval_seed1/*.json` (Kaggle output of notebook 09, version 1), rows `fine-tuned-30k-seed1` in `results/all_results.csv` and `model comparison, seed 1` in `results/paired_differences.csv`.*

- **Scores barely moved with the seed:** overall F1 changed by 0.004 or less for both models on both sets.
- **Qwen stayed ahead in both seeds**, on validation and on test.
- **The lead is smaller in seed 1.** On validation its interval still excludes zero. On test it reaches just past zero (+0.0002), so on the test set alone, seed 1 does not separate the two models.
- Two seeds give a rough idea of run-to-run variation, not a full measure of it. The reported model and `predictions.jsonl` remain seed 0.

### 8.2 By entity type

| Model | PER (test) | ORG (test) | LOC (test) | PER (val) | ORG (val) | LOC (val) |
|---|---|---|---|---|---|---|
| Qwen3-1.7B | 0.820 | 0.744 | 0.820 | 0.790 | 0.633 | 0.796 |
| Gemma-3-1b-it | 0.814 | 0.680 | 0.793 | 0.764 | 0.594 | 0.791 |
| SmolLM2-1.7B | 0.779 | 0.657 | 0.757 | 0.726 | 0.572 | 0.753 |

![F1 by entity type on the test set](results/figures/fig3_f1_by_type.svg)

*Source: `results/raw/kaggle_nb07/runs/eval/*.validation.json` and `*.test.json` (Kaggle output of notebook 07).*

**Precision (P) and recall (R) behind the test F1 scores:**

| Model | PER P | PER R | ORG P | ORG R | LOC P | LOC R |
|---|---|---|---|---|---|---|
| Qwen3-1.7B | 0.799 | 0.842 | 0.700 | 0.794 | 0.799 | 0.842 |
| Gemma-3-1b-it | 0.790 | 0.839 | 0.636 | 0.731 | 0.789 | 0.796 |
| SmolLM2-1.7B | 0.780 | 0.777 | 0.618 | 0.701 | 0.738 | 0.777 |

*Source: the `strict` scores in `results/raw/kaggle_nb07/runs/eval/*.test.json`; the same columns for validation are in `results/all_results.csv`.*

In 8 of the 9 model-and-type cells recall is above precision (the one exception is SmolLM2 on people, 0.780 against 0.777): the models find most real names but also add extra ones. The gap is largest for organisations (Qwen finds 79% of them, but only 70% of what it marks as an organisation is right).

![Precision and recall by entity type on the test set](results/figures/fig9_precision_recall_by_type.svg)

Organisations are hardest everywhere. Causes found in the error analysis (section 8.6): organisation names are long and ambiguous, and the same word can be a place or an organisation.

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

**Baseline against fine-tuned, by type and overall:**

| Model | Type | Untrained, no examples P / R / F1 | Untrained, 6 examples P / R / F1 | **Fine-tuned** P / R / F1 (95% interval of F1) |
|---|---|---|---|---|
| Qwen3-1.7B | PER | 0.595 / 0.320 / 0.416 | 0.705 / 0.600 / 0.648 | **0.799 / 0.842 / 0.820** (0.776–0.861) |
| Qwen3-1.7B | ORG | 0.642 / 0.232 / 0.341 | 0.688 / 0.373 / 0.484 | **0.700 / 0.794 / 0.744** (0.707–0.779) |
| Qwen3-1.7B | LOC | 0.291 / 0.347 / 0.316 | 0.378 / 0.564 / 0.452 | **0.799 / 0.842 / 0.820** (0.784–0.852) |
| Qwen3-1.7B | overall | 0.436 / 0.305 / 0.359 | 0.542 / 0.527 / 0.534 | **0.771 / 0.829 / 0.799** (0.775–0.821) |
| Gemma-3-1b-it | PER | 0.000 / 0.000 / 0.000 | 0.515 / 0.451 / 0.481 | **0.790 / 0.839 / 0.814** (0.778–0.846) |
| Gemma-3-1b-it | ORG | 0.000 / 0.000 / 0.000 | 0.427 / 0.280 / 0.338 | **0.636 / 0.731 / 0.680** (0.638–0.721) |
| Gemma-3-1b-it | LOC | 0.000 / 0.000 / 0.000 | 0.478 / 0.305 / 0.372 | **0.789 / 0.796 / 0.793** (0.758–0.824) |
| Gemma-3-1b-it | overall | 0.000 / 0.000 / 0.000 | 0.484 / 0.358 / 0.411 | **0.745 / 0.796 / 0.770** (0.746–0.792) |
| SmolLM2-1.7B | PER | 0.158 / 0.125 / 0.140 | 0.220 / 0.203 / 0.211 | **0.780 / 0.777 / 0.779** (0.736–0.821) |
| SmolLM2-1.7B | ORG | 0.065 / 0.133 / 0.088 | 0.117 / 0.270 / 0.163 | **0.618 / 0.701 / 0.657** (0.616–0.697) |
| SmolLM2-1.7B | LOC | 0.149 / 0.169 / 0.159 | 0.316 / 0.257 / 0.284 | **0.738 / 0.777 / 0.757** (0.720–0.791) |
| SmolLM2-1.7B | overall | 0.114 / 0.142 / 0.126 | 0.188 / 0.238 / 0.210 | **0.719 / 0.756 / 0.737** (0.711–0.763) |

In every model and type, the lower end of the fine-tuned interval is above the upper end of both untrained intervals, so the gain is larger than the sampling noise. Intervals of the untrained systems and precision and recall for all three are in `results/test_by_type.csv`, built by `tools/report_extras.py`.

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

**Cost on the whole test split** (864 non-empty sentences, one T4):

| Model | Tokens per test sentence | Tokens per word | Inference time, fine-tuned | Untrained, 6 examples |
|---|---|---|---|---|
| Qwen3-1.7B | 102.7 | 4.46 | 581 s | 738 s |
| Gemma-3-1b-it | 29.0 | 1.26 | 391 s | 464 s |
| SmolLM2-1.7B | 121.9 | 5.3 | 518 s | 1324 s |

*Source: `results/test_cost.csv`, built by `tools/report_extras.py`. Tokens are counted for the sentence alone, without the prompt. Times are from notebook 08.*

### 8.6 Error analysis (test set)

Every real name and every name in an answer was put into one outcome by `tools/error_analysis.py`. The causes below come from reading a seeded sample of each model's mistakes, listed in `results/error_examples_<model>.md`. The full write-up with sentence ids is in `docs/ERROR_ANALYSIS.md`. The counts cover every error; the causes are a reading of the sample, not a count.

![Kinds of mistake on the test set](results/figures/fig10_error_kinds.svg)

*Source: `results/error_analysis.csv`, built by `tools/error_analysis.py` from `results/raw/kaggle_nb07/runs/eval/*.test.json`.*

**All three models side by side:**

| Test set, 1,929 real names | Qwen3-1.7B | Gemma-3-1b-it | SmolLM2-1.7B |
|---|---|---|---|
| Right | 1,599 | 1,536 | 1,459 |
| Wrong edges (too long, too short, shifted) | 159 | 177 | 183 |
| Missed completely | 96 | 154 | 147 |
| Lost to an invalid answer | 38 | 25 | 80 |
| Right words, wrong type | 37 | 37 | 60 |
| **Real names not found exactly** | **330** | **393** | **470** |
| Invented extra names | 280 | 313 | 326 |
| Edges: too long / too short / shifted | 74 / 81 / 4 | 76 / 76 / 25 | 103 / 71 / 9 |
| Invalid answers (of 864) | 2 | 16 | 6 |
| Why the answers are invalid | cut off at the length limit | stray "жений" or "**" before the answer | cut off at the length limit |

#### Qwen3-1.7B (final model)

Read: 42 of its 610 mistakes.

- **Wrong edges (159):** 74 too long, 81 too short, 4 shifted. Titles kept or dropped ("पंडित मनीष शर्मा" answered as "मनीष शर्मा", [`test-826`](results/error_examples_qwen3-1.7b.md#test-826); "टीआई दिनेश सिंह राठौर", [`test-652`](results/error_examples_qwen3-1.7b.md#test-652)); bracketed abbreviations dropped ("भारतीय जनता पार्टी ( भाजपा )", [`test-536`](results/error_examples_qwen3-1.7b.md#test-536)); hyphenated names split ("पीएमएल - एन", [`test-461`](results/error_examples_qwen3-1.7b.md#test-461); "जम्मू - कश्मीर", [`test-296`](results/error_examples_qwen3-1.7b.md#test-296)); "X सरकार" phrases ([`test-848`](results/error_examples_qwen3-1.7b.md#test-848), [`test-213`](results/error_examples_qwen3-1.7b.md#test-213), [`test-594`](results/error_examples_qwen3-1.7b.md#test-594)).
- **Missed names (96):** A repeated name listed once ("विराट", [`test-566`](results/error_examples_qwen3-1.7b.md#test-566); "विधान परिषद", [`test-149`](results/error_examples_qwen3-1.7b.md#test-149); 21 names over the whole test split); long or rare organisation names ([`test-795`](results/error_examples_qwen3-1.7b.md#test-795), [`test-457`](results/error_examples_qwen3-1.7b.md#test-457)); some ordinary names ("चुनाव आयोग", [`test-450`](results/error_examples_qwen3-1.7b.md#test-450)).
- **Invalid answers (38 names lost):** 2 answers. Both are 19-name lists ([`test-552`](results/error_examples_qwen3-1.7b.md#test-552), [`test-226`](results/error_examples_qwen3-1.7b.md#test-226)) cut off mid-name at the 384-new-token limit of the scoring code.
- **Wrong type (37):** Words whose label depends on context ("दिल्ली", [`test-766`](results/error_examples_qwen3-1.7b.md#test-766); "टीम इंडिया", [`test-656`](results/error_examples_qwen3-1.7b.md#test-656); "राष्ट्रपति भवन", [`test-689`](results/error_examples_qwen3-1.7b.md#test-689)); village names read as people ("भोसरी", [`test-674`](results/error_examples_qwen3-1.7b.md#test-674); "मालगो", [`test-48`](results/error_examples_qwen3-1.7b.md#test-48)).
- **Invented names (280):** Common words treated as names ("प्रकृति", [`test-742`](results/error_examples_qwen3-1.7b.md#test-742); "परिषद", [`test-114`](results/error_examples_qwen3-1.7b.md#test-114)); places the gold does not list ("पानीपत", [`test-514`](results/error_examples_qwen3-1.7b.md#test-514)); object and film names ("कोहिनूर", [`test-819`](results/error_examples_qwen3-1.7b.md#test-819); "वूल्वरिन", [`test-180`](results/error_examples_qwen3-1.7b.md#test-180)).

#### Gemma-3-1b-it

Read: 48 of its 706 mistakes.

- **Wrong edges (177):** 76 too long, 76 too short, 25 shifted. Extra words in front ("राजस्थान स्कूल शिक्षा परिषद्", [`test-753`](results/error_examples_gemma-3-1b-it.md#test-753); "दक्षिण दिल्ली", [`test-420`](results/error_examples_gemma-3-1b-it.md#test-420)); bracketed abbreviations dropped ([`test-536`](results/error_examples_gemma-3-1b-it.md#test-536)); hyphenated names split ("लेह - लद्दाख", [`test-303`](results/error_examples_gemma-3-1b-it.md#test-303)); "X सरकार" phrases ([`test-620`](results/error_examples_gemma-3-1b-it.md#test-620), [`test-767`](results/error_examples_gemma-3-1b-it.md#test-767), [`test-213`](results/error_examples_gemma-3-1b-it.md#test-213)); two names joined ([`test-597`](results/error_examples_gemma-3-1b-it.md#test-597)).
- **Missed names (154):** Organisations ("यूरोपीय मुद्रा कोष", [`test-164`](results/error_examples_gemma-3-1b-it.md#test-164); "मनोदर्पण", [`test-111`](results/error_examples_gemma-3-1b-it.md#test-111); [`test-519`](results/error_examples_gemma-3-1b-it.md#test-519)); repeated names ("रिलायंस", [`test-534`](results/error_examples_gemma-3-1b-it.md#test-534); "आईपीएल", [`test-656`](results/error_examples_gemma-3-1b-it.md#test-656); 22 names over the whole test split). Gemma misses the most names of the three.
- **Invalid answers (25 names lost):** 16 answers. 15 start with a stray Cyrillic fragment ("жений") and 1 with "**". In 10 of them a usable JSON follows ([`test-151`](results/error_examples_gemma-3-1b-it.md#test-151), [`test-513`](results/error_examples_gemma-3-1b-it.md#test-513), [`test-801`](results/error_examples_gemma-3-1b-it.md#test-801)); in the others the model continues the sentence ([`test-30`](results/error_examples_gemma-3-1b-it.md#test-30), [`test-732`](results/error_examples_gemma-3-1b-it.md#test-732)). The cause is not known. Lenient scoring would give F1 0.773 instead of 0.770; the reported score stays strict.
- **Wrong type (37):** Places read as people ("राजसमंद", [`test-609`](results/error_examples_gemma-3-1b-it.md#test-609); "गाजियाबाद", [`test-396`](results/error_examples_gemma-3-1b-it.md#test-396); "प्योंगयांग", [`test-699`](results/error_examples_gemma-3-1b-it.md#test-699)); organisations read as places ([`test-679`](results/error_examples_gemma-3-1b-it.md#test-679), [`test-101`](results/error_examples_gemma-3-1b-it.md#test-101)); "दिल्ली" ([`test-766`](results/error_examples_gemma-3-1b-it.md#test-766)).
- **Invented names (313):** Extra place and organisation names ("चीन", [`test-861`](results/error_examples_gemma-3-1b-it.md#test-861); "मेक्सिको", [`test-771`](results/error_examples_gemma-3-1b-it.md#test-771); "कश्मीर पुलिस", [`test-696`](results/error_examples_gemma-3-1b-it.md#test-696)); common words or events treated as names ("सदर", [`test-664`](results/error_examples_gemma-3-1b-it.md#test-664); "मकर संक्रांति", [`test-742`](results/error_examples_gemma-3-1b-it.md#test-742)).

#### SmolLM2-1.7B-Instruct

Read: 46 of its 796 mistakes.

- **Wrong edges (183):** 103 too long, 71 too short, 9 shifted: names run long more often than with the other two. Neighbouring words pulled in ("सीओ सदर इरफान नासिर खान", [`test-664`](results/error_examples_smollm2-1.7b-instruct.md#test-664); "हुसैनाबाद एसडीपीओ", [`test-456`](results/error_examples_smollm2-1.7b-instruct.md#test-456); "पूर्वी गोदावरी जिला पुलिस", [`test-71`](results/error_examples_smollm2-1.7b-instruct.md#test-71)); two names joined ([`test-109`](results/error_examples_smollm2-1.7b-instruct.md#test-109)); words dropped ("सीता मन्दिर" answered as "सीता", [`test-738`](results/error_examples_smollm2-1.7b-instruct.md#test-738); "सविता ( पुनिया )", [`test-613`](results/error_examples_smollm2-1.7b-instruct.md#test-613)).
- **Missed names (147):** Organisations ("सेवायन ट्रस्ट", [`test-116`](results/error_examples_smollm2-1.7b-instruct.md#test-116); [`test-164`](results/error_examples_smollm2-1.7b-instruct.md#test-164)); places ("कर्पूरी चौक", [`test-546`](results/error_examples_smollm2-1.7b-instruct.md#test-546); "सेंट पीटर्सबर्ग", [`test-861`](results/error_examples_smollm2-1.7b-instruct.md#test-861)); 25 names lost to repeats over the whole test split.
- **Invalid answers (80 names lost):** 6 answers, all cut off mid-JSON. Five are long name lists of 10 to 19 names ([`test-552`](results/error_examples_smollm2-1.7b-instruct.md#test-552), [`test-226`](results/error_examples_smollm2-1.7b-instruct.md#test-226), [`test-327`](results/error_examples_smollm2-1.7b-instruct.md#test-327)); one ([`test-92`](results/error_examples_smollm2-1.7b-instruct.md#test-92)) has only 3 real names but kept generating entries. They cost the most names of the three.
- **Wrong type (60):** The most of the three. Organisations read as people ("हिजबुल मुजाहिदीन", [`test-760`](results/error_examples_smollm2-1.7b-instruct.md#test-760); "हेराल्ड सन", [`test-457`](results/error_examples_smollm2-1.7b-instruct.md#test-457)); places read as organisations or people ("आयरलैंड", [`test-440`](results/error_examples_smollm2-1.7b-instruct.md#test-440); "मोरक्को", [`test-503`](results/error_examples_smollm2-1.7b-instruct.md#test-503)).
- **Invented names (326):** A title read as an organisation ("सलाम - ए - इश्क", [`test-200`](results/error_examples_smollm2-1.7b-instruct.md#test-200)); the bracketed abbreviation listed separately ("भाजपा", [`test-536`](results/error_examples_smollm2-1.7b-instruct.md#test-536)); common words treated as names ("शिक्षा क्षेत्र", [`test-821`](results/error_examples_smollm2-1.7b-instruct.md#test-821); "करवाचौथ", [`test-742`](results/error_examples_smollm2-1.7b-instruct.md#test-742); "ईशान कोण", [`test-670`](results/error_examples_smollm2-1.7b-instruct.md#test-670)).

#### Possible fixes

| Problem | Fix |
|---|---|
| Wrong edges | One consistent rule for titles, brackets and hyphens in the labels. The test labels themselves are not fully consistent, so part of this cannot be trained away |
| Missed names | Check that training answers list every mention; more data or training, especially for organisations |
| Cut-off answers (Qwen, SmolLM2) | Raise the 384-token limit and rescore (needs a Kaggle rerun). For Qwen, F1 would rise from 0.799 to at most about 0.810 |
| Stray token before the answer (Gemma) | Force the answer to begin with `{` (constrained decoding) |
| Wrong type | Little; part of it is ambiguity in the labels |
| Invented names | A human recheck of the test labels, since some extras are names the gold left out |

Limits: only samples were read, by one reader, with the same number per kind; a kind not mentioned for a model was not seen in its sample.

### 8.7 Ablation: training-set size (5,000 against 30,000 rows)

The choice tested: how many rows to train on. Model, prompt, LoRA settings, learning rate and number of epochs are the same.

| Model | 5,000 rows | 30,000 rows | Change |
|---|---|---|---|
| Qwen3-1.7B | 0.676 | 0.701 | +0.025 |
| Gemma-3-1b | 0.649 | 0.705 | +0.056 |
| SmolLM2-1.7B | 0.544 | 0.650 | +0.106 |

F1 on the same 300 validation sentences. The noise on 300 sentences is about ±0.03, so the gain for SmolLM2 and Gemma is clear and the gain for Qwen is **within the noise**.

Limits of this ablation:
- It was scored on validation (machine-made labels), **not on the test split**.
- The two row samples were drawn independently (183 rows are in both), so the 5,000 are not a subset of the 30,000.
- One epoch means the 30,000-row run also took about six times as many training steps, so size and steps are not separated.
- One seed each.

The ablation on cleaned against uncleaned data was planned and not run.

> All numbers above are collected in `results/all_results.csv`; the figures are built from it by `tools/make_graphs.py` and `tools/export_figures.js`. An interactive version (hover for exact values) is `results/graphs.html`.

---

## 9. Choosing the final model

**Rule written down before the 2,000-sentence run:** choose Gemma-3-1b unless Qwen3-1.7B leads by **more than 0.03** F1 on validation. The 0.03 margin was set when the 300-sentence result looked like a tie (Qwen 0.701 vs Gemma 0.705), as a bar Qwen had to clear. Gemma was the default because it starts weakest at the task (0.000 untrained, almost never valid JSON), so it shows most clearly how much fine-tuning adds.

**Outcome:** the validation lead is **0.022**. Taken literally, the rule says **Gemma**.

**Why Qwen was chosen anyway, from validation data:** the paired interval on the 0.022 lead is 0.009–0.035, so Qwen is consistently ahead (not a tie); it has higher precision (0.729 vs 0.705) and recall (0.752 vs 0.731), leads on every entity type, and gives fewer invalid answers (0.2% vs 1.7%); it also beat Gemma at all four pilot learning rates. The 0.03 threshold was a judgement call made before seeing a tight interval. The test set agrees (+0.029, interval 0.007–0.049), but it was not used to choose.

**What Gemma does better:** it answers faster (0.45 vs 0.67 seconds per sentence), and it gained more from fine-tuning.

**Tokenizer cost, accepted.** Qwen needs 4.46 tokens per Hindi word against Gemma's 1.26, so its sequences are longer and it answers more slowly. It was still chosen because accuracy came first, and no training row was dropped at the 1024-token limit.

**Final model: Qwen3-1.7B.** This is a departure from the pre-written rule, for the reasons above.

A second training seed, run after this choice, also put Qwen ahead, by 0.017 on validation (section 8.1).

**Deliverable:** the chosen model's test predictions, `<run>.test.predictions.jsonl` (867 lines in original order). All three are already downloaded in `results/raw/kaggle_nb07/runs/eval/` (the same answers are in `kaggle_nb08/runs/eval_base/<model>.tuned.test.predictions.jsonl`); Qwen's is copied to the repo root as [`predictions.jsonl`](predictions.jsonl).

---

## 10. What did not work

**Results that did not come out as hoped**
- **Tuning beyond the learning rate gave nothing reliable.** A learning rate of 1e-3 did not beat 5e-4, and LoRA rank 64, batch 8 and dropout 0.1 stayed within the noise of a 300-sentence check. SmolLM2 with batch 8 gained 0.021, just past the 0.02 bar, at about 30% more time, so it was not used.
- **SmolLM2 stayed last** on validation and test, for every entity type.
- **Untrained models could not follow the format.** Gemma scored 0.000 with no examples because 99.9% of its answers were not valid JSON.
- **A prediction was wrong.** Before the bake-off, a prediction drafted with the AI assistant (Claude Code) expected Qwen2.5-1.5B to lead the eligible models and Gemma to come last of four. Qwen2.5-1.5B came last of the tied group and Gemma tied second.
- **Gemma's cheap Hindi tokenizer did not make it cheaper to train:** it needs fp32 and took the longest (230 minutes).

**Problems that had to be fixed**
- `load_dataset("ai4bharat/naamapadam", "hi")` fails on `datasets` 5.x, so the data is read from the raw zip.
- A smoke test of the bake-off notebook found two bugs before any GPU time was used: numpy integers could not be saved as JSON, and the automatically picked few-shot examples had wrong labels.
- On Kaggle, the preinstalled `torchao` clashed with PEFT; the setup cell now removes it.
- Two parallel evaluation jobs unpacked the same zip file at once and one failed; the test split is now read straight from the zip.
- A 512-token limit cut off long training rows; the limit is now 1024.

**Limits found afterwards**
- Some long answers were cut off by the 384-new-token generation limit (2 for Qwen, 6 for SmolLM2; section 8.6). The scores are reported as they are, without a rerun.

---

## 11. Limitations and honest caveats

- **Few seeds.** Qwen and Gemma were trained with two seeds, SmolLM2 and every pilot run with one. Two runs do not measure run-to-run variation well. The intervals cover sentence sampling, not training randomness.
- **One epoch on 30,000 of 905,244 rows (3.3%).** More data and more epochs probably help. The 5K → 30K gains (section 6.2) suggest the models were still improving; the loss curves (section 6.2) show no overfitting and a flattening end of the curve (partly caused by the learning rate falling to zero), so they cannot say how much more training would add.
- **Optimizer and schedule left at defaults.** Epochs, optimizer, weight decay and scheduler were not searched.
- **Coarse search.** Learning rate was tried at four values; other settings once each on 300 sentences (noise about ±0.03).
- **Noisy validation labels.** Validation answers are machine-made, so absolute validation scores understate quality and cannot be compared with test scores.
- **Small test set.** 864 sentences, 1,929 entities; intervals are about ±0.023.
- **One test row is read wrongly.** Test row 224 has two tokens with trailing spaces, which shifts its gold labels in our loader (`src/eval_adapter.py`). Correcting it raises test F1 by about 0.001 (Qwen 0.7987 → 0.7997); no ranking changes. The reported numbers are not corrected.
- **Rule thresholds saw test statistics** (section 3 disclosure), though never test sentences.
- **Few-shot baseline uses 6 hand-written examples**, one fixed choice; another choice could move the untrained scores.
- **Error analysis read only samples** (section 8.6): 42 to 48 mistakes per model, by one reader; the counts cover every mistake.
- **Planned but not run:** data ablation (rules vs none vs loss-filtered), continued training of the winner on more rows.

---

## 12. Next week, or with a bigger GPU

In order of what I think would help most:
1. **Raise the generation limit and rescore.** It is cheap and fixes the two cut-off answers (at most about +0.01 F1).
2. **Run more seeds** for Qwen and Gemma (three to five), to measure run-to-run variation and settle the size of Qwen's lead.
3. **Train on much more data.** Only 30,000 of 905,244 rows (3.3%) were used, and F1 still rose from 5K to 30K. Scaling the 184 minutes linearly, one epoch on everything would take roughly 90 hours on a T4, so this needs a bigger GPU. A middle step is 100,000 to 200,000 rows.
4. **Run the data ablation** that was planned (cleaning rules vs none vs loss filtering), to learn whether the cleaning helped.
5. **Make the labels consistent** for titles, brackets, hyphenated names and repeated mentions, which are behind several of the errors in section 8.6.
6. **Have a native Hindi reader check** a sample of test labels and of the error analysis.
7. **Search what was left at defaults:** epochs, optimizer, weight decay and scheduler.

A GPU with real bf16 support would also remove the need to run Gemma in fp32.

---

## 13. How to reproduce

Run on Kaggle (T4 × 2). Notebooks are generated by `tools/make_train_nbs.py`, `tools/make_bakeoff_nb.py` and `tools/make_seed_nb.py` and contain the `src/` code inside them, so each one is self-contained.

| Order | Notebook | What it does | Approx. time |
|---|---|---|---|
| 1 | `notebooks/01_model_bakeoff.ipynb` | 7-model bake-off, 300 validation rows | 30.5 min for all seven (two T4 GPUs, two models at a time) |
| 2 | data prep: `python3 src/data_prep.py` (then `src/publish_dataset.py` to upload) | build leak-free splits | about 40 s locally |
| 3 | `notebooks/03_pilot.ipynb` | learning-rate grid, then rank / batch / dropout, on 5K rows | about 7.5 h for the first learning-rate grid |
| 4 | `notebooks/06_three_models_30k.ipynb` | train 3 models on 30K rows; `RUN_PREFIX = "full30k"` | 184–230 min each, run in parallel on 2 GPUs |
| 5 | `notebooks/07_evaluate.ipynb` | 2,000-sentence validation and test for all three | 49.0 min (6 scorings, two at a time on two T4 GPUs) |
| 6 | `notebooks/08_baseline_vs_tuned.ipynb` | untrained (no examples, 6 examples) vs fine-tuned on test | about 60 min |
| 7 | `notebooks/09_second_seed.ipynb` | retrain Qwen and Gemma with seed 1, then score both | 178 and 229 min of training in parallel, then about 35 min of scoring |

**Total GPU time:** **33.2 GPU-hours** for the 26 training runs (`total_gpu_seconds` in each `metrics.json`), plus roughly 6 for scoring, all on Kaggle Tesla T4. Failed or repeated sessions are not counted.

### Reproduce the test score from the published adapter

In a new Kaggle notebook, set **Accelerator: GPU T4** and **Internet: On**, then run:

```python
!git clone https://github.com/ntirth005/hindi-ner-llm
%cd hindi-ner-llm
!pip install -q -e ".[all]"
!pip uninstall -y torchao                                  # Kaggle's version breaks PEFT
!python3 tools/reproduce_test.py                           # final model: Qwen3-1.7B + its adapter
!python3 tools/reproduce_test.py --untrained --examples    # baseline: the base model with 6 examples
```

It downloads the base model, the adapter [`ntirth005/full30k-qwen3-1.7b-lr0.0005`](https://huggingface.co/ntirth005/full30k-qwen3-1.7b-lr0.0005) and the test split, then writes scores and `*.test.predictions.jsonl` to `results/reproduced/`. Expected: strict F1 **0.799** fine-tuned, 0.534 for the 6-example baseline. `--model gemma-3-1b-it` or `--model smollm2-1.7b-instruct` scores the other two (0.770, 0.737). Small differences are possible on other hardware. Gemma is a gated model: accept its licence on Hugging Face and set your `HF_TOKEN` first.

**More detail** (setup notes, rebuilding every table and figure, where each file comes from, and rerunning the notebooks with your own accounts): [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

---

## 14. Resources cited

**Data and task**
- Mhaske et al., [*Naamapadam: A Large-Scale Named Entity Annotated Data for Indic Languages*](https://ar5iv.labs.arxiv.org/html/2212.10168), ACL 2023.

**Noisy labels**
- Ding et al., [*Towards DS-NER: Unveiling and Addressing Latent Noise in Distant Annotations*](https://arxiv.org/html/2505.12454v1).
- Si et al., [*Improving the Robustness of Distantly-Supervised NER* (CENSOR)](https://arxiv.org/html/2311.08010v3).
- Northcutt et al., [*Confident Learning*](https://arxiv.org/abs/1911.00068).
- Arpit et al., [*A Closer Look at Memorization in Deep Networks*](https://arxiv.org/abs/1706.05394).

**Generative NER, LoRA and models**
- [*Assessment of Generative Named Entity Recognition in the Era of LLMs*](https://arxiv.org/html/2601.17898).
- [*Rethinking Negative Instances for Generative NER* (GNER)](https://arxiv.org/html/2402.16602v2).
- Biderman et al., [*LoRA Learns Less and Forgets Less*](https://arxiv.org/html/2405.09673).
- Lee et al., [*Learning Rate Matters: Vanilla LoRA May Suffice for LLM Fine-tuning*](https://arxiv.org/html/2602.04998).
- [Hugging Face PEFT LoRA guide](https://huggingface.co/docs/peft/developer_guides/lora).
- [Llama-3.2-1B-Instruct model card](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct), [Qwen3 technical report](https://arxiv.org/html/2505.09388v1), [Gemma 3 technical report](https://arxiv.org/html/2503.19786).
- [*Benchmarking Hindi LLMs*](https://arxiv.org/html/2508.19831v1).

**Scoring**
- Berg-Kirkpatrick, Burkett and Klein, [*An Empirical Investigation of Statistical Significance in NLP*](https://aclanthology.org/D12-1091/), EMNLP 2012.

Many of these were read only in part, or only as an abstract or search result; `docs/RESEARCH_BRIEF.md` marks which.

**Tools**
- Hugging Face `transformers`, `peft` and `datasets`, and the Hugging Face Hub for models and data.
- Kaggle notebooks (2 x T4) for training and evaluation.
- **Claude Code** (Anthropic), used as an AI coding assistant for code, notebooks, scripts, analysis and README text. The reported scores come from the saved result files.
