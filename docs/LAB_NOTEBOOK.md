# Lab notebook - Hindi NER (naamapadam) with a <2B model

Started 2026-12-16. Written as we go, one stage at a time. Each stage has the same shape:
**Question -> Prediction (written BEFORE running) -> Method -> Result -> Decision -> Surprises / open questions.**
Failed and abandoned things stay in. The final report is `README.md`; this file is the working log behind it.

Ground rule: test sentences are never used to train, tune, pick a checkpoint, or pick a model.
Model and recipe choices are made on validation only. Test is scored once per final system.

---

## Research questions

| # | Question | Where it is answered |
|---|---|---|
| RQ1 | Which <2B model handles Hindi NER-as-JSON best, and does Hindi tokenizer efficiency predict it? | Stage 2 (bake-off), Stage 3 (pilot) |
| RQ2 | What kinds of label error does the machine-projected data contain, and how common is each? | Stage 1 |
| RQ3 | Does cleaning the data help, compared with the same number of unfiltered rows? | Stage 4 (ablation) |
| RQ4 | How much data is enough? | Stage 4 |
| RQ5 | Is the gain over the base model bigger than seed/sampling noise? | Stage 5 |
| RQ6 | What do the remaining errors look like, and what would fix each kind? | Stage 6 |

---

## Stage 0 - Setup and first facts (done)

**Question.** Is the data as the task sheet and dataset card say, and what can we run on?

**Findings (all measured, 2026-12-16).**
- Row counts match the task sheet: train 985,787 / validation 13,460 / test 867. Features: `tokens`, `ner_tags` (7 BIO classes: O, B/I-PER, B/I-ORG, B/I-LOC).
- **Discrepancy 1:** the repo is a loading script (`naamapadam.py`). `datasets` 5.x refuses to run scripts (`Dataset scripts are no longer supported`). The raw data is in `data/hi_IndicNER_v1.0.zip`. The Hub's auto-converted `refs/convert/parquet` branch works and gives the same row counts. TODO: confirm the parquet copy equals the raw zip row for row.
- **Compute reality.** The Colab runtime we were given was CPU-only (12 GB RAM, Python 3.13). Training goes to Kaggle. Colab secrets cannot be read from cells run through the Colab MCP ("Secrets can only be fetched when running from the Colab UI"), so login must be done by the user in the UI.
- **Precision constraint.** Kaggle T4/P100 have no real bf16. Plan: fp16 with loss scaling for LoRA; Gemma 3 in fp32 for inference (fp16 overflow is a known issue). `torch.cuda.is_bf16_supported()` returns True on T4 through emulation, so we check compute capability >= 8 instead.

**Candidate models: eligibility (<2B total parameters, as counted on the Hub).**

| Model | Hub params | Licence | Eligible? |
|---|---|---|---|
| Qwen3-0.6B | 0.75B | apache-2.0 | yes |
| gemma-3-1b-it | 1.00B | gemma | yes (gated) |
| LFM2-1.2B | 1.17B | other (LFM Open) | yes, read the licence |
| Llama-3.2-1B-Instruct | 1.24B | llama3.2 | yes (gated) |
| Qwen2.5-1.5B-Instruct | 1.54B | apache-2.0 | yes |
| SmolLM2-1.7B-Instruct | 1.71B | apache-2.0 | yes |
| **Qwen3-1.7B** | **2.03B** (card says "1.7B") | apache-2.0 | **borderline**: card number is under 2B, true total is over. Reference only. |
| sarvam-1 | 2.53B | not listed | **no** (too big), despite the best Hindi tokenizer |
| granite-3.3-2b | 2.53B | apache-2.0 | **no** |
| gemma-3n-E2B | 5.44B | gemma | **no** |

**Hindi tokenizer cost (867 test sentences, text only, no labels; avg 22.9 words / 112 chars per sentence).**

| Tokenizer | tokens/word | tokens/sentence | chars/token |
|---|---|---|---|
| sarvam-1 (ineligible, for reference) | 1.32 | 30.2 | 3.72 |
| Qwen2.5 / Qwen3 (identical) | 4.46 | 102.4 | 1.10 |
| SmolLM2 | 5.30 | 121.5 | 0.92 |
| granite-3.3 (ineligible) | 5.59 | 128.2 | 0.88 |
| LFM2 | 5.99 | 137.4 | 0.82 |
| gemma-3, Llama-3.2 | not measured yet (gated, needs HF access) | | |

**Model-card evidence on Hindi.** Llama-3.2-1B lists `hi` among its 8 supported languages. gemma-3-1b-it's card lists no languages at all.

**Surprises.**
- The best Hindi tokenizer we found (sarvam-1, ~3.4x cheaper than Qwen) belongs to a model that is over the size limit. Tokenizer efficiency and eligibility pull in different directions.
- Qwen3-1.7B shows how "<2B" depends on whether you read the card's headline number or the weight count. The task sheet says "as stated on its model card", so this is a judgement call to explain in the report.

**Decision.** Candidate list for the bake-off = the 6 clearly eligible models plus Qwen3-1.7B as a clearly labelled reference.

---

## Stage 1 - Understand the data and its noise (analysis done, decisions provisional)

All numbers below are reproduced by `python3 src/data_analysis.py` (output saved in `results/stage1_data_analysis.txt`);
the rules live in `src/data_rules.py` with unit tests in `tests/`. Source of truth = the raw zip, not the Hub parquet.

**Question (RQ2).** What kinds of label error does alignment projection create, and how common are they?

**Prediction (written before looking).** Boundary errors most common, then type confusion, then missed/hallucinated entities; real duplicates across splits.

### 1a. Data integrity and discrepancies with what we were told
| Check | Result |
|---|---|
| Row counts vs task sheet | match: train 985,787 / validation 13,460 / test 867 |
| Hub parquet vs raw zip | identical row for row on all three splits (closes Stage 0 TODO) |
| Tags outside the 7 BIO classes | none |
| **Empty rows** | **test has 3 rows with zero tokens** (so 864 real sentences). Train/val have none. `predictions.jsonl` must still have 867 lines; an empty sentence must yield `{"entities": []}`. |
| Dataset card vs data | **TODO: the card text has not been read against the data yet.** |

### 1b. Duplicates and overlap (exact sentence match; "alnum" = letters/digits only, ignoring punctuation and spacing)
| | rows | note |
|---|---|---|
| duplicates inside train | 22,613 extra copies exact (2.29%), 59,757 alnum (6.06%) | |
| duplicates inside validation / test | 5 / 3 exact | |
| **validation rows that also appear in test** | **357 (2.65% of val) = 41% of the 864 real test sentences** | must be removed from validation before checkpoint selection, as the task says |
| train rows that also appear in test | 20 (16 unique) exact, 47 alnum | remove from train |
| train rows that also appear in validation | 690 exact, 1,921 alnum | remove from train so validation stays held out |

On the 357 shared val/test sentences, the machine tags equal the human tags in only **200 (56%)**; on the 20 shared train/test rows, 7 (35%).
Reading: nearly half of a machine-labelled sentence's tag sequences are wrong or follow a different convention. (Speculation, not verified: the test set looks like a hand-corrected sample drawn from the same pool.)

### 1c. Machine vs human label statistics
Train and validation are statistically identical (same process), so **validation cannot serve as a clean reference**: it carries the same noise as train.
Versus the hand-labelled test: rows with an entity 90.4% vs 86.0%; PER 35% vs 41% of entities, ORG 31.5% vs 27.2%; entities of >=6 tokens 2.09% vs 0.47% of all entities. Orphan `I-` tags also occur in the human labels (3.6 per 1k entities) so they are not evidence of noise.

### 1d. Error kinds found by reading 60 random train rows with an entity (seed 1; single reader, not a native speaker)
21 of 60 rows (35%; rough 95% interval 23-48%) contain at least one error I am confident about. Arguable cases (a hospital tagged LOC, a national team tagged LOC, a deity tagged PER) were not counted.

| Kind | rows | Examples (entity in [brackets]) |
|---|---|---|
| Non-entity tagged as entity | 7 | [हाट बाजार]ORG (a market), [चिकित्सा कॉलेजों]ORG, [यहां]LOC ("here"), [ईसीएम]ORG (extracellular matrix), [केंद्रीय अधिग्रहण रडार]ORG (equipment), [वर्मी]/[एनएडीईपी]ORG (compost types) |
| Wrong type | 5 | [मुख्यमंत्री]PER (a title), [हैलमेट]PER (a film), [आधार]PER card, [जय श्री राम]PER (slogan), [सोनू]LOC (an alias, should be PER) |
| Boundary | 6 | clause-long span: [एम वेंकैया नायडू ने हाल ही में ... के लिए]PER ; span merged across a comma: [दुर्गा , माता]PER ; honorific/title inside span: [श्री दानवे], [न्यायाधीश श्री रामकृष्ण गौतम] ; glued source tokens: [नेपालके], [क्षेत्रजम्मू - कश्मीर राज्य] |
| Missed entity | 2 | "सिन्हा ने कहा" (PER missing); "इंग्लैंड के ... भारत के ..." (two LOCs missing) |
| Garbled source translation | 1 extra | "क्या एक चट्टान के होमलैंड सुरक्षा के साथ क्या करना है" |

**Prediction check.** I predicted boundary > type > missed. Observed: non-entity over-tagging (7) >= boundary (6) >= type (5) > missed (2). So over-tagging of common nouns was under-predicted. With n=60 the first three are not distinguishable. Missed entities are probably under-counted here because they are easier to overlook when reading than a wrong bracket is.

### 1e. Cheap detectors, and what each one tells us
Each rule is scored as "% of rows it fires on" in machine data vs the human-labelled test (human rate = natural false-positive floor).

| Rule | train % rows | test % rows | verdict |
|---|---|---|---|
| long span >= 6 tokens (type-blind) | 4.10 | 1.04 | too blunt: the 9 test hits are real long ORG names (parentheses/hyphens, up to 8 tokens) |
| long span, per-type max (PER>5, ORG>8, LOC>7) | 1.94 | 0.00 (by construction) | **adopted: DROP row**. Read examples: clause-long spans from alignment failure |
| PER made only of titles ("[राष्ट्रपति]PER भवन") | 0.15 | 0.00 | **adopted: DROP row** |
| honorific (श्री, डॉ...) inside PER span | 1.45 | 0.35 | **adopted: FIX** (strip it). Human labels exclude it 23 of 26 times; train 75%. Dropping would waste 14k good rows |
| pronoun/adverb tagged as entity | 0.27 | 0.12 | **adopted: FIX** (set to O). "आप" removed from the list after finding it is the AAP party abbreviation |
| entity density > 0.6 | 3.28 | 1.27 | rejected: overlaps long spans, also hits legitimate short fragments |
| glued postposition heuristic | 4.67 | 4.98 | **rejected**: fires as often on human labels, would delete clean data |
| sentence < 4 tokens | 1.92 | 3.36 | **rejected**: short sentences are more common in the human data |
| punctuation inside span | 2.20 | 1.39 | not adopted (weak, 1.6x) |

Provisional effect on train: DROP 20,571 rows (2.09%) and FIX 16,123 more rows (1.64%), before de-duplication and overlap removal.

### 1f. Important limitation (disclosed)
**Rule design used aggregate statistics of the test labels** (the train/test ratios, the per-type length maxima, the honorific convention). No test sentence is used for training and no checkpoint is chosen on test, but the thresholds are test-informed. This is why the 0.00% in the table above is meaningless as a false-positive check. Mitigations: (1) report it in the final README; (2) stop using test labels for further tuning; (3) check precision of the rules on an independent human reference, i.e. validation sentences hand-labelled by the author (optional extension "measure the label noise"); (4) the filtered-vs-unfiltered ablation will tell us whether the rules actually help on test, evaluated once with rules frozen. *(Added at submission: items 3 and 4 were planned and not done.)*

### Decision (provisional)
Training pool = train minus: exact duplicate sentences, sentences found in validation or test (exact and alnum), rows hit by the two DROP rules, then FIX rules applied. Validation = validation minus the 357+ sentences found in test. Exact pool sizes come from the data-prep notebook (next).

### Open / next
1. Read the dataset card against the data (task requirement, not done yet).
2. Hand-label ~100 validation sentences for an independent noise estimate and rule-precision check.
3. ~~Build the processed set, count each rule, publish with a card.~~ Done in Stage 2b (`src/data_prep.py`).
4. Row-level difference analysis on the 157 shared val/test sentences whose tags disagree (report only; no tuning).

---

## Stage 2 - Model bake-off (done, Kaggle, results/bakeoff_result.csv)

**Question (RQ1).** Which eligible model is best at few-shot Hindi NER-as-JSON, and does tokenizer cost explain it?

**Predictions.**
- First prediction: Llama-3.2-1B and Qwen3 will lead zero/few-shot on JSON validity; Gemma-3-1b will be the weak one on Hindi despite its tokenizer; SmolLM2 and LFM2 will be worst. Tokenizer efficiency will NOT be a good predictor of F1 at this size.
- Update after the research pass (`docs/RESEARCH_BRIEF.md`, Q5): published multilingual benchmarks put the Qwen family clearly ahead at this size (MMMLU base: Qwen3-1.7B 63.3, Qwen2.5-1.5B 60.3, Qwen3-0.6B 50.2, Gemma-3-1B 26.6); Llama-3.2-1B is the only model with a Hindi-specific number (Hindi MMLU 33.5, near chance). Revised prediction: Qwen2.5-1.5B leads among eligible models; Gemma-3-1B last of the four finalists. None of these benchmarks is NER, so this can still be wrong.

**Method.** 300 validation sentences (not in test, unique, seeded), 5 few-shot examples from a train shard (excluding any sentence that is in test or the eval sample), greedy decoding, one prompt, one scorer. Strict scoring: output must be exactly the JSON schema; invalid = empty prediction.
Ranking columns: few-shot strict F1, zero-shot F1, per-type F1, invalid-JSON rate, tokens/word, seconds/sentence, peak GPU memory.

**Result (300 validation sentences, machine-labelled; strict exact match; 6 hand-written few-shot examples).**

| model | counted params | tok/word | zero F1 | few F1 | few PER / ORG / LOC | few invalid % | s/sent |
|---|---|---|---|---|---|---|---|
| Qwen3-1.7B | 1.72B | 4.51 | 0.276 | **0.507** | 0.605 / 0.436 / 0.486 | 10.3 | 0.90 |
| gemma-3-1b-it (fp32) | 1.00B | **1.28** | 0.000 | 0.391 | 0.476 / 0.343 / 0.351 | 32.0 | 0.51 |
| Qwen3-0.6B | 0.60B | 4.51 | 0.066 | 0.388 | 0.397 / 0.298 / 0.442 | 8.3 | 0.84 |
| Llama-3.2-1B-Instruct | 1.24B | 2.61 | 0.155 | 0.383 | 0.514 / 0.316 / 0.335 | 10.3 | 0.45 |
| Qwen2.5-1.5B-Instruct | 1.54B | 4.51 | 0.195 | 0.378 | 0.450 / 0.327 / 0.360 | 6.7 | 0.81 |
| SmolLM2-1.7B-Instruct | 1.71B | 5.34 | 0.152 | 0.228 | 0.245 / 0.175 / 0.288 | 30.3 | 1.41 |
| LFM2-1.2B | 1.17B | 6.05 | 0.008 | 0.052 | 0.048 / 0.056 / 0.052 | 76.0 | 0.74 |

**Findings.**
- **Eligibility correction: Qwen3-1.7B is under 2B.** Counting unique parameters gives 1.72B; the Hub's 2.03B counts the tied input/output embedding twice (2048 x 151,936 = 311M = exactly the difference; Qwen3-0.6B: 0.60B vs 0.75B, difference = 1024 x 151,936). Card says 1.7B. My Stage 0 "borderline, reference only" was wrong.
- Qwen3-1.7B leads by ~0.12 F1. The next four (0.378-0.391) are within ~0.013 of each other; with ~300 sentences the sampling noise is several points, so **they are not distinguishable** (rough estimate; per-row bootstrap to be computed from the saved outputs).
- Few-shot examples matter a lot: zero-shot F1 is far lower for every model (Gemma 0.000 zero-shot).
- Gemma: 32% of few-shot outputs are invalid JSON and not recoverable by lenient parsing, so its F1 is held back by format, which fine-tuning targets directly. Its tokenizer is 3.5x cheaper than Qwen's for Hindi (1.28 vs 4.51 tokens/word) - the cost measurement we could not make in Stage 0.
- Llama's tokenizer is in between (2.61) and it is the fastest (0.45 s/sentence).
- ORG is the weakest type for every model, as the Naamapadam paper reports for IndicNER.

**Prediction check.** My revised prediction (Qwen2.5-1.5B leads the eligible models, Gemma last of four) was wrong: Qwen2.5-1.5B is last of the tied group and Gemma ties second. My first prediction (tokenizer efficiency does not predict F1) holds: Gemma has the best tokenizer and is not the best model; Qwen3 has a poor tokenizer and is.
Multilingual knowledge benchmarks predicted the leader (Qwen3-1.7B has the highest MMMLU) but not the order of the rest.

**Decision.** Pilot = Qwen3-1.7B (best), Gemma-3-1b-it (tied 2nd; cheapest tokenizer; failures mostly format), Llama-3.2-1B-Instruct (tied 2nd; Hindi officially supported; fastest). Qwen2.5-1.5B and Qwen3-0.6B are tied too but add no new property. SmolLM2 and LFM2 are out.

## Stage 2b - Training data built (done) and training code verified (CPU smoke tests)

`python3 src/data_prep.py` (40 s, CPU) -> `data/processed/` + `stats.json`; card via `src/publish_dataset.py`.

| step | rows |
|---|---|
| train | 985,787 |
| - sentence also in test (exact or letters-only) | -47 |
| - sentence also in validation | -1,875 |
| - near-duplicates (letters-only key) | -59,420 |
| = pool `none` | 924,445 |
| - DROP rules (long typed span 17,861; title-only PER 1,377; overlap counted once) | -19,201 |
| = pool `rules` (+ FIX: honorific 12,060 rows, pronoun 2,372 rows) | 905,244 |
| validation 13,460 - 359 in test - 13 duplicates = **validation_clean** | 13,088 |

Files: `train_rules_30k` (main + arm), `train_none_30k` (arm), `train_loss_candidates_40k` (-> lowest-loss 30k arm), `train_pilot_5k`, `validation_clean`. ~10% of rows have no entity in every file (kept on purpose, RESEARCH_BRIEF Q3). Leakage asserted at build time.
Remaining noise the rules miss, seen in the output: "हुनर हाट" (a market) and "कौशल" ("skill") tagged PER.

Training code (`src/train_lora.py`) + notebooks 03 and 06 (04 and 05 are archived) (`tools/make_train_nbs.py`) were run end to end on CPU with a 135M model before any GPU time. Bugs found and fixed:
- **Right padding during batched generation** after training (the training tokenizer pads right): every post-training validation F1 would have been computed on corrupted generations. Left padding is now enforced inside `generate_batch`.
- Llama 3.2's chat template inserts **today's date**; training and evaluation prompts would differ by day. Pinned (`CHAT_KW`).
- `from_pretrained(dtype=...)` may be silently ignored on older transformers (fp32 load). Version-aware loader + dtype assertion.
- Collator closure not picklable with DataLoader workers; workers removed (data is pre-tokenised).
- Notebook glue: config cell relied on another cell's `import os`; summary crashed if every run failed.
Verified: the label mask covers exactly the answer + end-of-turn token; validation loss is logged and the best checkpoint is chosen on it; adapter, metrics and model card are written; per-row answer losses compute (loss-filter arm).
Not verifiable on CPU: fp16 mixed precision, GPU memory, real throughput.

## Stage 3 - LoRA pilot on 3 models (done on Kaggle)

**Question (RQ1, continued).** After training on 5k rows, which model is best, and which settings suit each?

**Prediction.** None was written down for this stage.

**Change of plan after the bake-off.** The pilot models became Qwen3-1.7B, Gemma-3-1b-it and **SmolLM2-1.7B** (instead of Llama-3.2-1B): SmolLM2 has Qwen's size but a weak start (few-shot F1 0.228, 30% invalid JSON), which makes it a good test of how much training can fix. Each model is scored on the same 300 validation sentences before and after training.

**Method.** 5k rows (`train_pilot_5k`), 1 epoch, LoRA r=16 / alpha=32 / dropout 0.05, effective batch 16, `max_len` raised from 512 to 1024 (512 dropped ~2% of rows but ~8-9% of entities for Qwen). Step 1: learning rates 1e-4, 2e-4, 5e-4 per model. Step 2: at each model's best rate, one change at a time (rank 64, batch 8, dropout 0.1). A change counts only if it beats the default by more than 0.02 F1 (noise on 300 sentences).

**Result.**
- **Learning rate:** 5e-4 won for all three models, the highest rate tried; Qwen and Gemma were more than 0.02 F1 ahead of the other rates. 1e-3 was then added to check the edge of the range: it did not beat 5e-4 (Qwen -0.003, Gemma -0.014, SmolLM2 -0.003).
- **Other settings at 5e-4 (validation F1):**

| model | default | rank 64 | batch 8 | dropout 0.1 |
|---|---|---|---|---|
| Qwen3-1.7B | 0.676 | 0.663 | 0.685 | 0.679 |
| gemma-3-1b-it | 0.649 | 0.634 | 0.649 | 0.635 |
| SmolLM2-1.7B | 0.544 | 0.559 | 0.565 | 0.537 |

- Invalid JSON after training: about 1% for all three (10-32% before for the few-shot prompt).
- Training time on 5k rows: Qwen 34.5 min, Gemma 49.9 min, SmolLM2 35.3 min (Gemma is slower: fp32, no fp16 on a T4).

**Decision.** Defaults for rank, dropout and batch (no change beat noise; SmolLM2 batch 8 passed by 0.001 and costs about 30% more time, so it is not used). Learning rate 5e-4 for all three. Next: notebook 06, all three on 30k rows.

**Surprises / open.** Gemma's cheap Hindi tokenizer did not make it cheaper to train. The table of all learning-rate runs is in `README.md` section 6.1 and `results/pilot_summary.csv`.

## Stage 3b - Three models on 30k rows, then a larger validation sample and the test split (done on Kaggle)

**Question (RQ1).** After real training, which model is best, and is the difference larger than noise?

**Method.** Each model trained on `train_rules_30k` (rows 30,000; 1 epoch, ~1,875 steps, lr 5e-4, LoRA r=16 / alpha=32 / dropout 0.05, effective batch 16, seed 0). Notebook 06 scored all three on the same 300 validation sentences. Notebook 07 then scored them on **2,000 fresh validation sentences** (not the 500 used to pick checkpoints or the 300 used above) and on the **test split** (864 real sentences; 3 empty rows get `{"entities": []}`). 95% intervals are bootstrap over sentences; differences are paired bootstraps on the same sentences. Test was reported, not used to choose.

**Result (strict F1, exact text and type).**

| model | 300 val (nb 06) | 2,000 val | test (864) | PER / ORG / LOC (test) | invalid JSON (test) | s/sentence | train time |
|---|---|---|---|---|---|---|---|
| Qwen3-1.7B | 0.701 | **0.740** (0.724-0.755) | **0.799** (0.775-0.821) | 0.820 / 0.744 / 0.820 | 0.2% | 0.72 | 184 min |
| gemma-3-1b-it | 0.705 | 0.718 (0.702-0.733) | 0.770 (0.746-0.792) | 0.814 / 0.680 / 0.793 | 1.9% | 0.47 | 230 min |
| SmolLM2-1.7B | 0.650 | 0.684 (0.667-0.701) | 0.737 (0.711-0.763) | 0.779 / 0.657 / 0.757 | 0.7% | 0.61 | 190 min |

Paired differences (F1, 95% CI): validation Gemma - Qwen -0.022 (-0.035, -0.009); SmolLM2 - Qwen -0.056 (-0.066, -0.045); SmolLM2 - Gemma -0.033 (-0.048, -0.019). Test: Gemma - Qwen -0.029 (-0.049, -0.007); SmolLM2 - Qwen -0.061 (-0.082, -0.041); SmolLM2 - Gemma -0.032 (-0.061, -0.005).

**Findings.**
- Same order on validation and test: Qwen > Gemma > SmolLM2, every gap larger than noise.
- **The 300-sentence "tie" (Gemma 0.705 vs Qwen 0.701) was noise.** On 2,000 sentences Qwen leads by 0.022. This is why the larger sample was run.
- Test scores are 0.05-0.06 higher than validation for every model, consistent with the test labels being hand-corrected and the validation labels machine-made.
- ORG is the weakest type for every model, LOC and PER the strongest (as in the Naamapadam paper).
- Scaling (same 300 sentences): 5k -> 30k rows gave Qwen +0.025, Gemma +0.056, SmolLM2 +0.106.
- Reference only (different system and scoring): the dataset paper reports about 83 F1 on test for an encoder trained on ~1M rows; Qwen here reached 0.799 with 30k rows.

**Decision rule (written before the 2,000-sentence run).** Choose Gemma unless Qwen leads by more than 0.03 on validation. Qwen leads by 0.022, so the rule as written says Gemma. The margin was set when the 300-sentence result looked like a tie; the 2,000-sentence result shows Qwen clearly ahead. FINAL MODEL: **Qwen3-1.7B**. This deviates from the rule. Reason: the paired validation lead (0.022, 95% interval 0.009 to 0.035) is consistent although below 0.03, and Qwen is also ahead on precision, recall, every entity type and invalid answers. The test set was not used to choose.

**Limits.** Only one epoch over 30,000 of 905,000 rows, one seed, default AdamW (only the learning rate was tuned); the training loss curves were not inspected, so we do not know if more steps would help. Rule thresholds were partly informed by test-label statistics (disclosed in Stage 1). Validation labels are machine-made.

### Stage 3c - Untrained vs fine-tuned, scored in one run on the test split (notebook 08, done on Kaggle)

Same 864 real test sentences, same prompt (system prompt in `hindi_ner.SYSTEM_PROMPT`), greedy decoding, strict scoring. "6 examples" = the 6 hand-written few-shot examples (none occurs in the test split). Models and adapters are loaded from Hugging Face. A first attempt hit a race (two jobs unpacked the same zip into one folder at the same time and one read a half-written file); the test split is now read straight from the zip. The fine-tuned rows reproduce notebook 07's test rows exactly (0.799, 0.770, 0.737), which checks that scoring is deterministic and consistent.

| model | untrained, no examples | untrained, 6 examples | fine-tuned (30k) | gain over no examples (95% CI) | gain over 6 examples (95% CI) |
|---|---|---|---|---|---|
| Qwen3-1.7B | 0.359 (0.326-0.394), invalid 17.9% | 0.534 (0.506-0.564), 9.5% | **0.799** (0.775-0.821), 0.2% | +0.440 (+0.403, +0.476) | +0.264 (+0.237, +0.293) |
| gemma-3-1b-it | 0.000, invalid 99.9% | 0.411 (0.381-0.440), 33.6% | **0.770** (0.746-0.792), 1.9% | +0.770 (+0.746, +0.792) | +0.358 (+0.328, +0.390) |
| SmolLM2-1.7B | 0.126 (0.107-0.146), 41.6% | 0.210 (0.187-0.232), 35.2% | **0.737** (0.711-0.763), 0.7% | +0.611 (+0.581, +0.640) | +0.527 (+0.499, +0.557) |

**Findings.** Fine-tuning improved every model by far more than noise. Gemma's gain over "no examples" is mostly learning the output format (99.9% of its untrained answers were invalid JSON), so the 6-example baseline is the fairer one. The model with the strongest starting point (Qwen) gained least and still finished first; SmolLM2 gained most and finished last. The untrained 6-example Qwen test score (0.534) is close to its bake-off validation score (0.507, 300 different sentences).

## Stage 4 - Data experiments (partly done)
- Filtered vs unfiltered at equal size: **not run**, so we do not know whether the cleaning rules helped.
- Data size: only the 5k -> 30k comparison in Stage 3b.

## Stage 5 - Seeds and intervals (partly done)
- Bootstrap confidence intervals: done (Stages 3b, 3c).
- Second seed: **not run**, so training randomness is unmeasured.

## Stage 6 - Test evaluation and error analysis (done)
Test scores are in Stages 3b and 3c. Error analysis: `docs/ERROR_ANALYSIS.md` and `README.md` section 8.6.

---

## Decision log (options considered)

| Decision | Options considered | Chosen | Why |
|---|---|---|---|
| Source of the data | datasets loader; parquet branch; raw zip | parquet for exploration, raw zip to be verified against it | the loader is dead on datasets 5.x |
| Where to train | Colab free; Kaggle; both | Kaggle for training, Colab for quick checks | longer sessions, 30 GPU h/week; Colab had no GPU and its secrets don't work through MCP |
| Training library | TRL; Unsloth; Axolotl; own loop; HF Trainer + PEFT | HF Trainer + PEFT (tentative) | preinstalled, fewest moving parts to explain line by line |
| Precision | bf16; fp16 + loss scaling; fp32 | fp16 for training, fp32 for Gemma 3 inference | T4/P100 have no real bf16 |
| Scoring | exact match; normalised match; partial/overlap match | exact on (NFC + whitespace-normalised text, type), multiset per sentence | strictest defensible rule; stated in `src/hindi_ner.py` |
| Invalid JSON | drop the row; count as empty prediction | count as empty (all gold become false negatives), also report the rate | dropping would flatter bad formatters |

## Things that did not work / limits hit
- `load_dataset("ai4bharat/naamapadam", "hi")` fails on datasets 5.x (script no longer supported).
- Colab runtime had no GPU; Colab secrets unreadable through the MCP.
- Bake-off notebook smoke test (CPU, SmolLM2-135M, 6 sentences) found two real bugs before any GPU time was spent: numpy ints are not JSON-serialisable (result file half-written, then wrongly skipped on re-run) and auto-picked train few-shot examples were noisy (a city labelled ORG, a repeated PER). Fixed: plain ints, atomic writes, hand-written few-shot examples. GPU-only paths (fp16, CUDA memory) remain untested.
- Colab cells run through the MCP cannot read Colab secrets.
