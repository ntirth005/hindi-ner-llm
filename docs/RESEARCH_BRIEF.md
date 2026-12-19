# Research brief - decisions grounded in sources before training

Written 2026-12-16. Six questions, each answered from sources that were opened and read.
Marking: **[read]** = text read directly; **[partial]** = only part of the page read verbatim, rest machine-summarised (verify before quoting in the README); **[search only]** = seen in search results, not opened (do not cite as evidence yet).

Each section ends with **-> Decision** (what changes in our pipeline) and **Would change if** (the result that would overturn it).

---

## Q1. What does the dataset's own paper tell us?
Source: Mhaske et al., *Naamapadam: A Large-Scale Named Entity Annotated Data for Indic Languages*, ACL 2023 - https://ar5iv.labs.arxiv.org/html/2212.10168 **[read]** (arXiv version; may differ from the ACL camera-ready).

- **How train was built (Sec. 3).** English side of the Samanantar parallel corpus tagged with `dslim/bert-base-NER`; PER/LOC/ORG kept, MISC dropped; labels projected with Awesome-align (fine-tuned); the projected span is "the minimal span of Indic words that encompass all the aligned Indic words". Sentences are then filtered by an alignment-quality score (top "30-40%" kept, Sec. 3.4). For Hindi, Table 11 shows 10M unfiltered -> 999K filtered (~10%), which does not match the 30-40% rule; the paper does not explain the gap.
- **How test was built (Sec. 3.5, Sec. 4).** Annotators "had to verify if the projected NER annotations were correct and rectify" them, following "the CoNLL 2003 annotation guidelines". So **test = projected labels, hand-corrected by native-speaker volunteers.** This is consistent with what we found (357 validation sentences also in test, with 56% identical tags): test appears to be drawn from the same projected pool. The paper says nothing about how validation was built or about overlap.
- **Label quality.** Projection F1 on a 50-sentence Hindi sample: 90.32 (Awesome-align), Table 2. Inter-annotator agreement on test, Hindi: F1 93.60, Cohen's kappa 0.9536 (Table 4). The human test labels themselves disagree ~6% between annotators, so **~94 F1 is a practical ceiling** for anyone.
- **Most common error: boundary errors** (Sec. 6.3, for their model). Projection adds extra words when alignments are one-directional (Sec. 3.2). This matches our long-span rule and my original Stage 1 prediction (boundary errors first), not my 60-row count.
- **Honorifics.** No rule stated. One example ("Shri Ravi Shankar Prasad", Appendix C) shows a projected span that includes the honorific. Our count of the test labels (88% excluded) is the only evidence of the human convention.
- **Reference scores, Hindi test (Tables 5-7, 10).** Encoders trained on the full projected data: mBERT 82.69 ± 0.45; IndicNER (multilingual) 82.93 ± 0.47 (Table 6) / 83.27 (Table 7: PER 82.31, LOC 89.37, ORG 74.03). Zero-shot mBERT: 71.77. The paper has internal inconsistencies (Table 6 vs Table 7; Sec. 6.1 says 75.96 for zero-shot vs 71.77 in Table 5).
- **Dataset-card check, new discrepancy to verify:** the paper says roughly 1% of no-entity sentences are kept (Sec. 3.4), but 9.6% of Hindi train rows have no entity in the data (`results/stage1_data_analysis.txt`). Needs a careful reread of what "1%" refers to before reporting.

**-> Decision.** (1) Use IndicNER's ~83 F1 (encoder, ~1M rows) as an external reference point, not a target: a 1B generative model trained on ~30k rows on a T4 is not expected to reach it, and the README should say so. (2) Expect ORG to be the weakest type (74 F1 for IndicNER) and LOC the strongest. (3) Keep the long-span DROP rule: the paper names boundary errors from extra aligned words as the main failure mode.
**Would change if** our base model already scores close to 80 on validation, which would make the gap to IndicNER the main story.

---

## Q2. How should we handle noisy labels?
Sources: Ding et al., *Towards DS-NER: Unveiling and Addressing Latent Noise in Distant Annotations* - https://arxiv.org/html/2505.12454v1 **[partial]**; Si et al., CENSOR, *Improving the Robustness of Distantly-Supervised NER* - https://arxiv.org/html/2311.08010v3 **[partial]**; Northcutt et al., *Confident Learning* - https://arxiv.org/abs/1911.00068 **[read, abstract only]**; Arpit et al., *A Closer Look at Memorization in Deep Networks* - https://arxiv.org/abs/1706.05394 **[read, abstract only]**. Could not read: ACL Findings 2024.329 (connection reset twice).

| Method | Idea | Extra model? | Clean set? | Fits a free T4 + 1B generative model? |
|---|---|---|---|---|
| Small-loss selection (CENSOR Sec. 3.3: "We regard small-loss samples as clean samples for training"; Arpit: networks "prioritize learning simple patterns first") | examples the model fits with low loss are more likely clean | no | no | **yes**: one scoring pass with the pilot model |
| Noisy Positive Elimination (Ding et al.) | prune entities the model is not confident in, re-done each epoch; drops Confident Learning's cross-validation | no (single model) | no | partly: built for encoder taggers with per-token probabilities; would need adapting to label-string log-probs |
| Confident Learning (Northcutt) | estimate the noisy-vs-true label joint from out-of-sample probabilities, prune | yes (k-fold) | no | **no**: k training runs |
| CENSOR (full) | uncertainty-aware teacher + two students exchanging small-loss samples | yes (~4 networks, ~4x time) | no | **no** |

All of this evidence is English and encoder-based; nothing shows it transfers to a generative model on Hindi.

**-> Decision.** Keep the transparent rules (frozen) and add **one** data-driven arm: **loss-based filtering** with the pilot model (score each candidate row's answer loss, drop the highest-loss X%). Ablation arms at equal size: no filter / rules / loss-filter. This is the cheapest literature-backed method and fits one extra scoring pass.
**Would change if** the pilot's per-row loss does not separate the rows our rules flag from the rest (then the loss signal is not tracking label noise here).

---

## Q3. Output format for generative NER
Sources: *Assessment of Generative Named Entity Recognition in the Era of LLMs* - https://arxiv.org/html/2601.17898 **[partial]**; GNER, *Rethinking Negative Instances for Generative NER* - https://arxiv.org/html/2402.16602v2 **[partial]**.

- Five formats compared with LoRA on 3B-9B models (none under 2B), English data (Table 3). Flat-NER averages: inline bracketed 91.91, inline XML 91.71, **occurrence JSON (list of text+label in order) 91.17**, category JSON 90.78, **offset JSON (character positions) 53.91**. JSON lists cost only ~0.5-0.7 F1 against inline formats on flat NER; asking for character offsets is catastrophic.
- Their setup: LoRA r=256, alpha=512, all linear modules, lr 2e-5, cosine, 2 epochs, single runs (Sec. 3.1).
- GNER (Flan-T5-large 780M, Table 1): adding non-entity context to the target raised F1 from 59.0 to 61.8 in a preliminary study. Its output format is token-level `word(label)`, so this does not transfer directly to our JSON list.

**-> Decision.** The required format (`{"entities":[{"text","type"}]}`) is essentially the "occurrence JSON" family, which the evidence says is fine; **no offsets**, which is good. Keep entities **in sentence order**. **Keep sentences with no entities in training at their natural rate** (target `{"entities": []}`): the model must learn when to say nothing, and GNER is weak support for keeping negative information. We cannot switch to an inline format because the task fixes the output.
**Would change if** the pilot shows many duplicated or out-of-order entities; then add a rule to the target (e.g. explicit order) and recheck.

---

## Q4. LoRA settings for a ~1B model
Sources: Biderman et al., *LoRA Learns Less and Forgets Less* - https://arxiv.org/html/2405.09673 **[partial]**; Lee et al., *Learning Rate Matters: Vanilla LoRA May Suffice for LLM Fine-tuning* - https://arxiv.org/html/2602.04998 **[partial]**; Hugging Face PEFT LoRA guide - https://huggingface.co/docs/peft/developer_guides/lora **[partial]**.

- **Targets.** "it has become best practice to target all transformer modules" (Biderman Sec. 2); attention-only underperformed MLP and all (Sec. 4.7, summary-derived). PEFT: `target_modules="all-linear"` applies LoRA to all linear layers except the output head.
- **Alpha.** Biderman use alpha = 2r ("as known to be best practice", citing Raschka 2023), i.e. a constant scale of 2. PEFT's default scale is alpha/r.
- **Rank.** Ranks 16-64 lag full fine-tuning on hard code/math tasks (Biderman Sec. 4.1, Llama-2-7B). NER-as-JSON is a much narrower task; no source tests rank on NER at 1B.
- **Learning rate is the lever that matters.** Lee et al. (tested on Qwen3-0.6B and Gemma-3-1B, among others): "once learning rates are properly tuned, all methods achieve similar peak performance (within 1-2%)". Qwen3-0.6B r=128: flat from 2e-6 to 6e-4, collapses at 2e-3 (Table 2). Gemma-3-1B r=128: LoRA best around 2e-4 at batch 16 (Table 1, summary-derived). Batch size should stay small-to-medium.

**-> Decision.** LoRA on `all-linear`, **r=16, alpha=32** (scale 2), dropout 0.05, batch 16 (via gradient accumulation), cosine schedule, short warmup. **Tune the learning rate in the pilot**: {1e-4, 2e-4, 5e-4}, pick on validation, then freeze. Do not sweep rank (no evidence it matters for this task at this size; budget goes to LR).
**Would change if** validation loss plateaus high at all three LRs (then try r=64).

---

## Q5. Which small model understands Hindi best?
Sources: Llama-3.2-1B-Instruct model card - https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct **[read]**; Qwen3 technical report - https://arxiv.org/html/2505.09388v1 **[partial]**; Gemma 3 technical report - https://arxiv.org/html/2503.19786 **[partial]**; *Benchmarking Hindi LLMs* - https://arxiv.org/html/2508.19831v1 **[read]** (no model under 2B tested).

| Evidence | Llama-3.2-1B | Gemma-3-1B | Qwen3-0.6B | Qwen2.5-1.5B | Qwen3-1.7B |
|---|---|---|---|---|---|
| Hindi officially supported | **yes** (card) | not stated per size | Qwen3: 119 languages (Hindi listed per a table we did not verify) | - | same as Qwen3 |
| **Hindi** MMLU, 5-shot (card) | **33.5** (chance = 25) | - | - | - | - |
| Multilingual MMLU (MMMLU), base models (Qwen3 report Table 8) | - | 26.57 | 50.16 | 60.27 | 63.27 |
| INCLUDE (multilingual), base (Table 8) | - | 25.62 | 34.26 | 39.55 | 45.57 |
| Hindi tokens/word (we measured) | not yet (gated) | not yet (gated) | 4.46 | 4.46 | 4.46 |

Gemma 3: "We also increase the amount of multilingual data"; tokenizer "more balanced for non-English languages" (262k vocab) - but no Hindi number for the 1B. Only Llama has a Hindi-specific number, and 33.5 is close to chance.

**This contradicts my earlier prior** (Gemma likeliest best). On the multilingual evidence available, **the Qwen family is clearly strongest at this size**, Gemma-3-1B is weakest, and Llama-3.2-1B is the only one that claims Hindi but scores weakly. None of these benchmarks are NER; NER needs copying spans and recognising names more than world knowledge. The cost side still favours Gemma/Llama tokenizers (to be measured).

**Correction after the bake-off:** Qwen3-1.7B has 1.72B unique parameters; the Hub's 2.03B counts its tied embedding twice, so it is eligible. In the bake-off it led clearly (few-shot F1 0.507 vs 0.378-0.391 for the next four). See LAB_NOTEBOOK Stage 2.

**-> Decision (pre-bake-off).** Bake-off finalists ordered by prior evidence: Qwen2.5-1.5B-Instruct, Qwen3-0.6B, Llama-3.2-1B-Instruct, Gemma-3-1b-it; Qwen3-1.7B as a labelled reference only (2.03B weights). The bake-off + pilot still decide.
**Would change if** the bake-off shows Llama or Gemma ahead on validation F1, which would mean multilingual knowledge benchmarks do not predict Hindi NER.

---

## Q6. How to score and how to tell real gains from noise
Sources: Berg-Kirkpatrick, Burkett & Klein, *An Empirical Investigation of Statistical Significance in NLP*, EMNLP 2012 - https://aclanthology.org/D12-1091/ **[search only]**; *Please, Don't Forget the Difference and the Confidence Interval...* - https://arxiv.org/pdf/2205.11134 **[search only]**; CoNLL exact-match definition via the NER survey https://arxiv.org/pdf/1910.11470 **[search only]**.

- CoNLL-style exact match: a prediction counts only if the entity text and type match the gold exactly; micro-averaged F1 is the standard. Our scorer follows this, matching on text (the task gives no offsets) after NFC + whitespace normalisation, with multiset matching for duplicates.
- Paired bootstrap over test sentences is the standard significance method for NLP comparisons; reporting the difference with a confidence interval is preferred over a bare "significant / not".

**-> Decision.** Add a **paired bootstrap of the F1 difference** (fine-tuned minus base, same resampled sentences), reported as a 95% CI, alongside per-system CIs and two seeds. Note the ~94 F1 inter-annotator ceiling (Q1) when interpreting.
**To do before citing:** open and read Berg-Kirkpatrick 2012 and 2205.11134.

---

## What changed because of this research
1. Model prior flipped from Gemma to Qwen (Q5); the bake-off order and my Stage 2 prediction are updated.
2. Training config now has sources: all-linear LoRA, alpha = 2r, LR tuned in the pilot (Q4).
3. Ablation gains a literature-backed arm: loss-based (small-loss) filtering (Q2).
4. Entity-less rows stay in training (Q3); JSON format confirmed as reasonable, offsets avoided (Q3).
5. Realistic expectations set: IndicNER ~83 F1 as an external reference, ~94 F1 annotator ceiling, ORG hardest (Q1).
6. New dataset-card discrepancy to verify (1% vs 9.6% no-entity rows) (Q1).
7. Paired bootstrap of the difference added to evaluation (Q6).
