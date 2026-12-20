# Model bake-off in full

Summary: [section 4 of the README](../README.md#4-models-considered-bake-off). Paths below are from the repository root.

The Stage 2 bake-off (`notebooks/01_model_bakeoff.ipynb`, `src/bakeoff.py`) evaluates 7 `<2B`-parameter base models on a fixed, leak-free sample of **`300` validation sentences** (`N_EVAL = 300`, `SEED = 0`, excluding any sentence present in `test` and deduplicated). Every model runs under the exact same prompt, few-shot demonstrations, tokenization pipeline, and strict exact-match scorer.

## A.1 Exact system prompt (`src/hindi_ner.py`)

```text
You are a named entity recognition system for Hindi. Find every person (PER), organisation (ORG) and location (LOC) in the sentence. Copy each entity's text exactly as it appears in the sentence, with the same spacing. Reply with only a JSON object of the form {"entities": [{"text": "...", "type": "PER|ORG|LOC"}]} and nothing else. If the sentence has no entities reply {"entities": []}.
```

## A.2 Exact few-shot Demonstrations (`HAND_SHOTS`, `SHOT_MODE = "hand"`)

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

## A.3 Shared tokenization & Chat-Template State (Identical Across All Models)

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

## A.4 Bake-off results (`results/bakeoff_result.csv`)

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
- `ORG` was the hardest entity type for most models.
