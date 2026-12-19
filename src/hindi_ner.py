"""hindi_ner.py - shared utilities for the Hindi NER (naamapadam) project.

Contents
  * BIO -> entity spans -> required JSON string
  * strict output parser + entity-level scorer (matching rules documented below)
  * bootstrap confidence intervals
  * prompt building (zero-shot / few-shot) and batched greedy generation

Scoring rules (these are the rules reported in the README):
  1. Entity = (text, type). `text` is the entity tokens joined with a single space,
     exactly the string the model must copy from the sentence.
  2. Both sides are normalised with Unicode NFC and whitespace-collapsing only.
     No lower-casing, no punctuation stripping, no partial credit.
  3. Matching is exact on (normalised text, type) and is a MULTISET match per
     sentence: a predicted entity can match at most one gold entity, so a repeated
     prediction that the gold side lacks counts as a false positive.
  4. Precision/recall/F1 are micro-averaged over the whole split, per type and overall.
  5. An output that is not valid JSON in the required schema is scored as an empty
     prediction (all gold entities of that row become false negatives). It is also
     counted and reported separately as the invalid-output rate.
"""
import json
import re
import time
import unicodedata
from collections import Counter

import numpy as np

LABELS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]
TYPES = ("PER", "ORG", "LOC")

SYSTEM_PROMPT = (
    "You are a named entity recognition system for Hindi. Find every person (PER), "
    "organisation (ORG) and location (LOC) in the sentence. Copy each entity's text "
    "exactly as it appears in the sentence, with the same spacing. Reply with only a "
    'JSON object of the form {"entities": [{"text": "...", "type": "PER|ORG|LOC"}]} '
    'and nothing else. If the sentence has no entities reply {"entities": []}.'
)


# ----------------------------------------------------------------------------------
# BIO <-> entities <-> JSON
# ----------------------------------------------------------------------------------
def bio_to_entities(tokens, tags):
    """BIO tags (ints indexing LABELS, or strings) -> list of entity dicts.

    A stray I-X with no open X entity starts a new entity (standard lenient reading).
    """
    tags = [LABELS[t] if isinstance(t, (int, np.integer)) else t for t in tags]
    ents, cur = [], None
    for i, (tok, tag) in enumerate(zip(tokens, tags)):
        if tag == "O":
            if cur:
                ents.append(cur)
                cur = None
            continue
        prefix, etype = tag.split("-", 1)
        if prefix == "B" or cur is None or cur["type"] != etype:
            if cur:
                ents.append(cur)
            cur = {"type": etype, "start": i, "end": i + 1, "toks": [tok]}
        else:
            cur["end"] = i + 1
            cur["toks"].append(tok)
    if cur:
        ents.append(cur)
    return [
        {"text": " ".join(e["toks"]), "type": e["type"], "start": e["start"], "end": e["end"]}
        for e in ents
    ]


def entities_to_json(entities):
    """Gold/target string in the exact required format (Hindi kept as UTF-8)."""
    return json.dumps(
        {"entities": [{"text": e["text"], "type": e["type"]} for e in entities]},
        ensure_ascii=False,
    )


def sentence_of(tokens):
    return " ".join(tokens)


# ----------------------------------------------------------------------------------
# Parsing model output
# ----------------------------------------------------------------------------------
def _validate_schema(obj):
    if not isinstance(obj, dict) or set(obj.keys()) != {"entities"}:
        return None
    ents = obj["entities"]
    if not isinstance(ents, list):
        return None
    out = []
    for e in ents:
        if not isinstance(e, dict) or set(e.keys()) != {"text", "type"}:
            return None
        if not isinstance(e["text"], str) or not e["text"].strip():
            return None
        if e["type"] not in TYPES:
            return None
        out.append({"text": e["text"], "type": e["type"]})
    return out


def _first_json_object(s):
    """Return the first balanced {...} substring of s, or None."""
    start = s.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for j in range(start, len(s)):
            c = s[j]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            elif c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return s[start : j + 1]
        start = s.find("{", start + 1)
    return None


def parse_output(text, lenient=False):
    """-> (entities or None, status).  status in {"ok", "recovered", "invalid"}.

    strict  (lenient=False): the WHOLE output (after strip) must be the JSON object.
    lenient (lenient=True) : if strict fails, take the first balanced {...} object
                             (handles ```json fences / chatty prefixes) -> "recovered".
    """
    s = text.strip()
    try:
        ents = _validate_schema(json.loads(s))
        if ents is not None:
            return ents, "ok"
    except Exception:
        pass
    if lenient:
        frag = _first_json_object(s)
        if frag:
            try:
                ents = _validate_schema(json.loads(frag))
                if ents is not None:
                    return ents, "recovered"
            except Exception:
                pass
    return None, "invalid"


# ----------------------------------------------------------------------------------
# Scoring
# ----------------------------------------------------------------------------------
def norm(t):
    return " ".join(unicodedata.normalize("NFC", t).split())


def _per_sentence_counts(gold, pred):
    """gold/pred: lists of {"text","type"} -> {type: (tp, fp, fn)}."""
    g = Counter((norm(e["text"]), e["type"]) for e in gold)
    p = Counter((norm(e["text"]), e["type"]) for e in (pred or []))
    res = {}
    for t in TYPES:
        gt = Counter({k: v for k, v in g.items() if k[1] == t})
        pt = Counter({k: v for k, v in p.items() if k[1] == t})
        tp = sum((gt & pt).values())
        res[t] = (tp, sum(pt.values()) - tp, sum(gt.values()) - tp)
    return res


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": float(p), "recall": float(r), "f1": float(f), "tp": int(tp), "fp": int(fp), "fn": int(fn)}


def count_matrix(golds, preds):
    """-> int array [n_sentences, 3 types, 3 (tp, fp, fn)] (used by score + bootstrap)."""
    m = np.zeros((len(golds), len(TYPES), 3), dtype=np.int64)
    for i, (g, p) in enumerate(zip(golds, preds)):
        c = _per_sentence_counts(g, p)
        for j, t in enumerate(TYPES):
            m[i, j] = c[t]
    return m


def prf_from_matrix(m):
    tot = m.sum(axis=0)  # [3 types, 3]
    out = {t: _prf(*tot[j]) for j, t in enumerate(TYPES)}
    out["overall"] = _prf(*tot.sum(axis=0))
    return out


def score(golds, preds):
    """golds: list of entity lists; preds: list of entity lists (None => invalid => empty)."""
    return prf_from_matrix(count_matrix(golds, preds))


def bootstrap_ci(golds, preds, n_boot=1000, seed=0, alpha=0.05):
    """Percentile bootstrap over sentences. -> {key: (lo, hi)} for F1 of each type + overall."""
    m = count_matrix(golds, preds)
    rng = np.random.default_rng(seed)
    n = len(m)
    keys = list(TYPES) + ["overall"]
    draws = {k: [] for k in keys}
    for _ in range(n_boot):
        r = prf_from_matrix(m[rng.integers(0, n, n)])
        for k in keys:
            draws[k].append(r[k]["f1"])
    return {k: (float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))) for k, v in draws.items()}


# ----------------------------------------------------------------------------------
# Prompting + generation
# ----------------------------------------------------------------------------------
# Fixed chat-template kwargs used in BOTH training and inference.
#  - enable_thinking=False: Qwen3 would otherwise emit a <think> block.
#  - date_string: Llama 3.2's template inserts TODAY's date into the system prompt; pin it so the prompt
#    is identical on every day the code runs. Templates that do not use a kwarg ignore it.
CHAT_KW = {"enable_thinking": False, "date_string": "26 Jul 2024"}


def build_messages(sentence, shots=()):
    """Chat messages. shots = [(sentence, json_string), ...]; empty => zero-shot."""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for s, j in shots:
        msgs += [{"role": "user", "content": s}, {"role": "assistant", "content": j}]
    msgs.append({"role": "user", "content": sentence})
    return msgs


def pick_dtype(model_id):
    """bf16 only on compute capability >= 8.0. On T4/P100 (no real bf16) use fp16,
    except Gemma 3 which overflows in fp16 -> fp32. (torch.cuda.is_bf16_supported()
    returns True on T4 via emulation, so it is NOT used.)"""
    import torch

    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    if not torch.cuda.is_available():
        return torch.float32
    return torch.float32 if "gemma" in model_id.lower() else torch.float16


def load_causal_lm(model_id, dtype):
    """from_pretrained with the dtype kwarg that this transformers version understands
    ('dtype' from 4.56, 'torch_dtype' before; an unknown kwarg can be silently ignored -> fp32)."""
    import torch
    import transformers
    from transformers import AutoModelForCausalLM

    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    key = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"
    model = AutoModelForCausalLM.from_pretrained(model_id, **{key: dtype})
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    assert next(model.parameters()).dtype == dtype, f"model loaded as {next(model.parameters()).dtype}, wanted {dtype}"
    return model


def load_model(model_id):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    dtype = pick_dtype(model_id)
    model = load_causal_lm(model_id, dtype).eval()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return model, tok, dtype


def generate_batch(model, tok, messages_list, max_new_tokens=384, batch_size=16):
    """Greedy decoding. Returns (outputs in input order, seconds, peak GPU GB)."""
    import torch

    texts = [
        tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, **CHAT_KW)
        for m in messages_list
    ]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    outs = [None] * len(texts)
    # decoder-only batched generation REQUIRES left padding; enforce it here (restored on exit)
    # so no caller can get it wrong (the training tokenizer pads on the right).
    old_side, tok.padding_side = tok.padding_side, "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.time()
    i, bs = 0, batch_size
    while i < len(order):
        idx = order[i : i + bs]
        enc = tok([texts[k] for k in idx], return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        try:
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs == 1:
                raise
            bs = max(1, bs // 2)
            continue
        dec = tok.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
        for k, d in zip(idx, dec):
            outs[k] = d
        i += len(idx)
    tok.padding_side = old_side
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    secs = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    return outs, secs, peak


def token_stats(tok, sentences):
    n = np.array([len(tok(s, add_special_tokens=False)["input_ids"]) for s in sentences])
    w = np.array([len(s.split()) for s in sentences])
    return {"tok_per_sent": float(n.mean()), "tok_per_word": float(n.sum() / w.sum())}


# ----------------------------------------------------------------------------------
# Data helpers (validation sample + few-shot selection; no test labels are ever used)
# ----------------------------------------------------------------------------------
# Hand-written few-shot examples (NOT taken from the dataset): the machine-labelled train rows
# proved too noisy to use as demonstrations (e.g. a city labelled ORG, a repeated PER).
# Tokenisation style mirrors the dataset (punctuation separated by spaces).
HAND_SHOTS = [
    ("प्रधानमंत्री नरेंद्र मोदी ने सोमवार को दिल्ली में नई योजना की घोषणा की ।", [("नरेंद्र मोदी", "PER"), ("दिल्ली", "LOC")]),
    ("टाटा मोटर्स ने पुणे में अपना नया संयंत्र शुरू किया ।", [("टाटा मोटर्स", "ORG"), ("पुणे", "LOC")]),
    ("इस बार बारिश के कारण फसल को काफी नुकसान हुआ है ।", []),
    ("रिज़र्व बैंक ऑफ इंडिया की रिपोर्ट के अनुसार महंगाई दर घटी है ।", [("रिज़र्व बैंक ऑफ इंडिया", "ORG")]),
    ("यह ट्रेन जयपुर से अहमदाबाद तक जाती है ।", [("जयपुर", "LOC"), ("अहमदाबाद", "LOC")]),
    ("सचिन तेंदुलकर का जन्म मुंबई में हुआ था ।", [("सचिन तेंदुलकर", "PER"), ("मुंबई", "LOC")]),
]


def hand_shots():
    return [(s, entities_to_json([{"text": t, "type": ty} for t, ty in ents])) for s, ents in HAND_SHOTS]


PUNCT_RE = re.compile(r"^[\W_]+$")


def pick_shots(pool_rows, exclude_sentences, seed=0):
    """5 few-shot examples from the TRAIN pool: one PER-only, one ORG-only, one LOC-only,
    one mixed-type, one with no entities. Short sentences, short clean-looking entities.
    Deterministic for a given seed. pool_rows: iterable of (tokens, tag_ids)."""
    import random

    rng = random.Random(seed)
    rows = list(pool_rows)
    rng.shuffle(rows)
    want = {"PER": None, "ORG": None, "LOC": None, "MIXED": None, "NONE": None}
    for tokens, tags in rows:
        if all(v is not None for v in want.values()):
            break
        s = sentence_of(tokens)
        if s in exclude_sentences or not (8 <= len(tokens) <= 25):
            continue
        ents = bio_to_entities(tokens, tags)
        if any(len(e["text"].split()) > 4 or PUNCT_RE.match(e["text"]) for e in ents):
            continue
        types = {e["type"] for e in ents}
        if not ents:
            key = "NONE"
        elif len(ents) > 3:
            continue
        elif len(types) == 1:
            key = next(iter(types))
        else:
            key = "MIXED"
        if want[key] is None:
            want[key] = (s, entities_to_json(ents))
    missing = [k for k, v in want.items() if v is None]
    if missing:
        raise RuntimeError(f"could not find few-shot examples for {missing}")
    # fixed, mixed order so the last shot is not always the same type
    return [want[k] for k in ("PER", "LOC", "NONE", "ORG", "MIXED")]
