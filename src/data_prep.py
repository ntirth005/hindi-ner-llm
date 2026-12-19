"""data_prep.py - Stage 2 data: builds every training / validation file used for fine-tuning.

Usage:  python3 src/data_prep.py --out data/processed [--raw-dir raw_naamapadam] [--seed 0]

Steps (each one's row count is recorded in stats.json and in the dataset card):
  validation_clean = validation - rows whose sentence is in test (exact or letters-only match) - near-duplicates
  train pool "none" = train - empty - rows whose sentence is in test - rows whose sentence is in validation
                      - near-duplicates (letters-only key, first occurrence kept)
  train pool "rules" = pool "none" - rows hit by a DROP rule, then FIX rules applied     (src/data_rules.py)
Outputs (JSONL, one row per sentence):
  train_rules_30k.jsonl  main training set (and the "rules" ablation arm)
  train_none_30k.jsonl   ablation arm: same size, no rule filtering (still de-duplicated and leak-free)
  train_loss_candidates_40k.jsonl  pool for the loss-filter arm (score with the pilot model, keep the lowest-loss 30k)
  train_pilot_5k.jsonl   pilot runs (subset drawn from the rules pool)
  validation_clean.jsonl checkpoint / model / learning-rate selection. Never test.
No test sentence can appear in any output: this is asserted at the end.
"""
import argparse
import hashlib
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(__file__))
import data_rules as R  # noqa: E402
from data_analysis import load_raw, n_alnum  # noqa: E402
from hindi_ner import bio_to_entities, entities_to_json  # noqa: E402

SIZES = {"main": 30000, "pilot": 5000, "loss_candidates": 40000}


def record(idx_name, i, toks, tags, fixes=()):
    ents = bio_to_entities(toks, tags)
    return {"id": f"{idx_name}-{i}", "sentence": " ".join(toks), "tokens": toks, "tags": tags,
            "target": entities_to_json(ents), "n_entities": len(ents), "fixes": sorted(fixes)}


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--raw-dir", default="raw_naamapadam")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    raw = load_raw(a.raw_dir)
    from data_analysis import SOURCE_REVISION
    st = {"source": "ai4bharat/naamapadam", "source_revision": SOURCE_REVISION, "seed": a.seed, "sizes": SIZES}

    def keys(s):
        return {s, "A:" + n_alnum(s)}

    test_keys = set().union(*(keys(s) for s in raw["test"][0] if s))
    val_keys = set().union(*(keys(s) for s in raw["validation"][0] if s))

    # ---------------- validation_clean
    S, T = raw["validation"]
    v = {"rows_in": len(S), "removed_empty": 0, "removed_in_test": 0, "removed_duplicate": 0}
    seen, val_rows = set(), []
    for i, (s, t) in enumerate(zip(S, T)):
        if not s:
            v["removed_empty"] += 1
            continue
        if keys(s) & test_keys:
            v["removed_in_test"] += 1
            continue
        k = n_alnum(s)
        if k in seen:
            v["removed_duplicate"] += 1
            continue
        seen.add(k)
        val_rows.append(record("val", i, s.split(" "), t.split(" ")))
    v["rows_out"] = len(val_rows)
    st["validation_clean"] = v

    # ---------------- train pool "none"
    S, T = raw["train"]
    c = {"rows_in": len(S), "removed_empty": 0, "removed_in_test": 0, "removed_in_validation": 0, "removed_duplicate": 0}
    seen, pool_none = set(), []
    for i, (s, t) in enumerate(zip(S, T)):
        if not s:
            c["removed_empty"] += 1
            continue
        ks = keys(s)
        if ks & test_keys:
            c["removed_in_test"] += 1
            continue
        if ks & val_keys:
            c["removed_in_validation"] += 1
            continue
        k = n_alnum(s)
        if k in seen:
            c["removed_duplicate"] += 1
            continue
        seen.add(k)
        pool_none.append((i, s.split(" "), t.split(" ")))
    c["pool_none"] = len(pool_none)

    # ---------------- train pool "rules"
    drop_hits = {r: 0 for r in R.DROP_RULES}
    pool_rules, dropped, fixes_count = [], 0, {r: 0 for r in R.FIX_RULES}
    for i, toks, tags in pool_none:
        fl = R.flags(toks, tags)
        d = fl & set(R.DROP_RULES)
        for r in d:
            drop_hits[r] += 1
        if d:
            dropped += 1
            continue
        new_tags, applied = R.apply_fixes(toks, tags)
        for r in applied:
            fixes_count[r] += 1
        pool_rules.append((i, toks, new_tags, applied))
    c["rules_drop_rows_total"] = dropped
    c["rules_drop_hits_per_rule"] = drop_hits  # a row can be hit by both rules
    c["rules_fix_rows_per_rule"] = fixes_count
    c["pool_rules"] = len(pool_rules)
    st["train"] = c

    # ---------------- samples (seeded; same seed for every arm)
    rng = random.Random(a.seed)
    main_rules = rng.sample(pool_rules, SIZES["main"])
    rng = random.Random(a.seed)
    main_none = rng.sample(pool_none, SIZES["main"])
    rng = random.Random(a.seed + 1)
    loss_cand = rng.sample(pool_none, SIZES["loss_candidates"])
    rng = random.Random(a.seed + 2)
    pilot = rng.sample(pool_rules, SIZES["pilot"])

    outs = {
        "train_rules_30k.jsonl": [record("train", i, t, g, f) for i, t, g, f in main_rules],
        "train_none_30k.jsonl": [record("train", i, t, g) for i, t, g in main_none],
        "train_loss_candidates_40k.jsonl": [record("train", i, t, g) for i, t, g in loss_cand],
        "train_pilot_5k.jsonl": [record("train", i, t, g, f) for i, t, g, f in pilot],
        "validation_clean.jsonl": val_rows,
    }
    # ---------------- leakage assertions
    for name, rows in outs.items():
        bad = sum(bool(keys(r["sentence"]) & test_keys) for r in rows)
        assert bad == 0, f"{name}: {bad} rows overlap the test split"
        if name.startswith("train"):
            assert sum(bool(keys(r["sentence"]) & val_keys) for r in rows) == 0, f"{name} overlaps validation"
    st["files"] = {}
    for name, rows in outs.items():
        write_jsonl(os.path.join(a.out, name), rows)
        sha = hashlib.sha256(open(os.path.join(a.out, name), "rb").read()).hexdigest()
        st["files"][name] = {"sha256": sha, "rows": len(rows), "rows_without_entities_%": round(100 * sum(r["n_entities"] == 0 for r in rows) / len(rows), 2),
                             "entities": sum(r["n_entities"] for r in rows)}
    json.dump(st, open(os.path.join(a.out, "stats.json"), "w"), indent=2, ensure_ascii=False)
    print(json.dumps(st, indent=2, ensure_ascii=False))
    print("leakage checks passed: no output row's sentence appears in test (exact or letters-only); no train row appears in validation")


if __name__ == "__main__":
    main()
