"""data_analysis.py - Stage 1: reproduces every data number in docs/LAB_NOTEBOOK.md.

Usage:  python3 src/data_analysis.py [--skip-parquet]      (needs: numpy, pandas, huggingface_hub; pyarrow for the parquet check)
Reads the RAW zip (data/hi_IndicNER_v1.0.zip in ai4bharat/naamapadam), the source of truth.
"""
import argparse
import collections
import json
import os
import sys
import unicodedata
import zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import data_rules as R  # noqa: E402

# pinned commit of ai4bharat/naamapadam (last modified 2023-05-24) so every build reads identical source files
SOURCE_REVISION = "9d4f21ac57d11ed4f9ea64854fdc9f5618e61acc"

LAB = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]
VALID_TAGS = set(LAB)


def load_raw(workdir):
    from huggingface_hub import hf_hub_download

    zp = hf_hub_download("ai4bharat/naamapadam", "data/hi_IndicNER_v1.0.zip", repo_type="dataset", revision=SOURCE_REVISION)
    os.makedirs(workdir, exist_ok=True)
    zipfile.ZipFile(zp).extractall(workdir)
    raw = {}
    for sp, fn in [("test", "hi_test.json"), ("validation", "hi_val.json"), ("train", "hi_train.json")]:
        S, T = [], []
        with open(os.path.join(workdir, fn), encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                assert len(r["words"]) == len(r["ner"])
                S.append(" ".join(r["words"]))
                T.append(" ".join(r["ner"]))
        raw[sp] = (S, T)
    return raw


def n_nfc(s):
    return " ".join(unicodedata.normalize("NFC", s).split())


def n_alnum(s):
    return "".join(c for c in unicodedata.normalize("NFC", s) if c.isalnum() or unicodedata.category(c).startswith("M"))


def sec(title):
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-parquet", action="store_true")
    ap.add_argument("--workdir", default="raw_naamapadam")
    a = ap.parse_args()
    raw = load_raw(a.workdir)

    sec("1. Row counts, empty rows, unexpected tags (task sheet: train 985,787 / val 13,460 / test 867)")
    for sp, (S, T) in raw.items():
        tags = collections.Counter(tg for t in T for tg in t.split(" ") if t)
        odd = {k: v for k, v in tags.items() if k not in VALID_TAGS}
        print(f"{sp:10s} rows={len(S):>8,} empty_rows={sum(not s for s in S)} unexpected_tags={odd or 'none'}")

    if not a.skip_parquet:
        sec("2. Hub parquet branch vs raw zip (row by row)")
        from huggingface_hub import hf_hub_download

        pq = lambda f: pd.read_parquet(hf_hub_download("ai4bharat/naamapadam", f, repo_type="dataset", revision="refs/convert/parquet"))
        files = {"test": ["hi/test/0000.parquet"], "validation": ["hi/validation/0000.parquet"], "train": ["hi/train/0000.parquet", "hi/train/0001.parquet"]}
        for sp, fs in files.items():
            df = pd.concat([pq(f) for f in fs], ignore_index=True)
            S, T = raw[sp]
            ps = [" ".join(t) for t in df["tokens"]]
            pt = [" ".join(LAB[i] for i in g) for g in df["ner_tags"]]
            print(f"{sp:10s} identical sentences {sum(x == y for x, y in zip(ps, S)):,}/{len(S):,} | identical tags {sum(x == y for x, y in zip(pt, T)):,}/{len(T):,}")

    sec("3. Duplicates within splits and overlap across splits")
    keys = {sp: {"exact": S, "alnum": [n_alnum(s) for s in S]} for sp, (S, _) in raw.items()}
    for sp in ["train", "validation", "test"]:
        for lvl in ["exact", "alnum"]:
            k = keys[sp][lvl]
            print(f"within {sp:10s} [{lvl:5s}] rows={len(k):>8,} unique={len(set(k)):>8,} extra_copies={len(k) - len(set(k)):>7,} ({(len(k) - len(set(k))) / len(k):.2%})")
    for A, B in [("validation", "test"), ("train", "test"), ("train", "validation")]:
        for lvl in ["exact", "alnum"]:
            sb = set(keys[B][lvl])
            n = sum(k in sb for k in keys[A][lvl])
            print(f"{A:>10s} rows also in {B:10s} [{lvl:5s}]: {n:>7,} ({n / len(keys[A][lvl]):.2%})")
    tmap = collections.defaultdict(set)
    for s, t in zip(*raw["test"]):
        tmap[s].add(t)
    for A in ["validation", "train"]:
        shared = [(s, t) for s, t in zip(*raw[A]) if s in tmap]
        agree = sum(t in tmap[s] for s, t in shared)
        print(f"{A:10s} shared-with-test rows={len(shared)} | machine tags identical to the human tags: {agree} ({agree / max(1, len(shared)):.1%})")

    sec("4. Label statistics per split (empty rows excluded)")
    def stats(sp):
        S, T = raw[sp]
        n = rows_ent = ents = ibad = long_ent = 0
        tc, elen, ntok = collections.Counter(), [], []
        for s, t in zip(S, T):
            if not s:
                continue
            n += 1
            toks, tags = s.split(" "), t.split(" ")
            ntok.append(len(toks))
            prev = "O"
            for tg in tags:
                ibad += tg.startswith("I-") and prev[2:] != tg[2:]
                prev = tg
            sp_ = R.spans(tags)
            rows_ent += bool(sp_)
            ents += len(sp_)
            for ty, x, y in sp_:
                tc[ty] += 1
                elen.append(y - x)
                long_ent += (y - x) >= 6
        return {"rows": n, "avg_tokens": round(np.mean(ntok), 1), "rows_with_entity_%": round(100 * rows_ent / n, 1),
                "entities/row": round(ents / n, 2), "PER_%": round(100 * tc["PER"] / ents, 1), "ORG_%": round(100 * tc["ORG"] / ents, 1),
                "LOC_%": round(100 * tc["LOC"] / ents, 1), "avg_ent_len": round(np.mean(elen), 2),
                "ent_len>=6_%": round(100 * long_ent / ents, 2), "orphan_I_per_1k_ent": round(1000 * ibad / ents, 1)}
    print(pd.DataFrame({sp: stats(sp) for sp in ["test", "validation", "train"]}).to_string())

    sec("5. Rule firing rate: % of rows (test = human labels = false-positive floor; n=864 so rates are coarse)")
    names = ["long_span>=6", "long_span_typed", "punct_inside_span", "honorific_in_span", "title_only_PER", "pronoun_or_adverb",
             "glued_postposition", "sent_too_short<4", "sent_too_long>60", "entity_density>0.6", "giant_token>30"]
    cnt = {sp: collections.Counter() for sp in raw}
    nrows = {}
    for sp, (S, T) in raw.items():
        n = 0
        for s, t in zip(S, T):
            if not s:
                continue
            n += 1
            for r in R.flags(s.split(" "), t.split(" ")):
                cnt[sp][r] += 1
        nrows[sp] = n
    df = pd.DataFrame({sp: {r: round(100 * cnt[sp][r] / nrows[sp], 2) for r in names} for sp in ["test", "validation", "train"]})
    df["train/test"] = (df["train"] / df["test"].replace(0, np.nan)).round(1)
    df["train_rows"] = [cnt["train"][r] for r in names]
    print(df.to_string())

    sec("6. Honorific convention directly before a person name (excluded from span | included in span)")
    for sp, (S, T) in raw.items():
        ex = inc = 0
        for s, t in zip(S, T):
            if not s:
                continue
            toks, tags = s.split(" "), t.split(" ")
            for i, w in enumerate(toks):
                if w in R.HONORIFICS and i + 1 < len(toks):
                    if tags[i] == "O" and tags[i + 1] == "B-PER":
                        ex += 1
                    elif tags[i] == "B-PER" and tags[i + 1] == "I-PER":
                        inc += 1
        print(f"{sp:10s} excluded={ex:>6,} included={inc:>6,} -> {100 * inc / max(1, ex + inc):.1f}% included")

    sec("7. Entity length by type: % of that type's entities with length >= L (test=human | train=machine)")
    def tl(sp):
        c, tot = collections.defaultdict(collections.Counter), collections.Counter()
        for s, t in zip(*raw[sp]):
            if s:
                for ty, x, y in R.spans(t.split(" ")):
                    c[ty][y - x] += 1
                    tot[ty] += 1
        return c, tot
    (tc_, tt_), (rc_, rt_) = tl("test"), tl("train")
    print(f"{'type':>4} {'L':>2} {'test n':>7} {'test %':>7} | {'train %':>8} {'ratio':>6}")
    for ty in ["PER", "ORG", "LOC"]:
        for L in [4, 5, 6, 7, 8, 9]:
            x = sum(v for k, v in tc_[ty].items() if k >= L)
            y = sum(v for k, v in rc_[ty].items() if k >= L)
            px, py = 100 * x / tt_[ty], 100 * y / rt_[ty]
            print(f"{ty:>4} {L:>2} {x:>7} {px:7.2f} | {py:8.2f} {py / px if px else float('nan'):6.1f}")

    sec("8. Final rule set: DROP rows = long_span_typed | title_only_PER ; FIX = honorific strip, pronoun/adverb -> O")
    for sp, (S, T) in raw.items():
        n = drop = fixonly = 0
        per = collections.Counter()
        for s, t in zip(S, T):
            if not s:
                continue
            n += 1
            fl = R.flags(s.split(" "), t.split(" "))
            d, f = fl & set(R.DROP_RULES), fl & set(R.FIX_RULES)
            if d:
                drop += 1
            elif f:
                fixonly += 1
            for r in d | f:
                per[r] += 1
        print(f"{sp:10s} rows={n:>8,} DROP={drop:>7,} ({drop / n:.2%}) FIX-only={fixonly:>6,} ({fixonly / n:.2%}) per-rule={dict(per)}")


if __name__ == "__main__":
    main()
