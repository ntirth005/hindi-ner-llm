"""Error analysis on the test split, from the saved test results of notebook 07 (results/raw/kaggle_nb07/).

    python3 tools/error_analysis.py        # counts, plus one examples file for each of the three models

Every gold entity and every predicted entity of a sentence ends in exactly one outcome, found in this order:
  correct             same text and same type (the strict-F1 match)
  wrong_type          same text, different type predicted
  boundary_same_type  predicted text overlaps the gold text (shares a word) but is longer or shorter, same type
  boundary_other_type the same, and the type is also different
  missed              a gold entity with nothing overlapping it in the prediction  (counts against recall)
  spurious            a predicted entity with nothing overlapping it in the gold    (counts against precision)
  invalid_output      the model's answer was not valid JSON, so all the sentence's gold entities are lost
Writes results/error_analysis.csv and, for each model, results/error_examples_<model>.md: a seeded sample of its mistakes,
grouped by sentence, with the full sentence, the correct names and the model's answer. Sentences that
docs/ERROR_ANALYSIS.md cites in that model's section are added if the sample did not pick them.
"""
import argparse
import collections
import csv
import json
import pathlib
import random
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import hindi_ner as H  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--examples", type=int, default=40)
ap.add_argument("--raw", default=str(ROOT / "results" / "raw" / "kaggle_nb07" / "runs" / "eval"))
ap.add_argument("--out", default=str(ROOT / "results"))
A = ap.parse_args()
MODELS = ["qwen3-1.7b", "gemma-3-1b-it", "smollm2-1.7b-instruct"]


def analyse(gold, pred):
    """-> list of events (outcome, gold entity or None, predicted entity or None)."""
    g = [(H.norm(e["text"]), e["type"]) for e in gold]
    p = [(H.norm(e["text"]), e["type"]) for e in pred]
    ev = []
    for x in list(g):                                   # 1. exact matches
        if x in p:
            p.remove(x); g.remove(x); ev.append(("correct", x, x))
    for x in list(g):                                   # 2. same text, wrong type
        m = next((y for y in p if y[0] == x[0]), None)
        if m:
            p.remove(m); g.remove(x); ev.append(("wrong_type", x, m))

    def overlap(a, b):
        ta, tb = set(a[0].split()), set(b[0].split())
        return len(ta & tb) / len(ta | tb) if ta & tb else 0.0

    for x in sorted(g, key=lambda e: -len(e[0])):       # 3. overlapping but different boundaries
        best = max(p, key=lambda y: overlap(x, y), default=None)
        if best is not None and overlap(x, best) > 0:
            p.remove(best); g.remove(x)
            ev.append(("boundary_same_type" if best[1] == x[1] else "boundary_other_type", x, best))
    ev += [("missed", x, None) for x in g]
    ev += [("spurious", None, y) for y in p]
    return ev


def run(model):
    path = pathlib.Path(A.raw) / f"full30k-{model}-lr0.0005.test.json"
    if not path.exists():
        sys.exit(f"missing {path}\nRun: python3 tools/fetch_raw.py")
    r = json.load(open(path, encoding="utf-8"))
    out = []
    for sid, sent, gold, raw in zip(r["ids"], r["sentences"], r["golds"], r["outputs"]):
        if not gold and not raw.strip():
            continue                                    # the 3 empty sentences were answered by rule
        pred, status = H.parse_output(raw)
        if pred is None:
            out += [(sid, sent, gold, raw, [("invalid_output", (H.norm(e["text"]), e["type"]), None) for e in gold], None)]
        else:
            out += [(sid, sent, gold, raw, analyse(gold, pred), pred)]
    return out


rows, pools, results = [], {}, {}
for model in MODELS:
    res = run(model)
    results[model], pools[model] = res, []
    cnt = collections.Counter()
    length = collections.defaultdict(lambda: [0, 0])      # gold entity length in words -> [correct, total]
    rep_lost, direction, invalid = 0, collections.Counter(), []
    for sid, sent, gold, raw, ev, pred in res:
        if pred is None:
            invalid.append(f"{sid}: {len(gold)} gold entities, answer {len(raw)} characters, ends '{raw[-20:]}'")
        else:                                           # a name the gold lists k times but the answer lists fewer times
            gc = collections.Counter((H.norm(e["text"]), e["type"]) for e in gold)
            pc = collections.Counter((H.norm(e["text"]), e["type"]) for e in pred)
            rep_lost += sum(max(0, c - pc[k]) for k, c in gc.items() if c > 1)
        for outcome, g, p in ev:
            if outcome.startswith("boundary"):
                tg, tp = set(g[0].split()), set(p[0].split())
                direction["predicted shorter" if tp < tg else "predicted longer" if tg < tp else "shifted"] += 1
            if g:
                cnt[("gold", g[1], outcome)] += 1
                k = min(len(g[0].split()), 3)
                length[k][1] += 1
                length[k][0] += outcome == "correct"
            if p and outcome in ("spurious",):
                cnt[("pred", p[1], outcome)] += 1
            if outcome not in ("correct",):
                pools[model].append((outcome, sid, sent, gold, raw, g, p))
    for (kind, typ, outcome), n in sorted(cnt.items()):
        rows.append(dict(model=model, kind=kind, type=typ, outcome=outcome, count=n))
    for k, (c, t) in sorted(length.items()):
        rows.append(dict(model=model, kind="gold_length_words", type="all", outcome=f"{k}{'+' if k == 3 else ''} word(s): correct of total", count=f"{c}/{t}"))
    for k, n in direction.items():
        rows.append(dict(model=model, kind="boundary_direction", type="all", outcome=k, count=n))
    rows.append(dict(model=model, kind="repeated_mention", type="all", outcome="gold entities lost because a repeated name was listed fewer times", count=rep_lost))
    for line in invalid:
        rows.append(dict(model=model, kind="invalid_answer", type="all", outcome=line, count=1))
    bad_sent = sum(1 for _, _, _, _, ev, _ in res if any(o != "correct" for o, _, _ in ev))
    rows.append(dict(model=model, kind="sentences", type="all", outcome="with at least one error", count=f"{bad_sent}/{len(res)}"))

out = pathlib.Path(A.out)
with open(out / "error_analysis.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=["model", "kind", "type", "outcome", "count"])
    w.writeheader()
    w.writerows(rows)

# which sentences each model's section of the write-up cites
doc = ROOT / "docs" / "ERROR_ANALYSIS.md"
cited = collections.defaultdict(set)
if doc.exists():
    for part in re.split(r"^## ", doc.read_text(encoding="utf-8"), flags=re.M):
        for model, title in zip(MODELS, ("Qwen3", "Gemma", "SmolLM2")):
            if re.match(r"\d\. " + title, part):
                cited[model] |= set(re.findall(r"`(test-\d+)`", part))


def names(ents):
    return "; ".join(f"{e['text']} [{e['type']}]" for e in ents) or "(none)"


def one(x):
    return f"{x[0]} [{x[1]}]" if x else "(none)"


cats = ["wrong_type", "boundary_same_type", "boundary_other_type", "missed", "spurious", "invalid_output"]
per = max(1, A.examples // 5)
for model in MODELS:
    # stratified, seeded sample of this model's mistakes
    rng = random.Random(0)
    by = collections.defaultdict(list)
    for e in pools[model]:
        by[e[0]].append(e)
    chosen = []
    for c in cats:
        pool = by[c]
        if c == "invalid_output":                       # one example per sentence, not one per lost entity
            pool = list({e[1]: e for e in pool}.values())
        chosen += rng.sample(pool, min(per, len(pool)))
    sampled = collections.defaultdict(list)
    for e in chosen:
        sampled[e[1]].append(e)
    info = {sid: (sent, gold, raw, pred) for sid, sent, gold, raw, ev, pred in results[model]}
    every = collections.defaultdict(list)
    for e in pools[model]:
        every[e[1]].append(e)

    lines = [f"# Example mistakes of {model} on the test split", "",
             f"A seeded sample of {len(chosen)} of its {len(pools[model])} mistakes (up to {per} per kind), grouped by sentence, "
             "followed by any other sentence that `docs/ERROR_ANALYSIS.md` cites for this model.", ""]
    for heading, sids, source in (("Sampled mistakes", sampled, sampled),
                                  ("Other sentences cited in the write-up", cited[model] - set(sampled), every)):
        lines += [f"## {heading}", ""]
        for sid in sorted(sids, key=lambda x: int(x.split("-")[1])):
            sent, gold, raw, pred = info[sid]
            answer = names(pred) if pred is not None else "(invalid JSON) `" + raw.replace("\n", " ").replace("`", "'") + "`"
            lines += [f"### {sid}", "", f"> {sent}", "", f"- **Correct:** {names(gold)}", f"- **Model answered:** {answer}"]
            if pred is None:
                lines.append("- **Mistake:** invalid answer, so every correct name in this sentence is lost")
            else:
                lines += [f"- **Mistake ({e[0]}):** correct {one(e[5])} / answered {one(e[6])}" for e in source[sid]]
            lines.append("")
    (out / f"error_examples_{model}.md").write_text("\n".join(lines), encoding="utf-8")
    missing = [s for s in cited[model] if not every[s]]
    print(f"{model}: {len(chosen)} sampled mistakes, {len(cited[model] - set(sampled))} extra cited sentences"
          + (f"; cited but with no mistake by this model: {missing}" if missing else ""))
print(f"wrote error_analysis.csv ({len(rows)} rows)")
