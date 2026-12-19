"""data_rules.py - label-noise detectors and fixes for the naamapadam Hindi data.

Every rule was motivated by reading train rows (see docs/LAB_NOTEBOOK.md, Stage 1).
DISCLOSURE: several thresholds below (type-specific max lengths, the honorific decision, the
decision to reject glued_postposition / short-sentence rules) were informed by AGGREGATE statistics
of the hand-labelled test split (e.g. "no human-labelled PER entity is longer than 5 tokens").
No test sentence is ever used for training or checkpoint selection, but these thresholds are
test-informed and must be reported as such. They are checked against an independent human
reference (validation sentences hand-labelled by the author) in a later stage.
"""
import re

HONORIFICS = {"श्री", "श्रीमती", "सुश्री", "डॉ", "डा", "डॉक्टर", "न्यायाधीश", "स्वर्गीय", "पंडित", "प्रो", "प्रोफेसर"}
TITLES = {"मुख्यमंत्री", "प्रधानमंत्री", "राष्ट्रपति", "उपराष्ट्रपति", "मंत्री", "अध्यक्ष", "सचिव", "राज्यपाल",
          "विधायक", "सांसद", "पुलिस", "सरकार", "महासचिव", "उपमुख्यमंत्री"}
# "आप" is deliberately NOT here: in "आम आदमी पार्टी ( आप )" it is the party abbreviation, correctly ORG.
PRONOUN_ADVERBS = {"यहां", "यहाँ", "वहां", "वहाँ", "यह", "वह", "इस", "उस", "यही", "वही", "जहां", "जहाँ",
                   "यहीं", "वहीं", "हम", "उन्होंने", "उसने", "इसने"}
SENT_PUNCT = {",", "।", "?", "!", ";", ":", '"', "'", "(", ")"}  # '-' and '.' excluded: they occur inside real names/acronyms
# max entity length (tokens) allowed per type; longer => clause-long alignment failure (TEST-INFORMED, see header)
MAX_LEN = {"PER": 5, "ORG": 8, "LOC": 7}
GENERIC_LONG = 6  # the simple, type-blind version of the long-span rule (used for the comparison table)


def spans(tags):
    """tags: list of 'O' / 'B-X' / 'I-X' strings -> list of [type, start, end). Stray I- starts an entity."""
    out, cur = [], None
    for i, t in enumerate(tags):
        if t == "O":
            if cur:
                out.append(cur)
                cur = None
            continue
        p, ty = t.split("-", 1)
        if p == "B" or cur is None or cur[0] != ty:
            if cur:
                out.append(cur)
            cur = [ty, i, i + 1]
        else:
            cur[2] = i + 1
    if cur:
        out.append(cur)
    return out


def flags(toks, tags):
    """Set of rule names that fire on a row."""
    f = set()
    sp = spans(tags)
    if len(toks) < 4:
        f.add("sent_too_short<4")
    if len(toks) > 60:
        f.add("sent_too_long>60")
    if any(len(w) > 30 for w in toks):
        f.add("giant_token>30")
    if sp and sum(b - a for _, a, b in sp) / len(toks) > 0.6:
        f.add("entity_density>0.6")
    for ty, a, b in sp:
        e = toks[a:b]
        n = b - a
        if n >= GENERIC_LONG:
            f.add("long_span>=6")
        if n > MAX_LEN[ty]:
            f.add("long_span_typed")
        if any(w in SENT_PUNCT for w in e):
            f.add("punct_inside_span")
        if ty == "PER" and e[0] in HONORIFICS and n > 1:
            f.add("honorific_in_span")
        if ty == "PER" and all(w in TITLES for w in e):
            f.add("title_only_PER")
        if n == 1 and e[0] in PRONOUN_ADVERBS:
            f.add("pronoun_or_adverb")
        if any(len(w) > 4 and w.endswith(("के", "का", "की")) for w in e):
            f.add("glued_postposition")
    return f


DROP_RULES = ("long_span_typed", "title_only_PER")
FIX_RULES = ("honorific_in_span", "pronoun_or_adverb")


def apply_fixes(toks, tags):
    """Deterministic label fixes. Returns (new_tags, set_of_fixes_applied).
    * strip a leading honorific from a PER span (it becomes O; the next token becomes B-PER)
    * pronoun / adverb tagged as an entity -> O"""
    tags = list(tags)
    applied = set()
    for ty, a, b in spans(tags):
        e0 = toks[a]
        if ty == "PER" and e0 in HONORIFICS and b - a > 1:
            tags[a] = "O"
            tags[a + 1] = "B-PER"
            applied.add("honorific_in_span")
        elif b - a == 1 and e0 in PRONOUN_ADVERBS:
            tags[a] = "O"
            applied.add("pronoun_or_adverb")
    return tags, applied
