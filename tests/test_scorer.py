import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import hindi_ner as H

# --- BIO -> entities (real test row 0 from naamapadam hi test)
toks = ['गुजरात','हाईकोर्ट','ने','मंगलवार','को','कांग्रेस','नेता','अहमद','पटेल','पर']
tags = [3,4,0,0,0,3,0,1,2,0]
ents = H.bio_to_entities(toks, tags)
assert [(e["text"], e["type"]) for e in ents] == [("गुजरात हाईकोर्ट","ORG"),("कांग्रेस","ORG"),("अहमद पटेल","PER")], ents
assert H.entities_to_json(ents) == '{"entities": [{"text": "गुजरात हाईकोर्ट", "type": "ORG"}, {"text": "कांग्रेस", "type": "ORG"}, {"text": "अहमद पटेल", "type": "PER"}]}'
assert H.entities_to_json([]) == '{"entities": []}'
# stray I- starts an entity; type switch without B- splits
assert [e["text"] for e in H.bio_to_entities(["a","b"], ["I-PER","I-LOC"])] == ["a","b"]
assert [e["text"] for e in H.bio_to_entities(["a","b"], ["B-PER","B-PER"])] == ["a","b"]

# --- parser
ok = '{"entities": [{"text": "x", "type": "PER"}]}'
assert H.parse_output(ok) == ([{"text":"x","type":"PER"}], "ok")
assert H.parse_output('{"entities": []}') == ([], "ok")
assert H.parse_output("```json\n"+ok+"\n```")[1] == "invalid"            # strict rejects fences
assert H.parse_output("```json\n"+ok+"\n```", lenient=True)[1] == "recovered"
assert H.parse_output('Sure! '+ok+' hope it helps', lenient=True)[1] == "recovered"
for bad in ['{"entities": [{"text": "x", "type": "MISC"}]}', '{"entities": [{"text": "x"}]}',
            '{"entities": "x"}', '{"ents": []}', '[]', 'not json', '', '{"entities": [{"text": "x", "type": "PER", "extra": 1}]}',
            '{"entities": [{"text": "", "type": "PER"}]}', '{"entities": []', ]:
    assert H.parse_output(bad, lenient=True)[1] == "invalid", bad

# --- scorer
G = [[{"text":"A","type":"PER"},{"text":"B","type":"LOC"}], [{"text":"C","type":"ORG"}], []]
P = [[{"text":"A","type":"PER"},{"text":"B","type":"ORG"}], None, [{"text":"Z","type":"LOC"}]]
s = H.score(G, P)
assert (s["PER"]["tp"], s["PER"]["fp"], s["PER"]["fn"]) == (1,0,0)
assert (s["LOC"]["tp"], s["LOC"]["fp"], s["LOC"]["fn"]) == (0,1,1)   # B right text, wrong type -> FP+FN ; Z -> FP
assert (s["ORG"]["tp"], s["ORG"]["fp"], s["ORG"]["fn"]) == (0,1,1)   # B predicted ORG (FP), C missed via invalid (FN)
o = s["overall"]; assert (o["tp"], o["fp"], o["fn"]) == (1,2,2), o
# duplicates: predicted twice, gold once -> 1 TP + 1 FP ; gold twice, pred once -> 1 TP + 1 FN
s = H.score([[{"text":"A","type":"PER"}]], [[{"text":"A","type":"PER"},{"text":"A","type":"PER"}]])
assert (s["PER"]["tp"], s["PER"]["fp"], s["PER"]["fn"]) == (1,1,0)
s = H.score([[{"text":"A","type":"PER"},{"text":"A","type":"PER"}]], [[{"text":"A","type":"PER"}]])
assert (s["PER"]["tp"], s["PER"]["fp"], s["PER"]["fn"]) == (1,0,1)
# normalisation: NFC + whitespace only
assert H.score([[{"text":"a  b","type":"PER"}]], [[{"text":"a b ","type":"PER"}]])["overall"]["f1"] == 1.0
assert H.score([[{"text":"a","type":"PER"}]], [[{"text":"A","type":"PER"}]])["overall"]["f1"] == 0.0   # no lowercasing
# perfect / empty edge cases
assert H.score([[]], [[]])["overall"]["f1"] == 0.0
ci = H.bootstrap_ci(G*20, P*20, n_boot=200); assert 0 <= ci["overall"][0] <= ci["overall"][1] <= 1
# --- hand-written few-shot examples are self-consistent and JSON round-trips
for sent, ents in H.HAND_SHOTS:
    for text, ty in ents:
        assert ty in H.TYPES and (" " + text + " ") in (" " + sent + " "), (sent, text)
for sent, j in H.hand_shots():
    parsed, status = H.parse_output(j); assert status == "ok", j
import numpy as _np, json as _json
_json.dumps(H.score([[{"text": "a", "type": "PER"}]], [[{"text": "a", "type": "PER"}]]))   # scores must be JSON-serialisable
print("ALL TESTS PASSED")
