import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import data_rules as R

def row(sent, tagstr): return sent.split(" "), tagstr.split(" ")

# honorific stripped from PER span; other tags untouched
t, g = row("श्री पीयूष गोयल ने कहा", "B-PER I-PER I-PER O O")
new, ap = R.apply_fixes(t, g); assert new == ["O", "B-PER", "I-PER", "O", "O"] and ap == {"honorific_in_span"}, new
# honorific alone is a single-token PER -> untouched (nothing to strip)
t, g = row("श्री ने कहा", "B-PER O O"); assert R.apply_fixes(t, g)[0] == g
# pronoun/adverb entity -> O ; but AAP abbreviation 'आप' is kept
t, g = row("वहीं दिल्ली में", "B-LOC B-LOC O"); assert R.apply_fixes(t, g)[0] == ["O", "B-LOC", "O"]
t, g = row("आम आदमी पार्टी ( आप )", "B-ORG I-ORG I-ORG O B-ORG O"); assert R.apply_fixes(t, g)[0] == g and "pronoun_or_adverb" not in R.flags(t, g)
# type-aware long-span: PER of 6 tokens fires, ORG of 8 does not, ORG of 9 does
tok = ["क"] * 10
assert "long_span_typed" in R.flags(tok[:7], ["B-PER"] + ["I-PER"] * 5 + ["O"])
assert "long_span_typed" not in R.flags(tok[:9], ["B-ORG"] + ["I-ORG"] * 7 + ["O"])
assert "long_span_typed" in R.flags(tok[:10], ["B-ORG"] + ["I-ORG"] * 8 + ["O"])
# title-only PER (e.g. "[राष्ट्रपति]PER भवन") fires; a real name does not
assert "title_only_PER" in R.flags(*row("राष्ट्रपति भवन में", "B-PER O O"))
assert "title_only_PER" not in R.flags(*row("नरेंद्र मोदी ने कहा", "B-PER I-PER O O"))
# glued token / punctuation-in-span
assert "punct_inside_span" in R.flags(*row("दुर्गा , माता महागौरी", "B-PER I-PER I-PER I-PER"))
print("RULE TESTS PASSED")
