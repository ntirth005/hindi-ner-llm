# Error analysis (test split, fine-tuned models)

**How it was made.** `python3 tools/error_analysis.py` reads the saved test results of notebook 07 (`results/raw/kaggle_nb07/runs/eval/*.test.json`: sentence, gold names, raw model answer) and puts every real name and every answered name into one outcome, using the same text normalisation as the scorer. Counts are in `results/error_analysis.csv`. For each model I also read a seeded sample of its mistakes (`results/error_examples_<model>.md`); each sentence id below links to the full sentence and the model's answer in that model's examples file, so a Hindi reader can check each claim. The counts cover every error. The causes come from the samples, so they are a reading, not a count.

Kinds of mistake: **wrong edges** (the name is found, but too long, too short or shifted), **missed** (nothing like it in the answer), **invalid answer** (the answer is not valid JSON, so its names are lost), **wrong type** (right words, wrong PER / ORG / LOC), **invented** (a name in the answer with nothing like it in the gold).

## 1. All three models side by side

| Test set, 1,929 real names | Qwen3-1.7B | Gemma-3-1b-it | SmolLM2-1.7B |
|---|---|---|---|
| Right | 1,599 | 1,536 | 1,459 |
| Wrong edges (too long, too short, shifted) | 159 | 177 | 183 |
| Missed completely | 96 | 154 | 147 |
| Lost to an invalid answer | 38 | 25 | 80 |
| Right words, wrong type | 37 | 37 | 60 |
| **Real names not found exactly** | **330** | **393** | **470** |
| Invented extra names | 280 | 313 | 326 |
| Edges: too long / too short / shifted | 74 / 81 / 4 | 76 / 76 / 25 | 103 / 71 / 9 |
| Invalid answers (of 864) | 2 | 16 | 6 |
| Why the answers are invalid | cut off at the length limit | stray "жений" or "**" before the answer | cut off at the length limit |

## 2. Qwen3-1.7B (final model)

Right: 1,599 of 1,929. Wrong: 330. Invented: 280. Sentences with at least one error: 348 of 867. Read: 42 of its 610 mistakes.

| Kind of mistake on a real name | Names | Share of its 330 |
|---|---|---|
| Wrong edges | 159 | 48% |
| Missed completely | 96 | 29% |
| Invalid answer | 38 | 12% |
| Wrong type | 37 | 11% |

Right by name length: one word 86%, two words 84%, three or more 72%.

**Wrong edges.** 74 too long, 81 too short, 4 shifted. Titles kept or dropped ("पंडित मनीष शर्मा" answered as "मनीष शर्मा", [`test-826`](../results/error_examples_qwen3-1.7b.md#test-826); "टीआई दिनेश सिंह राठौर", [`test-652`](../results/error_examples_qwen3-1.7b.md#test-652)); bracketed abbreviations dropped ("भारतीय जनता पार्टी ( भाजपा )", [`test-536`](../results/error_examples_qwen3-1.7b.md#test-536)); hyphenated names split ("पीएमएल - एन", [`test-461`](../results/error_examples_qwen3-1.7b.md#test-461); "जम्मू - कश्मीर", [`test-296`](../results/error_examples_qwen3-1.7b.md#test-296)); "X सरकार" phrases ([`test-848`](../results/error_examples_qwen3-1.7b.md#test-848), [`test-213`](../results/error_examples_qwen3-1.7b.md#test-213), [`test-594`](../results/error_examples_qwen3-1.7b.md#test-594)).

**Missed names.** A repeated name listed once ("विराट", [`test-566`](../results/error_examples_qwen3-1.7b.md#test-566); "विधान परिषद", [`test-149`](../results/error_examples_qwen3-1.7b.md#test-149); 21 names over the whole test split); long or rare organisation names ([`test-795`](../results/error_examples_qwen3-1.7b.md#test-795), [`test-457`](../results/error_examples_qwen3-1.7b.md#test-457)); some ordinary names ("चुनाव आयोग", [`test-450`](../results/error_examples_qwen3-1.7b.md#test-450)).

**Invalid answers.** 2 answers. Both are 19-name lists ([`test-552`](../results/error_examples_qwen3-1.7b.md#test-552), [`test-226`](../results/error_examples_qwen3-1.7b.md#test-226)) cut off mid-name at the 384-new-token limit of the scoring code.

**Wrong type.** Words whose label depends on context ("दिल्ली", [`test-766`](../results/error_examples_qwen3-1.7b.md#test-766); "टीम इंडिया", [`test-656`](../results/error_examples_qwen3-1.7b.md#test-656); "राष्ट्रपति भवन", [`test-689`](../results/error_examples_qwen3-1.7b.md#test-689)); village names read as people ("भोसरी", [`test-674`](../results/error_examples_qwen3-1.7b.md#test-674); "मालगो", [`test-48`](../results/error_examples_qwen3-1.7b.md#test-48)).

**Invented names.** Common words treated as names ("प्रकृति", [`test-742`](../results/error_examples_qwen3-1.7b.md#test-742); "परिषद", [`test-114`](../results/error_examples_qwen3-1.7b.md#test-114)); places the gold does not list ("पानीपत", [`test-514`](../results/error_examples_qwen3-1.7b.md#test-514)); object and film names ("कोहिनूर", [`test-819`](../results/error_examples_qwen3-1.7b.md#test-819); "वूल्वरिन", [`test-180`](../results/error_examples_qwen3-1.7b.md#test-180)).

## 3. Gemma-3-1b-it

Right: 1,536 of 1,929. Wrong: 393. Invented: 313. Sentences with at least one error: 404 of 867. Read: 48 of its 706 mistakes.

| Kind of mistake on a real name | Names | Share of its 393 |
|---|---|---|
| Wrong edges | 177 | 45% |
| Missed completely | 154 | 39% |
| Invalid answer | 25 | 6% |
| Wrong type | 37 | 9% |

Right by name length: one word 81%, two words 83%, three or more 67%.

**Wrong edges.** 76 too long, 76 too short, 25 shifted. Extra words in front ("राजस्थान स्कूल शिक्षा परिषद्", [`test-753`](../results/error_examples_gemma-3-1b-it.md#test-753); "दक्षिण दिल्ली", [`test-420`](../results/error_examples_gemma-3-1b-it.md#test-420)); bracketed abbreviations dropped ([`test-536`](../results/error_examples_gemma-3-1b-it.md#test-536)); hyphenated names split ("लेह - लद्दाख", [`test-303`](../results/error_examples_gemma-3-1b-it.md#test-303)); "X सरकार" phrases ([`test-620`](../results/error_examples_gemma-3-1b-it.md#test-620), [`test-767`](../results/error_examples_gemma-3-1b-it.md#test-767), [`test-213`](../results/error_examples_gemma-3-1b-it.md#test-213)); two names joined ([`test-597`](../results/error_examples_gemma-3-1b-it.md#test-597)).

**Missed names.** Organisations ("यूरोपीय मुद्रा कोष", [`test-164`](../results/error_examples_gemma-3-1b-it.md#test-164); "मनोदर्पण", [`test-111`](../results/error_examples_gemma-3-1b-it.md#test-111); [`test-519`](../results/error_examples_gemma-3-1b-it.md#test-519)); repeated names ("रिलायंस", [`test-534`](../results/error_examples_gemma-3-1b-it.md#test-534); "आईपीएल", [`test-656`](../results/error_examples_gemma-3-1b-it.md#test-656); 22 names over the whole test split). Gemma misses the most names of the three.

**Invalid answers.** 16 answers. 15 start with a stray Cyrillic fragment ("жений") and 1 with "**". In 10 of them a usable JSON follows ([`test-151`](../results/error_examples_gemma-3-1b-it.md#test-151), [`test-513`](../results/error_examples_gemma-3-1b-it.md#test-513), [`test-801`](../results/error_examples_gemma-3-1b-it.md#test-801)); in the others the model continues the sentence ([`test-30`](../results/error_examples_gemma-3-1b-it.md#test-30), [`test-732`](../results/error_examples_gemma-3-1b-it.md#test-732)). The cause is not known. Lenient scoring would give F1 0.773 instead of 0.770; the reported score stays strict.

**Wrong type.** Places read as people ("राजसमंद", [`test-609`](../results/error_examples_gemma-3-1b-it.md#test-609); "गाजियाबाद", [`test-396`](../results/error_examples_gemma-3-1b-it.md#test-396); "प्योंगयांग", [`test-699`](../results/error_examples_gemma-3-1b-it.md#test-699)); organisations read as places ([`test-679`](../results/error_examples_gemma-3-1b-it.md#test-679), [`test-101`](../results/error_examples_gemma-3-1b-it.md#test-101)); "दिल्ली" ([`test-766`](../results/error_examples_gemma-3-1b-it.md#test-766)).

**Invented names.** Extra place and organisation names ("चीन", [`test-861`](../results/error_examples_gemma-3-1b-it.md#test-861); "मेक्सिको", [`test-771`](../results/error_examples_gemma-3-1b-it.md#test-771); "कश्मीर पुलिस", [`test-696`](../results/error_examples_gemma-3-1b-it.md#test-696)); common words or events treated as names ("सदर", [`test-664`](../results/error_examples_gemma-3-1b-it.md#test-664); "मकर संक्रांति", [`test-742`](../results/error_examples_gemma-3-1b-it.md#test-742)).

## 4. SmolLM2-1.7B-Instruct

Right: 1,459 of 1,929. Wrong: 470. Invented: 326. Sentences with at least one error: 434 of 867. Read: 46 of its 796 mistakes.

| Kind of mistake on a real name | Names | Share of its 470 |
|---|---|---|
| Wrong edges | 183 | 39% |
| Missed completely | 147 | 31% |
| Invalid answer | 80 | 17% |
| Wrong type | 60 | 13% |

Right by name length: one word 79%, two words 77%, three or more 61%.

**Wrong edges.** 103 too long, 71 too short, 9 shifted: names run long more often than with the other two. Neighbouring words pulled in ("सीओ सदर इरफान नासिर खान", [`test-664`](../results/error_examples_smollm2-1.7b-instruct.md#test-664); "हुसैनाबाद एसडीपीओ", [`test-456`](../results/error_examples_smollm2-1.7b-instruct.md#test-456); "पूर्वी गोदावरी जिला पुलिस", [`test-71`](../results/error_examples_smollm2-1.7b-instruct.md#test-71)); two names joined ([`test-109`](../results/error_examples_smollm2-1.7b-instruct.md#test-109)); words dropped ("सीता मन्दिर" answered as "सीता", [`test-738`](../results/error_examples_smollm2-1.7b-instruct.md#test-738); "सविता ( पुनिया )", [`test-613`](../results/error_examples_smollm2-1.7b-instruct.md#test-613)).

**Missed names.** Organisations ("सेवायन ट्रस्ट", [`test-116`](../results/error_examples_smollm2-1.7b-instruct.md#test-116); [`test-164`](../results/error_examples_smollm2-1.7b-instruct.md#test-164)); places ("कर्पूरी चौक", [`test-546`](../results/error_examples_smollm2-1.7b-instruct.md#test-546); "सेंट पीटर्सबर्ग", [`test-861`](../results/error_examples_smollm2-1.7b-instruct.md#test-861)); 25 names lost to repeats over the whole test split.

**Invalid answers.** 6 answers, all cut off mid-JSON. Five are long name lists of 10 to 19 names ([`test-552`](../results/error_examples_smollm2-1.7b-instruct.md#test-552), [`test-226`](../results/error_examples_smollm2-1.7b-instruct.md#test-226), [`test-327`](../results/error_examples_smollm2-1.7b-instruct.md#test-327)); one ([`test-92`](../results/error_examples_smollm2-1.7b-instruct.md#test-92)) has only 3 real names but kept generating entries. They cost the most names of the three.

**Wrong type.** The most of the three. Organisations read as people ("हिजबुल मुजाहिदीन", [`test-760`](../results/error_examples_smollm2-1.7b-instruct.md#test-760); "हेराल्ड सन", [`test-457`](../results/error_examples_smollm2-1.7b-instruct.md#test-457)); places read as organisations or people ("आयरलैंड", [`test-440`](../results/error_examples_smollm2-1.7b-instruct.md#test-440); "मोरक्को", [`test-503`](../results/error_examples_smollm2-1.7b-instruct.md#test-503)).

**Invented names.** A title read as an organisation ("सलाम - ए - इश्क", [`test-200`](../results/error_examples_smollm2-1.7b-instruct.md#test-200)); the bracketed abbreviation listed separately ("भाजपा", [`test-536`](../results/error_examples_smollm2-1.7b-instruct.md#test-536)); common words treated as names ("शिक्षा क्षेत्र", [`test-821`](../results/error_examples_smollm2-1.7b-instruct.md#test-821); "करवाचौथ", [`test-742`](../results/error_examples_smollm2-1.7b-instruct.md#test-742); "ईशान कोण", [`test-670`](../results/error_examples_smollm2-1.7b-instruct.md#test-670)).

## 5. Possible fixes (all models)

| Problem | Fix |
|---|---|
| Wrong edges | One consistent rule for titles, brackets and hyphens in the labels. The test labels themselves are not fully consistent, so part of this cannot be trained away |
| Missed names | Check that training answers list every mention; more data or training, especially for organisations |
| Cut-off answers (Qwen, SmolLM2) | Raise the 384-token limit and rescore (needs a Kaggle rerun). For Qwen, F1 would rise from 0.799 to at most about 0.810 |
| Stray token before the answer (Gemma) | Force the answer to begin with `{` (constrained decoding) |
| Wrong type | Little; part of it is ambiguity in the labels |
| Invented names | A human recheck of the test labels, since some extras are names the gold left out |

## 6. Limits of this analysis
- Only samples were read: 42 of Qwen's 610 mistakes, 48 of Gemma's 706 and 46 of SmolLM2's 796, by one reader. Rare causes may be missing.
- The samples take the same number per kind, so rare kinds are over-represented compared with their share.
- A kind not mentioned for a model means it was not seen in that sample, not that the model never does it.
- The test labels were corrected by people, but the examples above show they are not fully consistent.
