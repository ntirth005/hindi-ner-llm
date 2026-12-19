"""bakeoff.py - score one base model (zero-shot and few-shot) on the validation sample. One job per model."""
import json
import os
import time

import numpy as np

import hindi_ner as H


def run_model(model_id, eval_file, out_dir, max_new_tokens=384, batch_size=16):
    """eval_file: {"sentences": [...], "golds": [[{text,type}]], "shots": [[sent, json]], "modes": ["zero","few"]}.
    Writes <out_dir>/<org>__<name>.json atomically and returns the record."""
    import torch

    ev = json.load(open(eval_file))
    sentences, golds, shots = ev["sentences"], ev["golds"], [tuple(s) for s in ev["shots"]]
    rec = {"model": model_id, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    t0 = time.time()
    model, tok, dtype = H.load_model(model_id)
    rec.update(load_s=round(time.time() - t0, 1), dtype=str(dtype), params_b=sum(p.numel() for p in model.parameters()) / 1e9)
    rec.update(H.token_stats(tok, sentences))
    print(f"{model_id}: params {rec['params_b']:.3f}B | dtype {dtype} | {rec['tok_per_word']:.2f} tok/word | {rec['tok_per_sent']:.1f} tok/sent", flush=True)
    for mode in ev["modes"]:
        msgs = [H.build_messages(s, shots if mode == "few" else ()) for s in sentences]
        outs, secs, peak = H.generate_batch(model, tok, msgs, max_new_tokens=max_new_tokens, batch_size=batch_size)
        parsed = [H.parse_output(o) for o in outs]
        lenient = [H.parse_output(o, lenient=True)[0] for o in outs]
        rec[mode] = dict(secs=round(secs, 1), sec_per_sent=secs / len(sentences), peak_gb=peak,
                         invalid_rate=float(np.mean([p[1] != "ok" for p in parsed])),
                         unrecoverable_rate=float(np.mean([x is None for x in lenient])),
                         strict=H.score(golds, [p[0] for p in parsed]), lenient=H.score(golds, lenient), outputs=outs)
        print(f"  {mode:>4}-shot: F1 {rec[mode]['strict']['overall']['f1']:.3f} (lenient {rec[mode]['lenient']['overall']['f1']:.3f}) "
              f"| invalid {rec[mode]['invalid_rate']:.1%} | {secs:.0f}s | peak {peak:.1f}GB", flush=True)
        print("        sample output:", outs[0][:160].replace("\n", " "), flush=True)
    fn = os.path.join(out_dir, model_id.replace("/", "__") + ".json")
    json.dump(rec, open(fn + ".tmp", "w"), ensure_ascii=False)
    os.replace(fn + ".tmp", fn)  # atomic: a crash never leaves a half-written result
    return {"model": model_id, "file": fn, "few_f1": rec[ev["modes"][-1]]["strict"]["overall"]["f1"]}
