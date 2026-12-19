"""Rescores a published adapter on the test split and writes predictions. Needs a GPU (for example a Kaggle T4).

    pip install -e ".[all]"
    python3 tools/reproduce_test.py                              # the final model, Qwen3-1.7B
    python3 tools/reproduce_test.py --model gemma-3-1b-it
    python3 tools/reproduce_test.py --untrained --examples       # baseline: base model with the 6 hand-written examples

Downloads the base model, the adapter and the test split from Hugging Face. Writes <out>/<tag>.test.json (scores)
and <out>/<tag>.test.predictions.jsonl. The test split is for reporting only, never for choosing anything.
"""
import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import eval_adapter as E  # noqa: E402

MODELS = {"qwen3-1.7b": "Qwen/Qwen3-1.7B", "gemma-3-1b-it": "google/gemma-3-1b-it",
          "smollm2-1.7b-instruct": "HuggingFaceTB/SmolLM2-1.7B-Instruct"}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-1.7b", choices=list(MODELS))
    ap.add_argument("--hf-user", default="ntirth005")
    ap.add_argument("--untrained", action="store_true", help="score the base model without the adapter")
    ap.add_argument("--examples", action="store_true", help="put the 6 hand-written examples in the prompt (untrained baseline)")
    ap.add_argument("--out", default=str(ROOT / "results" / "reproduced"))
    a = ap.parse_args()
    adapter = None if a.untrained else f"{a.hf_user}/full30k-{a.model}-lr0.0005"
    tag = a.model + (".untrained" if a.untrained else ".tuned") + (".6examples" if a.examples else "")
    E.eval_run(dict(model_id=MODELS[a.model], adapter=adapter, shots="hand" if a.examples else "none",
                    split="test", tag=tag, out_dir=a.out, raw_dir=None))
