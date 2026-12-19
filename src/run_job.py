"""run_job.py - entry point for ONE job in its own process (started by gpu_pool.run_jobs).
The parent sets CUDA_VISIBLE_DEVICES to a single GPU before this process starts.
Usage: python run_job.py <job.json>"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())

job = json.load(open(sys.argv[1]))
kind, args = job["kind"], job["args"]
print(f"[run_job] {job['name']} kind={kind} CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}", flush=True)
if kind == "train":
    import train_lora

    result = train_lora.train_run(args)
elif kind == "bakeoff":
    import bakeoff

    result = bakeoff.run_model(**args)
elif kind == "loss_filter":
    import train_lora

    result = train_lora.build_loss_filtered(args)
elif kind == "eval":
    import eval_adapter

    result = eval_adapter.eval_run(args)
else:
    raise ValueError(f"unknown job kind {kind!r}")
tmp = job["result_file"] + ".tmp"
json.dump(result, open(tmp, "w"), ensure_ascii=False)
os.replace(tmp, job["result_file"])  # atomic: the parent only sees complete results
print(f"[run_job] {job['name']} finished", flush=True)
