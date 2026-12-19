"""gpu_pool.py - run independent jobs in parallel, ONE job per GPU.

Why: our work is many independent runs (pilot grid, two seeds, ablation arms, bake-off models).
Each job runs in its own Python process with CUDA_VISIBLE_DEVICES set to one GPU, so every run is a
plain single-GPU run with identical settings (effective batch 16) whether the machine has 1 or 2 GPUs.
On Kaggle T4 x2 two jobs run at once (~2x throughput). Distributed training was deliberately not used.

A job is a dict: {"name": str, "kind": "train" | "bakeoff" | "loss_filter", "args": {...}, "after": [names]}.
`after` lists jobs that must finish successfully before this one starts.
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def n_gpus():
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
        return sum(1 for l in out.splitlines() if l.startswith("GPU "))
    except FileNotFoundError:
        return 0


def _tail(path, n):
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return "".join(fh.readlines()[-n:])
    except FileNotFoundError:
        return ""


def _check_dependencies(jobs):
    """Every `after` must name a job in the list, and there must be no cycle (so the queue can never stall)."""
    names = [j["name"] for j in jobs]
    assert len(names) == len(set(names)), "job names must be unique"
    deps = {j["name"]: list(j.get("after", [])) for j in jobs}
    for n, ds in deps.items():
        for d in ds:
            if d not in deps:
                raise ValueError(f"job {n!r} waits for unknown job {d!r}")
    done = set()
    while len(done) < len(deps):
        ready = [n for n, ds in deps.items() if n not in done and all(d in done for d in ds)]
        if not ready:
            raise ValueError(f"dependency cycle among {sorted(set(deps) - done)}")
        done.update(ready)


def run_jobs(jobs, work_dir="jobs", slots=None, poll=10):
    """Run jobs, at most one per GPU at a time. Returns {name: result dict or None}.
    slots: override the number of parallel slots (default = number of GPUs, or 1 on CPU)."""
    os.makedirs(work_dir, exist_ok=True)
    _check_dependencies(jobs)
    g = n_gpus()
    slots = slots or max(1, g)
    devices = [str(i) for i in range(g)] if g else [""] * slots
    print(f"[gpu_pool] {g} GPU(s) visible -> {slots} parallel slot(s); {len(jobs)} job(s)")
    pending, running, results, status = list(jobs), {}, {}, {}
    free = list(range(slots))
    t0 = time.time()
    while pending or running:
        # start whatever is ready
        for job in list(pending):
            if not free:
                break
            deps = job.get("after", [])
            if any(status.get(d) == "failed" for d in deps):
                pending.remove(job)
                status[job["name"]], results[job["name"]] = "failed", None
                print(f"[gpu_pool] SKIP {job['name']}: a job it depends on failed")
                continue
            if not all(status.get(d) == "ok" for d in deps):
                continue
            slot = free.pop(0)
            jf = os.path.join(work_dir, f"{job['name']}.job.json")
            rf = os.path.join(work_dir, f"{job['name']}.result.json")
            lf = os.path.join(work_dir, f"{job['name']}.log")
            json.dump({**job, "result_file": rf}, open(jf, "w"), ensure_ascii=False)
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": devices[slot % len(devices)], "PYTHONUNBUFFERED": "1",
                   "TOKENIZERS_PARALLELISM": "false"}
            proc = subprocess.Popen([sys.executable, os.path.join(HERE, "run_job.py"), jf], stdout=open(lf, "w"),
                                    stderr=subprocess.STDOUT, env=env, cwd=os.getcwd())
            running[job["name"]] = (proc, slot, rf, lf, time.time())
            pending.remove(job)
            where = f"GPU {devices[slot % len(devices)]}" if g else "CPU"
            print(f"[gpu_pool] {time.time() - t0:7.0f}s START {job['name']} on {where} (log: {lf})")
        # reap finished jobs
        for name, (proc, slot, rf, lf, ts) in list(running.items()):
            if proc.poll() is None:
                continue
            del running[name]
            free.append(slot)
            mins = (time.time() - ts) / 60
            if proc.returncode == 0 and os.path.exists(rf):
                status[name], results[name] = "ok", json.load(open(rf))
                print(f"[gpu_pool] {time.time() - t0:7.0f}s DONE  {name} in {mins:.1f} min\n{_tail(lf, 3)}")
            else:
                status[name], results[name] = "failed", None
                print(f"[gpu_pool] {time.time() - t0:7.0f}s FAIL  {name} (exit {proc.returncode}) after {mins:.1f} min. Last log lines:\n{_tail(lf, 30)}")
        time.sleep(poll if running else 0)
    print(f"[gpu_pool] all done in {(time.time() - t0) / 60:.1f} min: " + ", ".join(f"{k}={v}" for k, v in status.items()))
    return results
