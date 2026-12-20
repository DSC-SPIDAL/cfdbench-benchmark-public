#!/usr/bin/env python3
"""One worker for one GPU: take the next unclaimed run from data/runs.tsv, train it, repeat until none is left.

    python scripts/worker.py <gpu>            (one per GPU, as many as there are free GPUs)

A claim is an exclusive lock (flock) on claims/<run_id>.lock, taken without waiting. The kernel grants it to one process
only, so two workers never hold the same run; the training process inherits the open lock, so the claim lasts until BOTH
the worker and its training process are gone. A crash or a reboot frees it by itself, and the next worker continues that
run from its resume.pt. Done = runs/<run_id>/result.json. A run that fails twice is left in failed/ and not taken again
until that file is removed.

Stop: create the file stop/gpu<gpu>; the run in hand is saved at the end of its epoch and released.
The log's marker lines are RUN_START, RUN_DONE and, at the end, CHAIN_EXIT=0.
"""
import csv
import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_FAILS = 2


def say(text):
    print(f"=== {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {text}", flush=True)


def claim(run_id):
    """The open, locked file of this run, or None when another worker (or its training process) holds it."""
    f = open(ROOT / "claims" / f"{run_id}.lock", "a+")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        return None
    return f


def fails(run_id):
    p = ROOT / "failed" / run_id
    return len(p.read_text().splitlines()) if p.exists() else 0


def is_done(run_id):
    return (ROOT / "runs" / run_id / "result.json").exists()


def command(r, stop):
    py = os.environ.get("CFDB_TRAIN") or f"{sys.executable} -m cfdbench_bench.train"     # CFDB_TRAIN: the tests' stand-in
    return py.split() + ["--model", r["model"], "--problem", r["problem"], "--combo", r["combo"], "--seed", r["seed"],
                         "--out", str(ROOT / "runs" / r["run_id"]), "--stop-file", str(stop)]


def main(gpu):
    for d in ("claims", "failed", "runs", "stop"):
        (ROOT / d).mkdir(exist_ok=True)
    stop = ROOT / "stop" / f"gpu{gpu}"
    stop.unlink(missing_ok=True)
    with open(ROOT / "data" / "runs.tsv", newline="") as f:
        runs = list(csv.DictReader(f, delimiter="\t"))
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=str(ROOT / "src"),
               OMP_NUM_THREADS="4")
    say(f"WORKER gpu {gpu}: {len(runs)} runs listed, {sum(is_done(r['run_id']) for r in runs)} done")
    while not stop.exists():
        for r in runs:
            rid = r["run_id"]
            if is_done(rid) or fails(rid) >= MAX_FAILS:
                continue
            lock = claim(rid)
            if lock is None:
                continue
            if is_done(rid):                       # it finished between the look and the lock
                lock.close()
                continue
            break
        else:
            break                                  # nothing left to take
        what = f"cfdbench {r['model']}/{r['problem']}/{r['combo']} s{r['seed']}"
        (ROOT / "runs" / rid).mkdir(exist_ok=True)
        say(f"RUN_START {what} {ROOT / 'runs' / rid}")
        lock.seek(0)
        lock.truncate()
        lock.write(f"gpu {gpu} worker {os.getpid()} since {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
        lock.flush()
        t = time.time()
        with open(ROOT / "runs" / rid / "stderr.txt", "a") as err:
            code = subprocess.run(command(r, stop), env=env, pass_fds=[lock.fileno()], cwd=ROOT, stdout=subprocess.DEVNULL,
                                  stderr=err).returncode
        if code == 3:
            say(f"stopped {what} at an epoch's end; it continues from there under the next worker")
        elif code == 0 and is_done(rid):
            say(f"RUN_DONE {what} EXIT=0 {time.time() - t:.0f}s")
        else:
            with open(ROOT / "failed" / rid, "a") as f:
                f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} gpu {gpu} exit {code}\n")
            say(f"RUN_DONE {what} EXIT={code or 1}")
            time.sleep(float(os.environ.get("CFDB_FAIL_PAUSE", "30")))
        lock.close()
    left = [r["run_id"] for r in runs if not is_done(r["run_id"])]
    say(f"WORKER gpu {gpu} ends: {len(runs) - len(left)} of {len(runs)} done, {len(left)} not done"
        + (" (stopped on request)" if stop.exists() else " (others hold them, or failed/ lists them)" if left else ""))
    stop.unlink(missing_ok=True)
    say("CHAIN_EXIT=0")


if __name__ == "__main__":
    main(int(sys.argv[1]))
