"""Counts of the shared run list, the runs in hand, and the GPU-hours left at the measured speed."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
runs = list(csv.DictReader(open(ROOT / "data" / "runs.tsv", newline=""), delimiter="\t"))
pairs = json.loads((ROOT / "tests" / "identity_reference.json").read_text())
done, busy, left, rate = {}, [], [], {}
# The locks the kernel lists, by inode. Read, never tried: a trial lock here could make a worker skip a free run.
held = {int(x.split()[5].split(":")[2]) for x in open("/proc/locks") if x.split()[1] == "FLOCK"}
for r in runs:
    rid = r["run_id"]
    p = ROOT / "runs" / rid / "result.json"
    if p.exists():
        x = json.loads(p.read_text())
        done[rid] = x
        rate.setdefault(r["model"], []).append((x["train_seconds"], x["train_pairs"] * x["epochs_run"]))
        continue
    left.append(r)
    lock = ROOT / "claims" / f"{rid}.lock"
    if lock.exists() and lock.stat().st_ino in held:
        log = ROOT / "runs" / rid / "epochs.jsonl"
        n = len(log.read_text().splitlines()) if log.exists() else 0
        busy.append(f"{rid}: epoch {n}, {lock.read_text().strip()}")
print(f"{len(done)} of {len(runs)} runs done, {len(busy)} running, {len(left) - len(busy)} waiting, "
      f"{sum(x['diverged_at'] is not None for x in done.values())} diverged")
for b in busy:
    print("  running", b)
for f in sorted((ROOT / "failed").glob("*")) if (ROOT / "failed").is_dir() else []:
    print("  FAILED", f.name, f.read_text().strip().replace("\n", "; "))
if rate:
    h = 0.0
    for r in left:
        rs = rate.get(r["model"]) or [x for v in rate.values() for x in v]
        big = sorted(rs, key=lambda t: -t[1])[:5]          # the largest runs so far: per-epoch overhead matters least
        h += sum(s for s, _ in big) / sum(n for _, n in big) * pairs[f"{r['problem']}/{r['combo']}"]["n_train_pairs"] * 100 / 3600
    print(f"about {h:.1f} GPU-hours left (training only, runs in hand counted whole); divide by the number of workers")
