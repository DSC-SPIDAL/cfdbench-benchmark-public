"""Apply the search's rule: per model the rate with the lowest mean, over the two search seeds, of the best dev NMSE.
Writes data/lr_search.tsv and the two rates in data/train_config.json. Refuses an incomplete search."""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
t = {}
for p in ROOT.glob("runs_search/*/result.json"):
    r = json.loads(p.read_text())
    s = r["settings"]
    t.setdefault((s["model"], s["lr"]), {})[s["seed"]] = (math.inf if r["diverged_at"] is not None else r["best_dev_nmse"],
                                                          r["best_epoch"])
if sorted(len(v) for v in t.values()) != [2] * 10:
    raise SystemExit(f"the search is not complete: {sum(len(v) for v in t.values())} of 20 runs")
cfg = json.loads((ROOT / "data" / "train_config.json").read_text())
rows = []
for m in ("fno", "unet"):
    mean = {lr: (v[100][0] + v[101][0]) / 2 for (mm, lr), v in t.items() if mm == m}
    best = min(mean, key=mean.get)
    cfg["models"][m]["lr"] = best
    for lr in sorted(mean):
        v = t[(m, lr)]
        rows.append([m, lr, f"{v[100][0]:.6e}", f"{v[101][0]:.6e}", f"{mean[lr]:.6e}", v[100][1], v[101][1], "chosen" if lr == best else ""])
    if best in (min(mean), max(mean)):
        print(f"WARNING: {m}'s best rate {best} is at the edge of the grid")
with open(ROOT / "data" / "lr_search.tsv", "w", newline="") as f:
    w = csv.writer(f, delimiter="\t", lineterminator="\n")
    w.writerow(["model", "lr", "best_dev_nmse_seed100", "best_dev_nmse_seed101", "mean", "best_epoch_seed100", "best_epoch_seed101", "chosen"])
    w.writerows(rows)
(ROOT / "data" / "train_config.json").write_text(json.dumps(cfg, indent=1) + "\n")
print((ROOT / "data" / "lr_search.tsv").read_text())
