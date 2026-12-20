"""Verdicts: each published FNO and U-Net cell against our three seeds. Reads runs/*/result.json; writes results/:
reproduction.json, REPRODUCTION.md (every cell), HEADLINE.md (the summary) and runs.tsv (every run's numbers).

    collect.py [--partial] [--runs DIR] [--out DIR]     (--partial: also when some runs are missing; their cells are left out)

Our value is the mean of the three seeds' test metric at the epoch with the lowest dev NMSE ("best"); the same at the last
epoch is kept beside it. The verdict compares the published value, at its printed 7 decimals, with the range of our seeds:
  within   min - 0.5e-7 <= published <= max + 0.5e-7
  outside  anything else, with ratio = our mean / published
A cell with a diverged seed has no mean: it is "diverged" and is listed with the disagreements. The order of every table is
disagreements first, the largest |log ratio| first.
"""
import argparse
import csv
import json
import math
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HALF_DIGIT = 0.5e-7
# Cells where the paper's own number is probably a copy error (README, "The paper's numbers")
SUSPECT = {("cavity/prop", "unet", "mse"): "equals the Identity row's MSE digit for digit",
           ("cavity/bc", "unet", "mae"): "equals the same cell's NMSE digit for digit"}


def verdict(published, values):
    """(verdict, mean, sd, lo, hi, ratio) of one cell from its seeds' values."""
    if any(v is None or not math.isfinite(v) for v in values):
        return "diverged", None, None, None, None, None
    mean, lo, hi = st.fmean(values), min(values), max(values)
    ok = lo - HALF_DIGIT <= published <= hi + HALF_DIGIT
    return "within" if ok else "outside", mean, st.stdev(values), lo, hi, mean / published


def geo_mean(x):
    return math.exp(st.fmean(math.log(v) for v in x)) if x else None


def headline(cells, runs):
    """The summary table: per problem and model, where our mean lies. Ratios leave out the two SUSPECT cells."""
    L = ["| problem (paper's table) | model | cells | within our seeds' range | ours lower | ours higher | within a factor of 2 | "
         "ours / published: NMSE | MSE | MAE | best epoch in the last ten |", "|" + "---|" * 11]
    for t, p in ((12, "cavity"), (13, "tube"), (14, "dam"), (15, "cylinder"), (None, "all")):
        for m, name in (("fno", "FNO"), ("unet", "U-Net")):
            x = [c for c in cells if c["model"] == m and p in ("all", c["task"].split("/")[0])]
            if not x:
                continue
            r = [c["ratio"] for c in x if c["ratio"]]
            out = [c["ratio"] for c in x if c["verdict"] == "outside"]
            g = [geo_mean([c["ratio"] for c in x if c["metric"] == k and c["ratio"] and not c["note"]]) for k in ("nmse", "mse", "mae")]
            q = [z for z in runs if z["model"] == m and p in ("all", z["problem"])]
            L.append(f"| {p}{f' ({t})' if t else ''} | {name} | {len(x)} | {sum(c['verdict'] == 'within' for c in x)} | "
                     f"{sum(v < 1 for v in out)} | {sum(v > 1 for v in out)} | {sum(0.5 <= v <= 2 for v in r)} | "
                     + " | ".join("-" if v is None else format(v, ".2g") for v in g)
                     + f" | {sum(int(z['best_epoch']) > int(z['epochs_run']) - 10 for z in q)} of {len(q)} |")
    return "\n".join(L)


def main(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("--partial", action="store_true")
    a.add_argument("--runs", default=str(ROOT / "runs"))
    a.add_argument("--out", default=str(ROOT / "results"))
    a = a.parse_args(argv)
    with open(ROOT / "data" / "published.tsv", newline="") as f:
        pub = list(csv.DictReader(f, delimiter="\t"))
    with open(ROOT / "data" / "runs.tsv", newline="") as f:
        runs = list(csv.DictReader(f, delimiter="\t"))
    res, missing, table = {}, [], []
    for r in runs:
        p = Path(a.runs) / r["run_id"] / "result.json"
        if p.exists():
            x = res[(f"{r['problem']}/{r['combo']}", r["model"], r["seed"])] = json.loads(p.read_text())
            row = dict(r, machine="Colab" if (p.parent / "colab_done.json").exists() else "workstation", torch=x["torch"],
                       epochs_run=x["epochs_run"], best_epoch=x["best_epoch"], train_seconds=x["train_seconds"],
                       test_pairs=x["test_pairs"], best_dev_nmse=x["best_dev_nmse"])
            for k in ("best", "last"):
                for m in ("nmse", "mse", "mae"):
                    row[f"test_{k}_{m}"] = None if x["diverged_at"] is not None else x[f"test_{k}"][m]
            table.append(row)
        else:
            missing.append(r["run_id"])
    if missing and not a.partial:
        raise SystemExit(f"{len(missing)} of {len(runs)} runs are not done (first: {missing[0]}); --partial reads the rest")
    codes = {x["code_sha256"] for x in res.values()}
    if len(codes) > 1:
        raise SystemExit(f"the runs were trained by {len(codes)} versions of the code: {sorted(codes)}")
    cells = []
    for c in pub:
        seeds = [res.get((c["task"], c["model"], s)) for s in ("0", "1", "2")]
        if None in seeds:
            continue
        get = lambda key: [None if s["diverged_at"] is not None else s[key][c["metric"]] for s in seeds]  # noqa: E731
        best, last = get("test_best"), get("test_last")
        v, mean, sd, lo, hi, ratio = verdict(float(c["value"]), best)
        cells.append(dict(table=int(c["table"]), task=c["task"], model=c["model"], metric=c["metric"], published=c["value"],
                          ours=mean, sd=sd, min=lo, max=hi, ratio=ratio, verdict=v, seeds=best,
                          ours_last_epoch=None if None in last else st.fmean(last), verdict_last_epoch=verdict(float(c["value"]), last)[0],
                          identity=seeds[0]["test_identity"][c["metric"]],
                          note=SUSPECT.get((c["task"], c["model"], c["metric"]), "")))
    cells.sort(key=lambda c: (c["verdict"] == "within", -abs(math.log(c["ratio"])) if c["ratio"] else -math.inf))
    count = {}
    for c in cells:
        for k in ("all", c["task"].split("/")[0], c["model"], c["metric"], f"{c['task'].split('/')[0]}/{c['model']}"):
            n = count.setdefault(k, {"cells": 0, "within": 0, "outside": 0, "diverged": 0})
            n["cells"] += 1
            n[c["verdict"]] += 1
    hours = {f"{m}/{t}": round(st.fmean(x["train_seconds"] for (tt, mm, _), x in res.items() if (tt, mm) == (t, m)) / 60, 2)
             for (t, m, _) in res}
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    (out / "reproduction.json").write_text(json.dumps(dict(
        rule=__doc__.split("The verdict", 1)[1].strip().replace("\n", " "), runs_done=len(res), runs_listed=len(runs),
        code_sha256=next(iter(codes), None), counts=count, mean_train_minutes=hours,
        diverged=[f"{m}/{t}/s{s}" for (t, m, s), x in res.items() if x["diverged_at"] is not None],
        within_at_last_epoch=sum(c["verdict_last_epoch"] == "within" for c in cells), clean_room="CLEANROOM.md",
        best_epoch_in_last_ten=sum(x["best_epoch"] > x["epochs_run"] - 10 for x in res.values()), cells=cells), indent=1) + "\n")
    with open(out / "runs.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, list(table[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(table)
    (out / "HEADLINE.md").write_text(headline(cells, table) + "\n")
    fmt = lambda x: "-" if x is None else f"{x:.7f}"  # noqa: E731
    L = [f"# Published cells against our three seeds ({len(res)} of {len(runs)} runs)", "",
         "| table | task | model | metric | published | ours (mean) | sd | min | max | ours / published | verdict | note |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in cells:
        L.append(f"| {c['table']} | {c['task']} | {c['model']} | {c['metric']} | {c['published']} | {fmt(c['ours'])} | {fmt(c['sd'])} | "
                 f"{fmt(c['min'])} | {fmt(c['max'])} | {'-' if c['ratio'] is None else format(c['ratio'], '.3g')} | {c['verdict']} | {c['note']} |")
    (out / "REPRODUCTION.md").write_text("\n".join(L) + "\n")
    print(json.dumps(count.get("all", {})), "->", out)
    return cells


if __name__ == "__main__":
    main()
