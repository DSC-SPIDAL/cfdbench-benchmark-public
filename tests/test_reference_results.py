"""reference_results/ is consistent with itself and with data/published.tsv: every verdict recomputed from runs.tsv."""
import csv
import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("collect", REPO / "scripts" / "collect.py")
collect = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collect)


def rows(p):
    with open(REPO / p, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def test_every_verdict_from_the_runs_table():
    rec = json.loads((REPO / "reference_results" / "reproduction.json").read_text())
    runs = {(f"{r['problem']}/{r['combo']}", r["model"], r["seed"]): r for r in rows("reference_results/runs.tsv")}
    assert len(runs) == 168 and rec["runs_done"] == 168
    cells = {(c["task"], c["model"], c["metric"]): c for c in rec["cells"]}
    pub = rows("data/published.tsv")
    assert len(cells) == len(pub) == 168
    within = 0
    for p in pub:
        c = cells[(p["task"], p["model"], p["metric"])]
        v = collect.verdict(float(p["value"]), [float(runs[(p["task"], p["model"], s)]["test_best_" + p["metric"]]) for s in "012"])
        assert c["verdict"] == v[0] and c["published"] == p["value"] and c["ours"] == pytest.approx(v[1]) and c["ratio"] == pytest.approx(v[5])
        within += v[0] == "within"
    assert rec["counts"]["all"]["within"] == within


def test_readme_shows_the_headline_table():
    assert (REPO / "reference_results" / "HEADLINE.md").read_text().strip() in (REPO / "README.md").read_text()


def test_one_weight_per_run():
    w = rows("weights/MANIFEST.tsv")
    assert [r["run_id"] for r in w] == [r["run_id"] for r in rows("data/runs.tsv")] and all(len(r["sha256"]) == 64 for r in w)
