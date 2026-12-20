import importlib.util
import json
import math
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("collect", REPO / "scripts" / "collect.py")
collect = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collect)


def test_verdict():
    assert collect.verdict(0.002, [0.001, 0.002, 0.003])[0] == "within"
    assert collect.verdict(0.00100004, [0.0010001, 0.002, 0.003])[0] == "outside"
    assert collect.verdict(0.0010001, [0.00100014, 0.002, 0.003])[0] == "within"          # the printed digits' rounding
    v = collect.verdict(0.001, [0.002, 0.002, 0.002])
    assert v[0] == "outside" and v[5] == pytest.approx(2)
    assert collect.verdict(0.001, [0.002, math.nan, 0.002])[0] == "diverged"


def fake(tmp, skip=(), code="x"):
    for r in (REPO / "data" / "runs.tsv").read_text().splitlines()[1:]:
        rid, *_, seed = r.split("\t")
        if rid in skip:
            continue
        (tmp / "runs" / rid).mkdir(parents=True)
        t = {k: 0.001 * (1 + int(seed)) for k in ("nmse", "mse", "mae")}
        (tmp / "runs" / rid / "result.json").write_text(json.dumps(dict(
            test_best=t, test_last=t, test_identity=t, diverged_at=None, best_epoch=99, epochs_run=100, train_seconds=1.0,
            torch="t", test_pairs=1, best_dev_nmse=0.001,
            code_sha256=code if seed == "0" else "x")))
    return ["--runs", str(tmp / "runs"), "--out", str(tmp / "out")]


def test_all_168_cells_disagreements_first(tmp_path):
    cells = collect.main(fake(tmp_path))
    assert len(cells) == 168
    v = [c["verdict"] for c in cells]
    assert v == sorted(v, key=lambda x: x == "within") and {"within", "outside"} == set(v)


def test_missing_run_and_mixed_code_are_refused(tmp_path):
    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    a = fake(tmp_path / "a", skip=("fno__dam__bc__s1",))
    with pytest.raises(SystemExit, match="1 of 168"):
        collect.main(a)
    assert len(collect.main(a + ["--partial"])) == 165
    with pytest.raises(SystemExit, match="versions"):
        collect.main(fake(tmp_path / "b", code="y"))
