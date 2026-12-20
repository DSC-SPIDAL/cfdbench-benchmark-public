"""The data path against numbers recorded before any model was trained (tests/identity_reference.json: pair counts, case
counts and the Identity row, computed by a separate script). Needs the data: set CFDB_DATA. Slow for the cylinder (minutes)."""
import json
from pathlib import Path

import pytest

from cfdbench_bench import data, metrics

REF = json.loads((Path(__file__).parent / "identity_reference.json").read_text())
CELLS = [(p, c) for p in data.PROBLEMS for c in data.COMBOS]
needs_data = pytest.mark.skipif(not data.data_root().is_dir(), reason="CFDB_DATA is not there")


@needs_data
@pytest.mark.parametrize("problem,combo", CELLS)
def test_split_pairs_and_identity_row(problem, combo):
    ref = REF[f"{problem}/{combo}"]
    parts = data.split(problem, combo)
    assert [len(parts[k]) for k in ("train", "dev", "test")] == ref["n_cases"]
    assert not set(parts["train"]) & set(parts["test"]) and not set(parts["dev"]) & set(parts["test"])
    assert [f"{d.parent.name}/{d.name}" for d in parts["test"]] == ref["test_cases"]
    test = data.Pairs(problem, parts["test"])
    test.normalise([0] * 6, [1] * 6)
    assert len(test) == ref["n_test_pairs"]
    got = metrics.evaluate(lambda u, v, m, o: u, test)
    for k in ("nmse", "mse", "mae"):
        assert got[k] == pytest.approx(ref[k], rel=3e-6)


@needs_data
@pytest.mark.parametrize("problem", data.PROBLEMS)
def test_train_pairs(problem):
    ref = REF[f"{problem}/geo"]
    assert len(data.Pairs(problem, data.split(problem, "geo")["train"])) == ref["n_train_pairs"]
