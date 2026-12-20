"""Training end to end on the smallest task (tube BC), CPU, two epochs: needs the data. A run stopped after an epoch and
started again gives the same weights as one that was never stopped."""
import json

import pytest
import torch

from cfdbench_bench import data, train

pytestmark = pytest.mark.skipif(not data.data_root().is_dir(), reason="CFDB_DATA is not there")


def args(model, out, *more):
    return ["--model", model, "--problem", "tube", "--combo", "bc", "--seed", "1", "--epochs", "2", "--out", str(out), *more]


@pytest.mark.parametrize("model", ["fno", "unet"])
def test_resume_equals_uninterrupted(model, tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    torch.set_num_threads(8)
    assert train.main(args(model, tmp_path / "a")) == 0
    stop = tmp_path / "stop"
    stop.touch()
    assert train.main(args(model, tmp_path / "b", "--stop-file", str(stop))) == 3
    assert not (tmp_path / "b" / "result.json").exists() and (tmp_path / "b" / "resume.pt").exists()
    with pytest.raises(SystemExit, match="other settings"):
        train.main(args(model, tmp_path / "b", "--lr", "0.5"))
    assert train.main(args(model, tmp_path / "b", "--stop-file", str(tmp_path / "none"))) == 0
    a, b = (torch.load(tmp_path / k / "last.pt", weights_only=True)["net"] for k in "ab")
    assert all(torch.allclose(a[k].float() if not a[k].is_complex() else a[k], b[k].float() if not b[k].is_complex() else b[k],
                              rtol=1e-5, atol=1e-7) for k in a)
    r = json.loads((tmp_path / "b" / "result.json").read_text())
    assert r["test_identity"]["nmse"] == pytest.approx(0.1001696, rel=3e-6)          # the paper's Table 13, Identity, BC
    assert r["epochs_run"] == 2 and not (tmp_path / "b" / "resume.pt").exists()
    assert len((tmp_path / "b" / "epochs.jsonl").read_text().splitlines()) == 2
