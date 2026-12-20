"""The shared list: every run is taken once, whatever the number of workers, and a dead worker's run is taken again."""
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FAKE = '''
import sys, time, os, pathlib
a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
out = pathlib.Path(a["--out"]); root = out.parents[1]
with open(root / "starts.txt", "a") as f: f.write(out.name + "\\n")
(out / "pid").write_text(str(os.getpid()))
if out.name == os.environ.get("BAD"): sys.exit(7)
t = time.time()
while time.time() - t < float(os.environ.get("SECS", "0.05")):
    if os.path.exists(a["--stop-file"]): sys.exit(3)
    time.sleep(0.01)
(out / "result.json").write_text("{}")
'''


def make(tmp, n):
    (tmp / "scripts").mkdir()
    (tmp / "data").mkdir()
    shutil.copy(REPO / "scripts" / "worker.py", tmp / "scripts")
    (tmp / "fake.py").write_text(FAKE)
    rows = ["run_id\tmodel\tproblem\tcombo\tseed"] + [f"r{i}\tfno\tcavity\tprop\t{i}" for i in range(n)]
    (tmp / "data" / "runs.tsv").write_text("\n".join(rows) + "\n")


def start(tmp, gpu, **env):
    e = dict(os.environ, CFDB_TRAIN=f"{sys.executable} {tmp / 'fake.py'}", CFDB_FAIL_PAUSE="0", **env)
    return subprocess.Popen([sys.executable, str(tmp / "scripts" / "worker.py"), str(gpu)], env=e, stdout=subprocess.PIPE, text=True)


def starts(tmp):
    return (tmp / "starts.txt").read_text().split() if (tmp / "starts.txt").exists() else []


def wait_for(cond):
    for _ in range(500):
        if cond():
            return
        time.sleep(0.02)
    raise AssertionError("timed out")


def test_eight_workers_take_each_run_once(tmp_path):
    make(tmp_path, 60)
    ws = [start(tmp_path, g) for g in range(8)]
    outs = [w.communicate(timeout=60)[0] for w in ws]
    assert sorted(starts(tmp_path)) == sorted(f"r{i}" for i in range(60))
    assert all(o.rstrip().endswith("CHAIN_EXIT=0") for o in outs)
    assert sum("RUN_DONE" in o for o in outs) > 1                  # they did share the list


def test_killed_worker_holds_its_run_until_the_training_ends_too(tmp_path):
    make(tmp_path, 1)
    w = start(tmp_path, 1, SECS="30")
    wait_for(lambda: (tmp_path / "runs" / "r0" / "pid").exists())
    w.send_signal(signal.SIGKILL)
    w.wait()
    assert "1 not done" in start(tmp_path, 2).communicate(timeout=20)[0]          # the training process still holds it
    assert starts(tmp_path) == ["r0"]
    os.kill(int((tmp_path / "runs" / "r0" / "pid").read_text()), signal.SIGKILL)
    time.sleep(0.2)
    assert "1 of 1 done" in start(tmp_path, 2).communicate(timeout=20)[0]         # now it is free, and is finished
    assert starts(tmp_path) == ["r0", "r0"]


def test_stop_request_releases_the_run(tmp_path):
    make(tmp_path, 2)
    w = start(tmp_path, 1, SECS="30")
    wait_for(lambda: starts(tmp_path))
    (tmp_path / "stop" / "gpu1").touch()
    out = w.communicate(timeout=20)[0]
    assert "stopped on request" in out and "0 of 2 done" in out and not (tmp_path / "stop" / "gpu1").exists()
    assert "2 of 2 done" in start(tmp_path, 4).communicate(timeout=20)[0]


def test_failing_run_is_tried_twice_and_the_rest_go_on(tmp_path):
    make(tmp_path, 3)
    out = start(tmp_path, 1, BAD="r0").communicate(timeout=20)[0]
    assert starts(tmp_path).count("r0") == 2 and "2 of 3 done" in out and "EXIT=7" in out
