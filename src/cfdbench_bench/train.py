"""Train one run (model, problem, subset combination, seed), then score it on the test split.

    python -m cfdbench_bench.train --model fno --problem cavity --combo prop --seed 0 --out runs/<run id>

Writes into --out: train_ConsoleLog.txt, epochs.jsonl (one line per epoch), best.pt (lowest dev NMSE), last.pt, and at the
end result.json, whose presence is what "this run is done" means. resume.pt is kept while a run is unfinished: started
again with the same --out, the run continues from the last saved epoch. A settings change under the same --out is refused.

Exit codes: 0 finished (or diverged: result.json says so); 3 stopped on request (--stop-file) with resume.pt saved.
"""
import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

from . import data, metrics, models

HERE = Path(__file__).resolve().parent


def code_sha():
    h = hashlib.sha256()
    for f in ("data.py", "models.py", "metrics.py", "train.py"):
        h.update((HERE / f).read_bytes())
    return h.hexdigest()


def save(obj, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_json(obj, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, path)


def parse(argv=None):
    a = argparse.ArgumentParser()
    a.add_argument("--model", required=True, choices=["fno", "unet"])
    a.add_argument("--problem", required=True, choices=data.PROBLEMS)
    a.add_argument("--combo", required=True, choices=data.COMBOS)
    a.add_argument("--seed", type=int, required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--config", default=str(HERE.parents[1] / "data" / "train_config.json"))
    a.add_argument("--lr", type=float, help="override the config's learning rate (the search only)")
    a.add_argument("--inputs", choices=sorted(models.INPUTS), help="override the config's input channels (the search only)")
    a.add_argument("--epochs", type=int)
    a.add_argument("--no-test", action="store_true", help="do not score the test split (the search uses dev only)")
    a.add_argument("--stop-file")
    a.add_argument("--save-seconds", type=float, default=120)
    return a.parse_args(argv)


def main(argv=None):
    a = parse(argv)
    cfg = json.loads(Path(a.config).read_text())
    m = cfg["models"][a.model]
    s = dict(model=a.model, problem=a.problem, combo=a.combo, seed=a.seed, lr=a.lr or m["lr"], inputs=a.inputs or m["inputs"],
             epochs=a.epochs or cfg["epochs"], batch=cfg["batch"], decay=cfg["lr_decay"], decay_every=cfg["lr_decay_every"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "result.json").exists():
        print("already done:", out)
        return 0
    log = open(out / "train_ConsoleLog.txt", "a", buffering=1)

    def say(*x):
        line = time.strftime("%Y-%m-%dT%H:%M:%SZ ", time.gmtime()) + " ".join(str(i) for i in x)
        print(line, flush=True)
        log.write(line + "\n")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t_load = time.time()
    parts = data.split(a.problem, a.combo)
    train = data.Pairs(a.problem, parts["train"], dev)
    devset = data.Pairs(a.problem, parts["dev"], dev)
    mean, std = data.omega_stats(train)
    train.normalise(mean, std)
    devset.normalise(mean, std)
    torch.manual_seed(a.seed)
    net = models.build(a.model, s["inputs"]).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=s["lr"], fused=dev == "cuda" and a.model == "unet")   # fused has no complex weights
    sched = torch.optim.lr_scheduler.StepLR(opt, s["decay_every"], s["decay"])
    n, epoch, seconds = len(train), 0, 0.0
    best = dict(nmse=math.inf, epoch=-1, state=None)
    if (out / "resume.pt").exists():
        r = torch.load(out / "resume.pt", map_location=dev, weights_only=True)
        if r["settings"] != s:
            raise SystemExit(f"{out} was started with other settings: {r['settings']} != {s}")
        net.load_state_dict(r["net"])
        opt.load_state_dict(r["opt"])
        sched.load_state_dict(r["sched"])
        epoch, best, seconds = r["epoch"], r["best"], r["seconds"]
        say("resumed at epoch", epoch)
    say("settings", json.dumps(s), "params", models.n_params(net), "pairs", n, len(devset), "load_s", round(time.time() - t_load, 1),
        "device", torch.cuda.get_device_name(0) if dev == "cuda" else "cpu")

    def resume_state():
        return dict(settings=s, net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=epoch, best=best,
                    seconds=seconds)

    diverged, saved = None, time.time()
    while epoch < s["epochs"]:
        t0 = time.time()
        net.train()
        g = torch.Generator().manual_seed(1_000_003 * a.seed + epoch)      # the order depends on (seed, epoch) only
        order = torch.randperm(n, generator=g).to(dev)
        total = torch.zeros((), device=dev)
        for i in range(0, n, s["batch"]):
            idx = order[i:i + s["batch"]]
            x, y = train.batch(idx)
            loss = metrics.nmse_loss(net(*x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.detach() * len(idx)
        lr = opt.param_groups[0]["lr"]
        sched.step()
        epoch += 1
        net.eval()
        d = metrics.evaluate(net, devset)
        tr = total.item() / n
        seconds += time.time() - t0
        with open(out / "epochs.jsonl", "a") as f:
            f.write(json.dumps(dict(epoch=epoch, lr=lr, train_nmse=tr, dev=d, seconds=round(time.time() - t0, 3))) + "\n")
        if epoch % 10 == 0 or time.time() - t0 > 10:
            say(f"epoch {epoch} train_nmse {tr:.4e} dev_nmse {d['nmse']:.4e} dev_mse {d['mse']:.4e} {time.time() - t0:.1f}s")
        if not math.isfinite(tr):
            diverged = epoch
            say("diverged at epoch", epoch)
            break
        if d["nmse"] < best["nmse"]:
            best = dict(nmse=d["nmse"], epoch=epoch, state=copy.deepcopy(net.state_dict()))
        stop = a.stop_file and os.path.exists(a.stop_file)
        if stop or time.time() - saved > a.save_seconds:
            save(resume_state(), out / "resume.pt")
            saved = time.time()
        if stop and epoch < s["epochs"]:
            say("stopped on request at epoch", epoch)
            return 3

    meta = dict(settings=s, omega_mean=mean, omega_std=std)
    last = net.state_dict()
    save(dict(meta, net=last, epoch=epoch), out / "last.pt")
    res = dict(settings=s, params=models.n_params(net), train_pairs=n, dev_pairs=len(devset),
               cases={k: len(v) for k, v in parts.items()}, epochs_run=epoch, diverged_at=diverged, best_epoch=best["epoch"],
               best_dev_nmse=best["nmse"], last_dev=d, train_seconds=round(seconds, 1), code_sha256=code_sha(),
               torch=torch.__version__, device=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu")
    if best["state"] is not None:
        save(dict(meta, net=best["state"], epoch=best["epoch"]), out / "best.pt")
    if not a.no_test:
        del train
        test = data.Pairs(a.problem, parts["test"], dev)
        test.normalise(mean, std)
        res["test_pairs"] = len(test)
        res["test_last"] = metrics.evaluate(net, test)
        if best["state"] is not None:
            net.load_state_dict(best["state"])
            res["test_best"] = metrics.evaluate(net, test)
        res["test_identity"] = metrics.evaluate(lambda u, v, mask, om: u, test)
    write_json(res, out / "result.json")
    (out / "resume.pt").unlink(missing_ok=True)
    say("done", json.dumps({k: res.get(k) for k in ("best_epoch", "best_dev_nmse", "test_best", "train_seconds")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
