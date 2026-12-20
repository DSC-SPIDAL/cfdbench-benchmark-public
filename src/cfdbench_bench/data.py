"""CFDBench's interpolated release as training, dev and test pairs.

Data root: $CFDB_DATA/<problem>/<subset>/caseNNNN/{u.npy, v.npy, case.json}, as scripts in README.md extract it.

A task is <problem>/<combo>, a combo being one to three of the subsets prop, bc, geo. A pair is (frame t, frame
t + STEP[problem]) of one case. The split, the steady-state cutoff and the padding are the ones under which the paper's
training-free Identity row reproduces (CLEANROOM.md section 2).

The cylinder release's u.npy holds the speed |(u, v)|, not the x-velocity (README, "Known limitations"). It is used as it
is, because the published numbers were computed on the same files.
"""
import json
import os
import random
from pathlib import Path

import numpy as np

PROBLEMS = ["cavity", "tube", "dam", "cylinder"]
SUBSETS = ["prop", "bc", "geo"]          # the order the case lists are joined in before the shuffle
COMBOS = ["prop", "bc", "geo", "prop_bc", "prop_geo", "bc_geo", "prop_bc_geo"]   # the paper's columns (1)-(7)
STEP = {"cavity": 1, "tube": 1, "dam": 1, "cylinder": 100}     # frames between input and label: 0.1 s in every problem
ROUND = {"cavity": round, "tube": int, "dam": int, "cylinder": int}
STABLE = {"cavity": 1e-3, "tube": 1e-3, "dam": None, "cylinder": 1e-3}   # mean |change of speed| that ends a case
SPLIT_SEED = 0
OMEGA = ["u_B", "rho", "mu", "h", "w"]   # the five operating parameters the paper lists (section 4.3)


def data_root():
    return Path(os.environ.get("CFDB_DATA", "cfdbench_data"))


def case_dirs(problem, combo, root=None):
    root = Path(root or data_root()) / problem
    parts = combo.split("_")
    if problem not in PROBLEMS or combo not in COMBOS:
        raise ValueError(f"unknown task {problem}/{combo}")
    dirs = []
    for s in SUBSETS:
        if s in parts:
            found = sorted((root / s).glob("case*"), key=lambda p: int(p.name[4:]))
            if not found:
                raise FileNotFoundError(f"no case folder under {root / s}")
            dirs += found
    return dirs


def split(problem, combo, root=None):
    """{'train': [...], 'dev': [...], 'test': [...]} case folders, 8:1:1 by case, seed 0 whatever the run's seed."""
    dirs = case_dirs(problem, combo, root)
    random.Random(SPLIT_SEED).shuffle(dirs)
    n, rnd = len(dirs), ROUND[problem]
    a, b = rnd(n * 0.8), rnd(n * 0.1)
    return {"train": dirs[:a], "dev": dirs[a:a + b], "test": dirs[a + b:]}


def operating_parameters(problem, c):
    """(u_B, rho, mu, h, w) and the extra length d, read from a case.json by its named keys."""
    if problem == "cavity":
        return [c["vel_top"], c["density"], c["viscosity"], c["height"], c["width"]], c["height"]
    if problem == "tube":
        return [c["vel_in"], c["density"], c["viscosity"], c["height"], c["width"]], c["height"]
    if problem == "dam":       # the paper's h and w of this problem are the obstacle's; the domain never changes
        return [c["velocity"], c["density"], c["viscosity"], c["barrier_height"], c["barrier_width"]], c["height"]
    if problem == "cylinder":
        return ([c["vel_in"], c["density"], c["viscosity"], c["y_max"] - c["y_min"], c["x_max"] - c["x_min"]],
                2 * c["radius"])
    raise ValueError(problem)


def obstacle_mask(problem, c, n=64):
    """1 = fluid, 0 = obstacle, on the unpadded grid. Row 0 is the lowest y (checked against the stored fields)."""
    m = np.ones((n, n), np.float32)
    if problem == "cylinder":
        x = c["x_min"] + (np.arange(n) + 0.5) * (c["x_max"] - c["x_min"]) / n
        y = c["y_min"] + (np.arange(n) + 0.5) * (c["y_max"] - c["y_min"]) / n
        m[(x[None, :] ** 2 + y[:, None] ** 2) < c["radius"] ** 2] = 0
    elif problem == "dam":     # the obstacle stands on the floor, 0.5 m from the inlet (paper, section 3.4)
        x = (np.arange(n) + 0.5) * c["dx"]
        y = (np.arange(n) + 0.5) * c["dy"]
        m[(y[:, None] < c["barrier_height"]) & (x[None, :] >= 0.5) & (x[None, :] < 0.5 + c["barrier_width"])] = 0
    return m


def pad_fields(problem, c, u, v, mask):
    """One inlet column on the left and one wall row below and above, for every problem but the cavity: 66 x 65."""
    if problem == "cavity":
        return u, v, mask
    left = c["vel_in"] if problem in ("tube", "cylinder") else 0.0
    u = np.pad(u, ((0, 0), (0, 0), (1, 0)), constant_values=left)
    if problem == "dam":       # the inflow enters below the obstacle's height only
        u[:, :int(c["barrier_height"] / c["dy"]), 0] = c["velocity"]
    v = np.pad(v, ((0, 0), (0, 0), (1, 0)))
    walls = ((0, 0), (1, 1), (0, 0))
    mask = np.pad(np.pad(mask, ((0, 0), (1, 0)), constant_values=1.0), ((1, 1), (0, 0)))
    return np.pad(u, walls), np.pad(v, walls), mask


def load_case(problem, d):
    """(u, v, mask, omega, d, n_pairs) of one case, fields float32 and padded, cut after the last frame a pair uses."""
    c = json.loads((Path(d) / "case.json").read_text())
    u = np.load(Path(d) / "u.npy").astype(np.float32)
    v = np.load(Path(d) / "v.npy").astype(np.float32)
    u, v, mask = pad_fields(problem, c, u, v, obstacle_mask(problem, c))
    step, stable = STEP[problem], STABLE[problem]
    n = len(u) - step
    if stable is not None and n > 0:
        speed = np.sqrt(u ** 2 + v ** 2)
        for t in range(n):
            if np.abs(speed[t] - speed[t + step]).mean() < stable:
                n = t
                break
    n = max(n, 0)
    omega, extra = operating_parameters(problem, c)
    return u[:n + step], v[:n + step], mask, omega, extra, n


class Pairs:
    """The pairs of a list of cases, on one device. `batch(idx)` gives (u, v, mask, omega6) and the label."""

    def __init__(self, problem, dirs, device="cpu"):
        import torch
        fu, fv, masks, om, start, case, off = [], [], [], [], [], [], 0
        for i, d in enumerate(dirs):
            u, v, m, o, extra, n = load_case(problem, d)
            masks.append(m)
            om.append(o + [extra])
            if n == 0:
                continue
            fu.append(torch.from_numpy(u).to(device))
            fv.append(torch.from_numpy(v).to(device))
            start.append(np.arange(n) + off)
            case.append(np.full(n, i))
            off += len(u)
        self.u, self.v = torch.cat(fu), torch.cat(fv)
        self.mask = torch.from_numpy(np.stack(masks)).to(device)
        self.omega_raw = np.asarray(om, np.float64)
        self.omega = None
        self.start = torch.from_numpy(np.concatenate(start)).to(device)
        self.case = torch.from_numpy(np.concatenate(case)).to(device)
        self.step, self.device = STEP[problem], device

    def __len__(self):
        return len(self.start)

    def normalise(self, mean, std):
        import torch
        z = (self.omega_raw - np.asarray(mean)) / np.asarray(std)
        self.omega = torch.tensor(z, dtype=torch.float32, device=self.device)

    def batch(self, idx):
        s, c = self.start[idx], self.case[idx]
        return (self.u[s], self.v[s], self.mask[c], self.omega[c]), self.u[s + self.step]


def omega_stats(train):
    """Mean and standard deviation of each operating parameter over the training cases; a constant one gets std 1."""
    mean, std = train.omega_raw.mean(0), train.omega_raw.std(0)
    std = np.where(std <= 1e-12 * np.maximum(1.0, np.abs(mean)), 1.0, std)
    return mean.tolist(), std.tolist()
