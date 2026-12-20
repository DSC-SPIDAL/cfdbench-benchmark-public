"""Write data/runs.tsv (the shared list of training runs), data/tasks.tsv and data/published.tsv.

runs.tsv is the order the workers take runs in: the short problems first, so that three whole tables are complete early;
within a problem all seeds of a cell together. published.tsv is typed from the paper's Tables 12-15 (CC BY 4.0).
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cfdbench_bench.data import COMBOS, PROBLEMS, SUBSETS  # noqa: E402

D = Path(__file__).resolve().parents[1] / "data"
TABLE = {"cavity": 12, "tube": 13, "dam": 14, "cylinder": 15}
PUB = {   # rows FNO and U-Net, columns (1) PROP (2) BC (3) GEO (4) P+B (5) P+G (6) B+G (7) All
    ("cavity", "nmse", "fno"): "0.0002864 0.0002247 0.0078046 0.0008500 0.0030215 0.0022841 0.0008715",
    ("cavity", "nmse", "unet"): "0.0002815 0.0001159 0.0056645 0.0001383 0.0008825 0.0009481 0.0004166",
    ("cavity", "mse", "fno"): "0.0012038 0.0109657 0.0196869 0.0202371 0.0080227 0.0361190 0.0261403",
    ("cavity", "mse", "unet"): "0.0044942 0.0083046 0.0118261 0.0064567 0.0017226 0.0210355 0.0158059",
    ("cavity", "mae", "fno"): "0.0150832 0.0485077 0.0553802 0.0633005 0.0316786 0.0735833 0.0673980",
    ("cavity", "mae", "unet"): "0.0103330 0.0001159 0.0328206 0.0422648 0.0155698 0.0325585 0.0319145",
    ("tube", "nmse", "fno"): "0.0004093 0.0580814 0.0246608 0.0064176 0.0283027 0.0222346 0.0018324",
    ("tube", "nmse", "unet"): "0.0018705 5.0228938 0.0291472 0.0111089 0.0118453 0.0190382 0.0031894",
    ("tube", "mse", "fno"): "0.0000534 0.0014329 0.0052453 0.0003632 0.0022952 0.0063454 0.0002510",
    ("tube", "mse", "unet"): "0.0007242 0.3389257 0.0132874 0.0072537 0.0026152 0.0142700 0.0012903",
    ("tube", "mae", "fno"): "0.0039848 0.0220363 0.0284487 0.0111299 0.0161863 0.0302296 0.0087568",
    ("tube", "mae", "unet"): "0.0139124 0.4283762 0.0431357 0.0349704 0.0169491 0.0526696 0.0181517",
    ("dam", "nmse", "fno"): "0.0000729 0.0008408 0.0010921 0.0071788 0.0004772 0.0008742 0.0004927",
    ("dam", "nmse", "unet"): "0.0019239 0.0040659 0.0067332 0.0021257 0.0043181 0.0058265 0.0032407",
    ("dam", "mse", "fno"): "0.0000189 0.0003273 0.0001341 0.0000758 0.0000681 0.0002176 0.0000875",
    ("dam", "mse", "unet"): "0.0011090 0.0048536 0.0015478 0.0016708 0.0013723 0.0035743 0.0017016",
    ("dam", "mae", "fno"): "0.0022640 0.0080930 0.0047965 0.0039099 0.0036704 0.0061927 0.0042026",
    ("dam", "mae", "unet"): "0.0088548 0.0146514 0.0072130 0.0094619 0.0096587 0.0111258 0.0092133",
    ("cylinder", "nmse", "fno"): "0.0000073 0.0007250 0.0405524 0.0015898 0.0097638 0.0135264 0.0002535",
    ("cylinder", "nmse", "unet"): "0.0000482 0.0002006 0.0014008 0.0000140 0.0004029 0.0007282 0.0000216",
    ("cylinder", "mse", "fno"): "0.0000080 0.0034436 0.0464464 0.0056817 0.0111179 0.0172855 0.0011461",
    ("cylinder", "mse", "unet"): "0.0000517 0.0019469 0.0016252 0.0000391 0.0004649 0.0016478 0.0000549",
    ("cylinder", "mae", "fno"): "0.0018643 0.0316177 0.1449448 0.0341974 0.0419211 0.0685995 0.0133442",
    ("cylinder", "mae", "unet"): "0.0040814 0.0240380 0.0251834 0.0027415 0.0076716 0.0192060 0.0030971",
}


def write(name, head, rows):
    with open(D / name, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(head)
        w.writerows(rows)
    print(name, len(rows))


write("runs.tsv", ["run_id", "model", "problem", "combo", "seed"],
      [(f"{m}__{p}__{c}__s{s}", m, p, c, s) for p in PROBLEMS for c in COMBOS for m in ("fno", "unet") for s in (0, 1, 2)])
zips = lambda p, c: [f"cylinder/{s}.zip" for s in SUBSETS if s in c.split("_")] if p == "cylinder" else [f"{p}.zip"]  # noqa: E731
write("tasks.tsv", ["task", "data_file"], [(f"{p}/{c}", z) for p in PROBLEMS for c in COMBOS for z in zips(p, c)])
write("published.tsv", ["table", "task", "model", "metric", "value"],
      [(TABLE[p], f"{p}/{c}", m, k, v) for (p, k, m), vals in PUB.items() for c, v in zip(COMBOS, vals.split(), strict=True)])
