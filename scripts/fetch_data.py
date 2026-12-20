"""Fetch CFDBench's interpolated release (14.4 GB, Apache-2.0) and extract what the benchmark reads.

    CFDB_DATA=<folder> python scripts/fetch_data.py [path ...]      (needs huggingface_hub; no token)

Each zip of data/files.tsv is fetched at the pinned revision, checked by sha256, extracted to $CFDB_DATA/<problem>/<subset>/
caseNNNN/ and removed. A finished file is skipped when the script is run again.
"""
import csv
import hashlib
import os
import sys
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO, REVISION = "chen-yingfa/CFDBench", "09d3f237f53a3da8704236b43d7bb89cb1edd7d3"
root = Path(os.environ["CFDB_DATA"])
root.mkdir(parents=True, exist_ok=True)
with open(Path(__file__).resolve().parents[1] / "data" / "files.tsv", newline="") as f:
    files = list(csv.DictReader(f, delimiter="\t"))
unknown = set(sys.argv[1:]) - {r["path"] for r in files}
if unknown:
    raise SystemExit(f"not in data/files.tsv: {sorted(unknown)}")
for r in files:
    path, ok = r["path"], root / ".done" / r["path"].replace("/", "__")
    if ok.exists() or (sys.argv[1:] and path not in sys.argv[1:]):
        continue
    z = hf_hub_download(REPO, path, repo_type="dataset", revision=REVISION, token=False, local_dir=str(root / ".zips"))
    h = hashlib.sha256()
    with open(z, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    if h.hexdigest() != r["sha256"]:
        raise SystemExit(f"{path}: sha256 {h.hexdigest()} is not data/files.tsv's")
    with zipfile.ZipFile(z) as zf:
        for n in zf.namelist():
            if n.rsplit("/", 1)[-1] in ("case.json", "u.npy", "v.npy"):
                zf.extract(n, root / path[:-4])                # cavity.zip -> cavity/, cylinder/bc.zip -> cylinder/bc/
    os.remove(z)
    ok.parent.mkdir(exist_ok=True)
    ok.touch()
    print(path, "checked and extracted", flush=True)
