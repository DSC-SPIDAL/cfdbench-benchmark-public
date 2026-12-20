#!/bin/bash
# The learning-rate search, as the paper does it: on the cavity PROP task's DEV split, one value per model.
# 5 rates x 2 search seeds (100, 101: not the study's 0-2) x {FNO, U-Net}.
# Rule, fixed before the first run: the lowest mean over the two seeds of the best dev NMSE. The test split is never scored.
# usage: CUDA_VISIBLE_DEVICES=<n> scripts/lr_search.sh [parallel, default 5] -> runs_search/<id>/result.json
set -u
cd "$(dirname "$0")/.." || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONPATH=$PWD/src OMP_NUM_THREADS=2
PY=${PY:-python}
for seed in 100 101; do for lr in 3e-4 1e-3 3e-3 1e-2 1e-4; do
  for mi in unet:uvm5 fno:uvm5d; do echo "${mi%%:*} ${mi##*:} $lr $seed"; done; done; done |
xargs -P "${1:-5}" -L 1 bash -c '"$0" -m cfdbench_bench.train --model $1 --inputs $2 --lr $3 --seed $4 --problem cavity \
  --combo prop --no-test --out runs_search/$1__$2__lr$3__s$4 > /dev/null 2>> runs_search.err || echo "FAILED $*"' "$PY"
echo "SEARCH_EXIT=0 $(ls runs_search/*/result.json | wc -l) of 20"
