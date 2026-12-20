# cfdbench-benchmark: FNO and U-Net retrained on CFDBench

> CFDBench (arXiv:2310.05963) compares neural networks that predict the next frame of a 2D flow. It released its data but no
> checkpoints, and its code has no licence. This repository trains FNO and U-Net again from scratch, with code written from
> the paper, on all 28 of its one-step tasks (4 flow problems x 7 subset combinations) with 3 seeds each, and compares the
> test errors with the 168 the paper prints for them (Tables 12-15).

## Headline results

**11 of the 168 published errors lie within the range of our three seeds.** If our training and the paper's were the same,
about 106 would (63%; docs/VALIDATION.md section 2). So the paper's table is not reproduced by a training written from the
paper's text. 78 cells agree within a factor of 2. No run diverged.

| problem (paper's table) | model | cells | within our seeds' range | ours lower | ours higher | within a factor of 2 | ours / published: NMSE | MSE | MAE | best epoch in the last ten |
|---|---|---|---|---|---|---|---|---|---|---|
| cavity (12) | FNO | 21 | 2 | 16 | 3 | 14 | 0.49 | 0.65 | 0.81 | 7 of 21 |
| cavity (12) | U-Net | 21 | 0 | 2 | 19 | 7 | 1.7 | 2.8 | 2.4 | 11 of 21 |
| tube (13) | FNO | 21 | 2 | 14 | 5 | 11 | 0.094 | 0.56 | 0.79 | 7 of 21 |
| tube (13) | U-Net | 21 | 4 | 6 | 11 | 14 | 0.44 | 1.7 | 1.5 | 12 of 21 |
| dam (14) | FNO | 21 | 0 | 19 | 2 | 12 | 0.18 | 0.66 | 0.56 | 11 of 21 |
| dam (14) | U-Net | 21 | 0 | 21 | 0 | 4 | 0.07 | 0.065 | 0.5 | 19 of 21 |
| cylinder (15) | FNO | 21 | 3 | 18 | 0 | 16 | 0.47 | 0.57 | 0.69 | 7 of 21 |
| cylinder (15) | U-Net | 21 | 0 | 3 | 18 | 0 | 7.2 | 8.5 | 3.1 | 5 of 21 |
| all | FNO | 84 | 7 | 67 | 10 | 53 | 0.25 | 0.61 | 0.7 | 32 of 84 |
| all | U-Net | 84 | 4 | 32 | 48 | 25 | 0.79 | 1.2 | 1.5 | 47 of 84 |

"Ours lower" and "ours higher" count the cells outside the range. "Ours / published" is a geometric mean over tasks; it leaves
out two published cells that are probably copy errors (below).

- **FNO comes out better than published** in 67 of its 84 cells. Its MSE and MAE are mostly within a factor of 2; its NMSE is
  often much lower.
- **U-Net goes both ways**: far better than published on the dam; on the cylinder 2 to 55 times worse in six of the seven
  tasks.
- **The order of the two models changes on two problems.** On the cavity the paper has U-Net ahead in 20 of 21 cells, and
  here FNO is ahead in 18. On the cylinder the paper has U-Net ahead in 18 of 21, and here FNO is ahead in 12. On the tube
  and the dam both agree that FNO is ahead.
- **The published U-Net does not beat the Identity row on the dam**: its MSE is within 4% of copying the input frame in all
  seven columns. The U-Net trained here has 8 to 68 times lower MSE than that.

What this does and does not show: the paper leaves out its optimiser, learning rates, number of epochs and which epoch it
scored. A disagreement says that the published number does not follow from the paper's text and data; it does not say
which side is wrong. All our choices are in TRAINING_CHOICES.md, every cell is in reference_results/REPRODUCTION.md.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate && pip install -e '.[test,data]'
export CFDB_DATA=/path/to/cfdbench_data
python scripts/fetch_data.py               # 14.4 GB from the Hugging Face Hub, checked by sha256
pytest tests/test_data.py                  # the split, the pair counts and the Identity row; likewise the other test files
python -m cfdbench_bench.train --model fno --problem tube --combo bc --seed 0 --out runs/fno__tube__bc__s0    # under a minute
python scripts/worker.py 0                 # all 168 runs on GPU 0: about 34 hours on one A100; one worker per GPU
python scripts/status.py
python scripts/collect.py                  # verdicts into results/
```

The workers share data/runs.tsv. A worker takes the next free run under an exclusive file lock, so no run is trained twice at
once; a run whose worker died is free again and continues from its last saved epoch.

## Files

- data/tasks.tsv: task, data_file (one row per file a task reads). data/files.tsv: those files' sizes and sha256, at
  huggingface.co/datasets/chen-yingfa/CFDBench revision 09d3f237.
- data/published.tsv: the paper's FNO and U-Net cells, Tables 12-15 (CC BY 4.0).
- data/train_config.json, data/lr_search.tsv, data/lr_search_wide.tsv: the settings and how the learning rates were chosen.
- src/cfdbench_bench: data, models, metrics, train. scripts: the data, the run list, the worker, the search, the verdicts.
- reference_results/: REPRODUCTION.md and reproduction.json (every cell), runs.tsv (every run), HEADLINE.md.
- docs/VALIDATION.md: what was checked and how to read the disagreements. CLEANROOM.md: what was read to write the code.
- weights/MANIFEST.tsv: sha256 and size of each run's best checkpoint. The 168 files (1.17 GB) are not in this repository.

## Known limitations

- **The cylinder's "u" is the speed.** In the interpolated cylinder files u.npy holds |(u, v)| and v.npy the x-velocity. The
  files are used as they are, because the paper's Identity row reproduces on them.
- **The dam problem's data may differ from the paper's.** Its Identity row does not reproduce (0 of 21 cells; MSE and MAE
  0.15-0.43% high), so a dam cell can disagree because of the data. That difference is far smaller than the disagreements.
- **The test splits are small**: 2 to 22 cases. A "geo" task is tested on 2 to 5 cases.
- **The verdict is strict.** The paper prints no spread, so the test is whether its value lies in the range of our own three
  seeds. The ratio says how far off a cell is.

## The paper's numbers

- Table 12, U-Net, cavity PROP: the printed MSE equals the Identity row's, digit for digit. Probably a copy error.
- Table 12, U-Net, cavity BC: the printed MAE equals the same cell's NMSE, digit for digit. Probably a copy error.
- Table 14, U-Net: the MSE is within 4% of the Identity row's in all seven columns, and the MAE is higher than Identity's.
- Section 5 leaves FNO's dam result out of the one-step chart "because the error is too large"; Table 14 prints FNO's dam
  errors as the smallest of all models in 20 of 21 cells. The other one, NMSE on P+B (0.0071788), is the largest in its
  column and about 100 times the same cell's MSE, where the other models' NMSE is about 1.2 times their MSE.

## Licence

MIT for this repository (LICENSE). The data are Apache-2.0 and the paper CC BY 4.0: see NOTICE, and cite the paper
(CITATION.cff).
