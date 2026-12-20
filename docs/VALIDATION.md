# Validation

Every number here comes from reference_results/ (reproduction.json and runs.tsv) unless it says otherwise.

## 1. What was checked before comparing

- **The data path**: for all 28 tasks the split, the number of pairs and the training-free Identity row equal numbers computed
  earlier by a separate script. 63 of the paper's 84 Identity cells reproduce to the printed digits (cavity, tube and cylinder
  21 of 21 each, dam 0 of 21).
- **The networks**: both have exactly the paper's parameter counts (U-Net 1,095,025, FNO 1,188,545).
- **The training**: a run stopped and continued ends with the same weights as an uninterrupted one (CPU).
- **The runs**: 168 of 168 finished, none failed, none diverged, all trained by one version of the code (code_sha256
  in reproduction.json). In this repository src/cfdbench_bench/data.py has a different default data folder, so `code_sha256`
  of a new run differs from the recorded one; nothing else in the four files differs.
- **The machines**: 150 runs on a workstation's A100s; the 18 runs of cylinder/geo, cylinder/bc_geo and
  cylinder/prop_bc_geo on an A100 in Google Colab, with the same torch (2.14.1+cu130) and the same code
  (runs.tsv, column machine). So these three tasks have no run from the other machine.
- **The scores**: five checkpoints, two of them trained on Colab, were scored again on a CPU; every error agrees with the
  recorded one to a relative 7e-7. Three cells were computed by hand from the runs' files and agree with the tables.

## 2. The verdict rule and how often it fails by chance

Our value is the mean of three seeds, each scored at the epoch with the lowest dev NMSE. A published value is "within" if it
lies between our lowest and highest seed. If the paper's mean of three seeds came from the same distribution as ours, it would
pass 63% of the time (simulated with normal errors). So of 168 cells about 62 would be "outside" by chance. 157 are.
The rule and the code were fixed before any result was seen.

## 3. The disagreements

- **Size**: 78 cells within a factor of 2, 140 within a factor of 10. 104 of the 168 are lower here than published.
- **Largest**: U-Net's cavity BC MAE (653; the printed MAE equals the same cell's NMSE digit for digit); then the tube's BC NMSE (FNO 1/117, U-Net 1/94), FNO's
  dam P+B NMSE (1/85) and U-Net's cylinder MSE (55 times higher here with all three subsets).
- **NMSE disagrees more than MSE** for FNO: on the tube the ratios are 0.094 (NMSE) and 0.56 (MSE). NMSE weighs slow cases
  heavily, MSE fast ones.
- **U-Net on the cylinder** is worse here in six of the seven tasks, by 2 to 55 times. Only the PROP task is better
  (0.16 in MSE).
- **U-Net on the cavity** is worse here in 19 of 21 cells: by a factor of 1.3 to 4.7, the cell whose printed MAE equals its NMSE aside.

## 4. Would a longer training help?

- 79 of the 168 runs had their best epoch in the last ten of 100 (17 would by chance), 19 of 21 for U-Net on the dam. Those
  were still improving, slowly: the best dev NMSE up to epoch 90 is 6.5% above the final best (median) for U-Net on the dam,
  and at most 3% for the other groups.
- It would not close the gap. Where we are lower than published, longer training moves us further away. In the 24 (task, model)
  pairs with a cell higher here, 28 of 72 runs peaked in the last ten; on the cylinder, where U-Net's gap is largest, 5 of
  21, and 6 peaked by epoch 20. There the training overfits: the geo task has 16 training cases.

## 5. Best epoch or last epoch?

The paper does not say which epoch it scored. Scored at the last epoch instead, 31 cells are within, 25 of them FNO's, and
FNO's MSE and MAE come closer to the paper:

| FNO, ours / published | MSE, best epoch | MSE, last epoch | MAE, best epoch | MAE, last epoch |
|---|---|---|---|---|
| cavity | 0.65 | 0.88 | 0.81 | 1.1 |
| tube | 0.56 | 0.89 | 0.79 | 1.0 |
| dam | 0.66 | 1.1 | 0.56 | 0.90 |
| cylinder | 0.57 | 0.72 | 0.69 | 0.77 |

This is what one would see if the paper scored its last epoch, but it was noticed after the results were in and does not prove
it. U-Net moves further away on the cavity and the cylinder. The headline stays with the rule fixed beforehand.

## 6. The dam

- **Its data are not certain**: the Identity row computed here is 0.15-0.43% above the paper's in MSE and MAE.
- **FNO**: MSE within a factor of 2 of the paper's in six of seven tasks, NMSE 2.4 to 85 times lower. The paper's P+B NMSE
  (0.0071788) is 3.9 times the Identity row's, while its MSE there is 1/22 of Identity's; here both are about 1/23.
- **U-Net**: the published MSE is 0.994 to 1.035 times the Identity row's computed here, its MAE 1.05 to 1.33 times. That
  is what a network that returns its input would score. Here U-Net's MSE is 0.015 to 0.12 times Identity's.
- Neither can be explained by a data difference of less than half a percent.

## 7. Not checked

- Other learning-rate grids, batch sizes, optimisers, input normalisations or longer trainings.
- The paper's other models and its multi-step (rollout) results.
- Whether CFDBench's own code gives the published numbers: it has no licence, and it was not run or opened for this work.
