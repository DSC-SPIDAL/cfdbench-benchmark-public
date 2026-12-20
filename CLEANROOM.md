# What was read to write this code

CFDBench's repository (github.com/luo-yining/CFDBench) carries no licence, so none of its code may be copied or adapted.
The models, the training loop and the loss here were written without opening it. Section 2 says what an earlier piece of work
had read, and what of that is used.

## 1. Read for the models and the training

- The CFDBench paper, arXiv:2310.05963v2 (CC BY 4.0): sections 3.2-3.5 (the problems), 4.1-4.6 (inputs, loss, metrics,
  learning-rate search), B.2.6 (U-Net), B.2.7 (FNO), D.3 and D.4 (their sizes), E.1 (grids and padding), Tables 6, 7, 9 and
  12-15.
- FNO's own paper, arXiv:2010.08895v3: sections 2-4 (lifting P, weights R on the kept frequencies in the "corners" of the
  spectrum, 12 per direction, width 32 in 2D, the local path W, ReLU, projection Q). It also uses batch normalisation;
  CFDBench's Eq. 29 and parameter count leave no room for it, so it is not used here.
- General knowledge of how these two networks are usually written in PyTorch. The 128 hidden channels of FNO's projection Q
  come from there: no paper states them, and the paper's parameter count confirms them.
- Our own timing script of 2026-12-18 (an FNO and a U-Net of these sizes with random input), written from the same paper.
- The data files themselves (huggingface.co/datasets/chen-yingfa/CFDBench at 09d3f237, Apache-2.0): case.json keys, array
  shapes, where the obstacle lies in the stored fields.

## 2. Not from the paper: the split, the cutoff and the padding

An earlier piece of work (2026-12-18), which checked whether the paper's training-free Identity row can be recomputed, did
read the loaders of CFDBench's code at commit 94d7a14 and described their behaviour in prose. `data.py` was written from
that prose and from our own script for that check; no text of the original was used. (The timing script of
section 1 is from the same earlier work. That work had the repository open: its notes cite the loaders, the training
script's defaults and two helper files under src/models/fno. They do not say whether the model files themselves were read.
Nothing in this repository was compared with the original.)

`data.py` covers:

- the 8:1:1 split by case, with the subsets joined in the order prop, bc, geo, shuffled by Python's `random` with seed 0,
  and the counts rounded (cavity) or truncated (the others);
- frame pairs end at the first pair whose mean change of speed is below 1e-3 (not for the dam);
- the padding of tube, dam and cylinder to 66 x 65, with the inlet column's values;
- 100 stored frames (0.1 s) between input and label for the cylinder, 1 frame for the others.

With these, 63 of the paper's 84 Identity cells reproduce to the printed digits (cavity, tube, cylinder: 21 of 21 each; dam:
0 of 21, with MSE and MAE 0.15-0.43% high). `tests/test_data.py` holds this code to those numbers.

The same earlier work noted that the training script's default is 100 epochs. The paper says only "until convergence".

## 3. Not read

For this work nothing in CFDBench's repository was opened, at any commit: not for the code, nor for the training, the
verdicts and the documents that followed.

## 4. The decision on this separation

The maintainers read this record before the release (2026-12-20) and kept the separation as it is: the authors of this code
opened nothing of CFDBench's, and the earlier reading passed on facts only (the split, the cutoff, the padding, and the
100-epoch default noted above), no text.
