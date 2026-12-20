# What the paper states, and what we chose where it is silent

Paper: arXiv:2310.05963v2. Sections and tables are the paper's.

## Stated by the paper, followed

| item | value | where |
|---|---|---|
| U-Net | first convolution 12 channels, doubled after each max-pooling, two convolutions per level, operating parameters as input channels; 8 input channels (u, v, mask, u_B, rho, mu, h, w); 1,095,025 parameters (ours: equal) | D.3 |
| FNO | 4 blocks, 32 channels, frequencies above 12 removed, h + local path + Fourier path in each block; 1,188,545 parameters (ours: equal) | B.2.7, D.4, Eq. 29 |
| Activation | ReLU "unless stated otherwise" | D.1; the FNO paper also uses ReLU |
| Input and output | one frame and the operating parameters in, the next frame's u out; one forward step in training | 4.1.2, 4.6 |
| Loss | NMSE | 4.4 |
| Learning-rate schedule | x 0.9 every 20 epochs | 4.6 |
| Learning rate | chosen per model on the cavity PROP task's validation split, then used for every task | 4.5, 4.6 |
| Batch size | 32 | Table 9's training measurements |
| Operating parameters | normalised | D.1 (said of DeepONet; applied here to both models) |
| Seeds | 3, averaged | 4.6 |
| Grid | 64 x 64, constant boundaries padded by one line | E.1 |

## Chosen by us

1. **Epochs: 100.** The paper says "until convergence" and gives no number; 100 is the default of its training script, as
   noted by the earlier work that CLEANROOM.md describes. results/reproduction.json counts the runs whose best epoch is
   among the last ten, which is where a longer training could still help.
2. **Optimiser: Adam**, PyTorch's default betas, no weight decay. The paper names none; the FNO paper uses Adam.
3. **The learning rate's grid**: 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, two search seeds (100 and 101, not used again), the lowest
   mean of the best dev NMSE. The paper gives neither its grid nor the rates it chose. Result: see "The search" below.
4. **Which epoch is scored**: the one with the lowest dev NMSE. The last epoch's scores are kept beside it.
5. **FNO's ninth input channel.** Eight inputs give 1,188,513 parameters; the paper's 1,188,545 needs nine. We add d, the
   sixth operating parameter that Eq. 5 lists (Omega = u_B, rho, mu, d, l, w): the cylinder's diameter, the tube's
   diameter, the cavity's height, and for the dam the channel's height (a constant, so zero after normalisation). The
   count cannot tell which ninth channel the paper used.
6. **How FNO's parameters are counted.** The paper's number is reached with two weight blocks per layer (the two corners
   of the half spectrum, as in the FNO paper) with each complex weight counted once, PyTorch's convention. One block with
   real and imaginary parts counted separately gives the same number; we take the first reading, because keeping one
   corner only would drop half of the low frequencies.
7. **FNO's projection**: 128 hidden channels, ReLU (confirmed by the count). Spectral weights start uniform in [0, 1/32^2].
8. **U-Net details**: 3 x 3 convolutions with bias, batch normalisation, ReLU; 2 x 2 transposed convolutions going up
   (confirmed by the count). The 66 x 65 grids are not divisible by 16: pooling drops the odd line and the up path
   gives it back as zeros.
9. **h and w**: the domain's height and width, except for the dam, where the paper's h and w are the obstacle's. The
   data's `rotated` flag (10 of the 24 cavity GEO cases: the lid is at the other end and moves the other way) is not an
   input: the paper does not mention it, and the velocity field shows it.
10. **Normalisation**: each operating parameter minus its mean, divided by its standard deviation, over the task's training
    cases; a parameter that is constant there becomes 0. Velocities are left in m/s.
11. **Mask**: 0 inside the cylinder, 0 inside the dam's obstacle, 0 on the padded wall rows, 1 elsewhere. The paper
    describes the mask for the cylinder only.
12. **The loss over a batch**: the mean of each pair's own NMSE.
13. **Precision**: float32, TF32 off. The order of the training pairs depends on (seed, epoch) only, so a run that was
    interrupted continues with the same order. Runs are not bit-for-bit repeatable on a GPU.

## The search

Best dev NMSE on cavity PROP, mean of two seeds (100 and 101). The test split was not scored.

| rate | FNO | U-Net |
|---|---|---|
| 1e-4 | 1.132e-3 | 1.310e-4 |
| 3e-4 | 4.538e-4 | **9.826e-5** |
| 1e-3 | 2.465e-4 | 1.060e-4 |
| 3e-3 | 1.512e-4 | 1.222e-4 |
| 1e-2 | **1.254e-4** | 2.056e-4 |
| 3e-2 (added) | 1.989e-4 | not run |

- The rule, the lowest mean, was fixed before the search. FNO's best rate was the grid's highest, so 3e-2 was run as well;
  it is worse, and its two seeds differ by a factor of two.
- Chosen: FNO 1e-2, U-Net 3e-4. At 1e-2 FNO's best epoch was the last one in both seeds.
- Files: data/lr_search.tsv, data/lr_search_wide.tsv (3e-2), data/train_config.json.

## How long the runs trained

79 of the 168 runs had their best epoch in the last ten of 100 (docs/VALIDATION.md section 4).
