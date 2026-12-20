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
