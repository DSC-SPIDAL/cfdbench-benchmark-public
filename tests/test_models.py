import numpy as np
import pytest
import torch

from cfdbench_bench import data, metrics, models


@pytest.mark.parametrize("name", ["fno", "unet"])
def test_parameter_count_is_the_papers(name):
    assert models.n_params(models.build(name)) == models.PAPER_PARAMS[name]


@pytest.mark.parametrize("name", ["fno", "unet"])
@pytest.mark.parametrize("size", [(64, 64), (66, 65)])
def test_output_has_the_input_grid(name, size):
    net = models.build(name).eval()
    b = 3
    y = net(torch.randn(b, *size), torch.randn(b, *size), torch.ones(b, *size), torch.randn(b, 6))
    assert y.shape == (b, *size) and torch.isfinite(y).all()


def test_fno_layer_drops_frequencies_of_12_and_more():
    layer = models.SpectralConv(2, 12)
    x = torch.arange(64) / 64 * 2 * np.pi
    for k, kept in ((11, True), (12, False), (20, False)):
        wave = torch.cos(k * x)[None, None, None, :].expand(1, 2, 64, 64)
        assert (layer(wave).abs().max() > 1e-3) == kept      # 1e-3: above float32 FFT noise


def test_metrics_by_hand():
    y = torch.full((1, 2, 2), 2.0)
    m = metrics.per_pair(torch.full((1, 2, 2), 1.0), y)
    assert m["mse"].item() == 1 and m["mae"].item() == 1 and m["nmse"].item() == 0.25


def test_cylinder_mask_row_zero_is_the_lowest_y():
    c = dict(x_min=-0.06, x_max=0.16, y_min=-0.02, y_max=0.10, radius=0.01)
    rows = np.where((data.obstacle_mask("cylinder", c) == 0).any(1))[0]
    assert 0 < rows.mean() < 16


def test_omega_constant_parameter_does_not_divide_by_zero():
    class T:
        omega_raw = np.array([[1.0, 2.0], [3.0, 2.0]])
    assert data.omega_stats(T) == ([2.0, 2.0], [1.0, 1.0])
