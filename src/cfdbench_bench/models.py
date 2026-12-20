"""FNO and U-Net, written from the paper's description (sections 4.3, B.2.6, B.2.7, D.3, D.4) and the FNO paper
(arXiv:2010.08895). No CFDBench code was read for this file (CLEANROOM.md).

Parameter counts, as `sum(p.numel())` (a complex weight counts once, PyTorch's convention):
  U-Net 1,095,025 = the paper's count;  FNO 1,188,545 = the paper's count, with the nine input channels below.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

PAPER_PARAMS = {"fno": 1_188_545, "unet": 1_095_025}
# The input channels: u, v, the mask and the five operating parameters of section 4.3 (D.3 counts these as 8); "d" adds
# the sixth parameter that the paper's Eq. 5 lists, Omega = (u_B, rho, mu, d, l, w).
INPUTS = {"uvm5": 8, "uvm5d": 9}


def stack_inputs(kind, u, v, mask, omega):
    b, h, w = u.shape
    n = INPUTS[kind] - 3
    return torch.cat([u[:, None], v[:, None], mask[:, None], omega[:, :n, None, None].expand(b, n, h, w)], 1)


class SpectralConv(nn.Module):
    """R_i of the paper's Eq. 29: a complex matrix per retained frequency; frequencies of 12 or more are dropped."""

    def __init__(self, width, modes):
        super().__init__()
        self.modes = modes
        scale = 1.0 / width ** 2
        self.low = nn.Parameter(scale * torch.rand(width, width, modes, modes, dtype=torch.cfloat))    # k_y >= 0
        self.high = nn.Parameter(scale * torch.rand(width, width, modes, modes, dtype=torch.cfloat))   # k_y < 0

    def forward(self, x):
        b, c, h, w = x.shape
        m = self.modes
        f = torch.fft.rfft2(x)
        out = f.new_zeros(b, c, h, w // 2 + 1)
        out[:, :, :m, :m] = torch.einsum("bixy,ioxy->boxy", f[:, :, :m, :m], self.low)
        out[:, :, -m:, :m] = torch.einsum("bixy,ioxy->boxy", f[:, :, -m:, :m], self.high)
        return torch.fft.irfft2(out, s=(h, w))


class FNO(nn.Module):
    def __init__(self, inputs="uvm5d", width=32, blocks=4, modes=12, head=128):
        super().__init__()
        self.inputs = inputs
        self.lift = nn.Conv2d(INPUTS[inputs], width, 1)
        self.spectral = nn.ModuleList(SpectralConv(width, modes) for _ in range(blocks))
        self.local = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in range(blocks))
        self.head = nn.Sequential(nn.Conv2d(width, head, 1), nn.ReLU(), nn.Conv2d(head, 1, 1))

    def forward(self, u, v, mask, omega):
        h = self.lift(stack_inputs(self.inputs, u, v, mask, omega))
        for spectral, local in zip(self.spectral, self.local):
            h = F.relu(spectral(h) + local(h)) + h
        return self.head(h)[:, 0]


def _two_convs(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, inputs="uvm5", width=12, levels=4):
        super().__init__()
        self.inputs = inputs
        c = [width * 2 ** i for i in range(levels + 1)]
        self.first = _two_convs(INPUTS[inputs], c[0])
        self.down = nn.ModuleList(_two_convs(c[i], c[i + 1]) for i in range(levels))
        self.up = nn.ModuleList(nn.ConvTranspose2d(c[i + 1], c[i], 2, stride=2) for i in reversed(range(levels)))
        self.merge = nn.ModuleList(_two_convs(2 * c[i], c[i]) for i in reversed(range(levels)))
        self.last = nn.Conv2d(c[0], 1, 1)

    def forward(self, u, v, mask, omega):
        skips = [self.first(stack_inputs(self.inputs, u, v, mask, omega))]
        for block in self.down:
            skips.append(block(F.max_pool2d(skips[-1], 2)))
        y = skips.pop()
        for up, merge in zip(self.up, self.merge):
            skip = skips.pop()
            y = up(y)                       # an odd size lost a row or column in the pooling: give it back as zeros
            y = F.pad(y, (0, skip.shape[-1] - y.shape[-1], 0, skip.shape[-2] - y.shape[-2]))
            y = merge(torch.cat([y, skip], 1))
        return self.last(y)[:, 0]


def build(model, inputs=None):
    if model == "fno":
        return FNO(inputs or "uvm5d")
    if model == "unet":
        return UNet(inputs or "uvm5")
    raise ValueError(model)


def n_params(net):
    return sum(p.numel() for p in net.parameters())
