import math
import torch
import torch.nn as nn


def mother(name, z):
    """Mother wavelets of the comparison (all real, evaluated on the scaled and translated input z)."""
    if name == "mexhat":      # Mexican hat (Ricker), second derivative of a Gaussian, as in E000003 and later
        return (1 - z * z) * torch.exp(-0.5 * z * z)
    if name == "morlet":      # real Morlet with central frequency 5
        return torch.cos(5.0 * z) * torch.exp(-0.5 * z * z)
    if name == "dog":         # derivative of a Gaussian (first order)
        return -z * torch.exp(-0.5 * z * z)
    if name == "shannon":     # real Shannon wavelet sinc(z/2) cos(3 pi z / 2), sinc normalised
        return torch.sinc(z / 2) * torch.cos(1.5 * math.pi * z)
    raise ValueError(name)


class WavKANLayer(nn.Module):
    """y_j = sum_i w_ij * psi((z_i - t_ij) / s_ij); psi chosen by `wavelet`; w, s, t learnable per edge (as in E000003/E000011/E000012/E000026-r2)."""

    def __init__(self, d_in, d_out, init_mult=1.0, wavelet="mexhat"):
        super().__init__()
        self.wavelet = wavelet
        self.norm = nn.BatchNorm1d(d_in, affine=False)
        self.w = nn.Parameter(torch.randn(d_out, d_in) * (init_mult / math.sqrt(d_in)))
        self.t = nn.Parameter(torch.empty(d_out, d_in).uniform_(-1.5, 1.5))
        self.log_s = nn.Parameter(torch.zeros(d_out, d_in))

    def forward(self, x):
        z = (self.norm(x).unsqueeze(1) - self.t) / self.log_s.exp()
        return (mother(self.wavelet, z) * self.w).sum(-1)


class DenseSiLU(nn.Module):
    def __init__(self, d_in, d_out, init_mult=1.0):
        super().__init__()
        self.lin = nn.Linear(d_in, d_out)
        nn.init.normal_(self.lin.weight, std=init_mult / math.sqrt(d_in)); nn.init.zeros_(self.lin.bias)

    def forward(self, x):
        return nn.functional.silu(self.lin(x))


def mlp_params(d_in, h):
    return (d_in * h + h) + (h * h + h) + (h + 1)


def wav_params(d_in, h):
    return 3 * d_in * h + d_in + 3 * h * h + h + (h + 1)


def wav_width(d_in, target):
    """Hidden width of the Wav-KAN whose parameter count is closest to `target`."""
    return min(range(2, 400), key=lambda h: abs(wav_params(d_in, h) - target))


HIDDEN = 64      # MLP hidden width (the "small" size of E000012: about 4.5-5k parameters)


ARMS = ("mexhat", "morlet", "dog", "shannon")


class FitNet(nn.Module):
    """d_in -> h -> h -> 1 Wav-KAN (2 wavelet layers + linear output) with the arm's mother wavelet; width h as the Wav-KAN matched to the 64-wide MLP of E000012 / E000026-r2."""

    def __init__(self, arm, d_in, init_mult=1.0):
        super().__init__()
        h = wav_width(d_in, mlp_params(d_in, HIDDEN))
        self.net = nn.Sequential(WavKANLayer(d_in, h, init_mult, arm), WavKANLayer(h, h, init_mult, arm), nn.Linear(h, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)
