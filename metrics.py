"""PSNR and SSIM in plain PyTorch (images are float tensors in [0, 1], shape B x C x H x W)."""
import torch
import torch.nn.functional as F


def psnr(pred, target, max_val: float = 1.0):
    """Peak signal-to-noise ratio in dB, averaged over the batch."""
    mse = F.mse_loss(pred, target, reduction="none").flatten(1).mean(dim=1)
    return (10 * torch.log10(max_val ** 2 / (mse + 1e-12))).mean()


def _gaussian_window(channels: int, size: int = 11, sigma: float = 1.5, device="cpu"):
    coords = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window_2d = g[:, None] * g[None, :]                               # outer product -> 2D kernel
    return window_2d.expand(channels, 1, size, size).contiguous()     # one kernel per channel


def ssim(pred, target, window_size: int = 11, max_val: float = 1.0):
    """Mean structural similarity (Eq. 9 of the paper), computed with a Gaussian window."""
    c = pred.shape[1]
    window = _gaussian_window(c, window_size, device=pred.device).to(pred.dtype)
    pad = window_size // 2

    # Local means, variances and covariance (groups=c -> filter each channel separately)
    mu_x = F.conv2d(pred, window, padding=pad, groups=c)
    mu_y = F.conv2d(target, window, padding=pad, groups=c)
    var_x = F.conv2d(pred * pred, window, padding=pad, groups=c) - mu_x ** 2
    var_y = F.conv2d(target * target, window, padding=pad, groups=c) - mu_y ** 2
    cov_xy = F.conv2d(pred * target, window, padding=pad, groups=c) - mu_x * mu_y

    c1, c2 = (0.01 * max_val) ** 2, (0.03 * max_val) ** 2             # the paper's C1, C2
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * cov_xy + c2)) / (
        (mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2)
    )
    return ssim_map.mean()
