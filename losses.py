"""Mixed loss from the paper (Eq. 7-12):  L = a1*L1 + a2*L2 + a3*(1 - SSIM) + a4*Perceptual"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import vgg16, VGG16_Weights

from metrics import ssim


class VGGPerceptual(nn.Module):
    """Distance between VGG-16 feature maps (ImageNet-pretrained, frozen).
    We cut the network after relu3_3 (features[:16]), a common choice for restoration tasks."""

    def __init__(self, amp: bool = False):
        super().__init__()
        self.amp = amp                       # run VGG in float16 (faster on a T4)
        vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:16].eval()
        for p in vgg.parameters():
            p.requires_grad = False
        self.vgg = vgg
        # VGG expects ImageNet-normalised input
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, pred, target):
        pred = (pred - self.mean) / self.std
        target = (target - self.mean) / self.std
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.amp):
            f_pred, f_target = self.vgg(pred), self.vgg(target)
        return F.mse_loss(f_pred.float(), f_target.float())     # compare in float32


class MixedLoss(nn.Module):
    def __init__(self, a1=1.0, a2=0.0, a3=2.0, a4=2.0, amp=False):
        super().__init__()
        self.a1, self.a2, self.a3, self.a4 = a1, a2, a3, a4   # paper: 1, 0, 2, 2
        self.perceptual = VGGPerceptual(amp) if a4 > 0 else None

    def forward(self, pred, target):
        # Clamp so SSIM / VGG see valid images (the net can slightly overshoot [0, 1])
        pred = pred.clamp(0, 1)

        l1 = F.l1_loss(pred, target)
        l2 = F.mse_loss(pred, target)
        l_ssim = 1 - ssim(pred, target)
        l_perc = self.perceptual(pred, target) if self.perceptual is not None else pred.new_zeros(())

        total = self.a1 * l1 + self.a2 * l2 + self.a3 * l_ssim + self.a4 * l_perc
        parts = {"l1": l1.item(), "l2": l2.item(), "ssim": l_ssim.item(), "perc": l_perc.item()}
        return total, parts
