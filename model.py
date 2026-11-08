"""
MSAFF-Net: Multiscale Attention Feature Fusion Network for single image dehazing
(Lin, Rong & Yu, IEEE Trans. Multimedia, 2023).

Data flow (matches Fig. 1 of the paper):

    hazy --> Conv+ReLU --> [FEU -> FEU -> FEU] --concat--> Channel Attention
                                                               |
                         +-------------- 4 parallel Spatial Attention units (1x1, 3x3, 5x5, 7x7)
                         |
                      concat --> Conv --> Tanh --> (+ hazy)  --> dehazed

FEU = Feature Extraction Unit (residual block with instance norm + two
"network-in-network" 1x1 convs that expand and compress the channels).
"""
import torch
import torch.nn as nn


class FeatureExtractionUnit(nn.Module):
    """Residual block (Conv-IN-ReLU-Conv + skip) followed by an expand/compress 1x1 pair."""

    def __init__(self, ch: int, nin_expand: int = 2, use_nin: bool = True):
        super().__init__()
        # Residual part. Instance norm has learnable affine params (the paper stresses this).
        self.residual = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.InstanceNorm2d(ch, affine=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1),
        )
        # Network-in-Network style cross-channel mixing: widen, then squeeze back.
        # NOTE: the paper's figure shows no activation between these two convs; we add a ReLU
        # because two stacked linear 1x1 convs would collapse into one. Remove if you want it literal.
        self.nin = nn.Sequential(
            nn.Conv2d(ch, ch * nin_expand, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch * nin_expand, ch, 1),
        ) if use_nin else nn.Identity()          # ablation: plain residual unit

    def forward(self, x):
        x = x + self.residual(x)  # skip connection keeps the shallow features
        return self.nin(x)


class ChannelAttention(nn.Module):
    """'What' to look at. Implements Eq. (1)-(4):
        CA = sigmoid( conv(GlobalAvg(F)) + conv(GlobalMax(F)) ),   F_CA = CA * F

    pooling = "both" (paper) | "avg" | "max"  -> the last two are the Table X ablations.
    """

    def __init__(self, ch: int, pooling: str = "both"):
        super().__init__()
        assert pooling in ("both", "avg", "max"), pooling
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        # Only build the branches we use, so an unused conv never adds parameters
        self.conv_avg = nn.Conv2d(ch, ch, 1) if pooling in ("both", "avg") else None
        self.conv_max = nn.Conv2d(ch, ch, 1) if pooling in ("both", "max") else None

    def forward(self, x):
        logits = 0
        if self.conv_avg is not None:
            logits = logits + self.conv_avg(self.avg_pool(x))   # broad haze context
        if self.conv_max is not None:
            logits = logits + self.conv_max(self.max_pool(x))   # fine texture / strongest response
        return x * torch.sigmoid(logits)                         # one weight per channel, broadcast over H, W


class SpatialAttentionUnit(nn.Module):
    """'Where' to look, at ONE receptive-field size. Eq. (5)-(6): SA = sigmoid(conv(relu(avg(F)))).

    Interpretation: 'avg' = channel-wise mean, giving a single H x W map (as in CBAM).
    This is also what keeps the model near the paper's 2 MB; a k x k conv over all channels
    would be far bigger.
    """

    def __init__(self, kernel_size: int, hidden: int = 8):
        super().__init__()
        self.conv_k = nn.Conv2d(1, hidden, kernel_size, padding=kernel_size // 2)
        self.relu = nn.ReLU(inplace=True)
        self.conv_1 = nn.Conv2d(hidden, 1, 1)

    def forward(self, x):
        avg_map = x.mean(dim=1, keepdim=True)                       # (B, 1, H, W)
        sa = torch.sigmoid(self.conv_1(self.relu(self.conv_k(avg_map))))
        return x * sa                                               # same weight map for every channel


class MultiscaleSpatialAttention(nn.Module):
    """Four spatial attention units with different kernel sizes, run in parallel.
    Small kernels see fine detail, large kernels see broad, uneven haze."""

    def __init__(self, kernel_sizes=(1, 3, 5, 7)):
        super().__init__()
        self.units = nn.ModuleList([SpatialAttentionUnit(k) for k in kernel_sizes])

    def forward(self, x):
        return torch.cat([unit(x) for unit in self.units], dim=1)  # (B, 4*C, H, W)


class MSAFFNet(nn.Module):
    """
    Ablation switches (defaults = the full model from the paper):
        num_units              number of feature extraction units          (Table VII)
        use_nin                False -> plain residual units                (Table VIII)
        use_channel_attention  False -> skip channel attention              (Table IX)
        pooling                "both" | "avg" | "max" in channel attention  (Table X)
        kernel_sizes           spatial attention kernel sizes               (Table XI)
        use_spatial_attention  False -> skip multiscale spatial attention   (with the line above off: Table XII)
    """

    def __init__(self, in_ch=3, base_ch=64, num_units=3, kernel_sizes=(1, 3, 5, 7),
                 use_channel_attention=True, pooling="both",
                 use_spatial_attention=True, use_nin=True):
        super().__init__()
        kernel_sizes = tuple(kernel_sizes)              # (JSON gives lists back when we reload a config)

        # Shallow encoder: low-level haze features
        self.head = nn.Sequential(nn.Conv2d(in_ch, base_ch, 3, padding=1), nn.ReLU(inplace=True))

        # Feature extraction module: a chain of units (3 gave the best cost/quality trade-off, Table VII)
        self.units = nn.ModuleList([FeatureExtractionUnit(base_ch, use_nin=use_nin) for _ in range(num_units)])

        fused_ch = base_ch * (num_units + 1)             # head output + every unit output
        self.channel_attention = ChannelAttention(fused_ch, pooling) if use_channel_attention else nn.Identity()

        if use_spatial_attention:
            self.spatial_attention = MultiscaleSpatialAttention(kernel_sizes)
            n_branches = len(kernel_sizes)
        else:
            self.spatial_attention = nn.Identity()       # features pass straight through
            n_branches = 1

        # Fuse the spatial-attention branches back to an RGB residual
        self.tail = nn.Sequential(
            nn.Conv2d(fused_ch * n_branches, in_ch, 3, padding=1),
            nn.Tanh(),
        )

    def forward(self, hazy):
        feat = self.head(hazy)
        collected = [feat]                               # keep shallow + deep features for concat
        for unit in self.units:
            feat = unit(feat)
            collected.append(feat)
        feat = torch.cat(collected, dim=1)

        feat = self.channel_attention(feat)              # which channels matter
        feat = self.spatial_attention(feat)              # where, at several scales
        residual = self.tail(feat)                       # in [-1, 1]

        return hazy + residual                           # global skip: network only learns the haze


if __name__ == "__main__":
    # Quick sanity check: shapes, parameter count, and file size (paper reports ~2 MB)
    net = MSAFFNet()
    x = torch.rand(2, 3, 256, 256)
    y = net(x)
    n_params = sum(p.numel() for p in net.parameters())
    print("output shape :", tuple(y.shape))
    print(f"parameters   : {n_params:,}")
    print(f"size (fp32)  : {n_params * 4 / 1024 ** 2:.2f} MB")
