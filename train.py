"""Train MSAFF-Net (full model or any ablation variant).

Full model (RESIDE ITS for training, SOTS-indoor for validation):
    python train.py --hazy_dir data/ITS/hazy --clear_dir data/ITS/clear \
                    --val_hazy_dir data/SOTS/indoor/hazy --val_clear_dir data/SOTS/indoor/gt \
                    --out_dir runs/full

Ablation examples (add the same data arguments as above, and change only --out_dir + one flag):
    --out_dir runs/no_ca        --no_channel_attention
    --out_dir runs/pool_avg     --pooling avg
    --out_dir runs/k_3_5_7      --kernels 3,5,7
    --out_dir runs/loss_l2      --loss_terms l2
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from dataset import HazeDataset
from losses import MixedLoss
from metrics import psnr, ssim
from model import MSAFFNet

# Loss weights. Main model = paper's L1 + SSIM + perceptual (alpha = 1, 2, 2; L2 weight 0).
# Table XIII also trains with L2 alone and L2+Lp+Ls; the paper doesn't give that weight, we use 1.
LOSS_WEIGHTS = {"l1": 1.0, "l2": 1.0, "ssim": 2.0, "perc": 2.0}


def parse_args():
    p = argparse.ArgumentParser()
    # data / optimisation
    p.add_argument("--hazy_dir", required=True)
    p.add_argument("--clear_dir", required=True)
    p.add_argument("--val_hazy_dir", default=None)
    p.add_argument("--val_clear_dir", default=None)
    p.add_argument("--out_dir", default="runs/exp1")
    p.add_argument("--epochs", type=int, default=100)      # paper: 10000 (see earlier note)
    p.add_argument("--batch_size", type=int, default=6)    # paper: 6
    p.add_argument("--lr", type=float, default=1e-4)       # paper: 1e-4, Adam
    p.add_argument("--lr_step", type=int, default=40)      # paper: x0.1 every 1000 of 10000 epochs
    p.add_argument("--crop", type=int, default=256)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--val_limit", type=int, default=100, help="validate on first N images (0 = all)")
    p.add_argument("--seed", type=int, default=0, help="keep identical across ablation runs")
    p.add_argument("--train_limit", type=int, default=0,
                   help="train on a random subset of N images (0 = all). Same N + seed -> same subset in every run")
    p.add_argument("--amp", action="store_true", help="mixed precision (float16) on GPU: faster, optional")
    p.add_argument("--resume", default=None, help="path to a checkpoint to continue from")
    # ablation switches (defaults = full model)
    p.add_argument("--num_units", type=int, default=3)
    p.add_argument("--no_nin", action="store_true", help="plain residual units (Table VIII)")
    p.add_argument("--no_channel_attention", action="store_true", help="Table IX")
    p.add_argument("--pooling", choices=["both", "avg", "max"], default="both", help="Table X")
    p.add_argument("--kernels", default="1,3,5,7", help="spatial attention kernel sizes (Table XI)")
    p.add_argument("--no_spatial_attention", action="store_true")
    p.add_argument("--loss_terms", default="l1,ssim,perc", help="any of l1,l2,ssim,perc (Table XIII)")
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def validate(model, loader, device, limit):
    """Average PSNR / SSIM on full-size validation images."""
    model.eval()
    psnrs, ssims = [], []
    for i, (hazy, clear, _) in enumerate(loader):
        if limit and i >= limit:
            break
        out = model(hazy.to(device)).clamp(0, 1)
        clear = clear.to(device)
        psnrs.append(psnr(out, clear).item())
        ssims.append(ssim(out, clear).item())
    model.train()
    return sum(psnrs) / len(psnrs), sum(ssims) / len(ssims)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = True

    # ---- model config: saved next to the weights so evaluate.py can rebuild the SAME variant ----
    model_cfg = dict(
        num_units=args.num_units,
        kernel_sizes=[int(k) for k in args.kernels.split(",")],
        use_channel_attention=not args.no_channel_attention,
        pooling=args.pooling,
        use_spatial_attention=not args.no_spatial_attention,
        use_nin=not args.no_nin,
    )
    # Safety: never continue (--resume) a run that was trained with a DIFFERENT variant or loss.
    # (Typical mistake: forgetting to change RUN_NAME, so the new run would pick up another run's weights.)
    old_cfg, old_args = out_dir / "config.json", out_dir / "args.json"
    if args.resume and old_cfg.exists() and old_args.exists():
        same_model = json.loads(old_cfg.read_text()) == json.loads(json.dumps(model_cfg))
        same_loss = json.loads(old_args.read_text()).get("loss_terms") == args.loss_terms
        if not (same_model and same_loss):
            raise SystemExit("ERROR: this folder holds a run with a different model/loss. "
                             "Use a new RUN_NAME / --out_dir instead of resuming it.")
    (out_dir / "config.json").write_text(json.dumps(model_cfg, indent=2))
    (out_dir / "args.json").write_text(json.dumps(vars(args), indent=2))

    # ---- loss: weight 0 for every term that is not selected ----
    terms = {t.strip() for t in args.loss_terms.split(",")}
    unknown = terms - set(LOSS_WEIGHTS)
    if unknown:
        raise SystemExit(f"Unknown loss terms {unknown}; choose from {sorted(LOSS_WEIGHTS)}")
    w = {t: (LOSS_WEIGHTS[t] if t in terms else 0.0) for t in LOSS_WEIGHTS}

    train_set = HazeDataset(args.hazy_dir, args.clear_dir, train=True, crop_size=args.crop)
    if args.train_limit:                                  # fixed random subset: smoke tests and shorter ablation runs
        keep = random.Random(args.seed).sample(range(len(train_set)), args.train_limit)
        train_set = Subset(train_set, keep)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, drop_last=True, pin_memory=True)
    val_loader = None
    if args.val_hazy_dir:
        val_set = HazeDataset(args.val_hazy_dir, args.val_clear_dir, train=False)
        val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=2)

    model = MSAFFNet(**model_cfg).to(device)
    use_amp = args.amp and device.type == "cuda"
    criterion = MixedLoss(a1=w["l1"], a2=w["l2"], a3=w["ssim"], a4=w["perc"], amp=use_amp).to(device)
    try:                                                  # scaler keeps tiny float16 gradients from vanishing
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except (AttributeError, TypeError):                   # older PyTorch
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_step, gamma=0.1)

    start_epoch, best = 0, {"psnr": 0.0, "ssim": 0.0, "epoch": -1}
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch, best = ckpt["epoch"] + 1, ckpt["best"]
        print(f"Resumed from epoch {start_epoch}")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Training on {device} | {len(train_set)} images | {n_params:,} parameters | mixed precision: {use_amp}")
    print(f"Model config: {model_cfg}\nLoss terms  : {sorted(terms)}")

    for epoch in range(start_epoch, args.epochs):
        t0, running = time.time(), 0.0
        for hazy, clear, _ in train_loader:
            hazy, clear = hazy.to(device, non_blocking=True), clear.to(device, non_blocking=True)

            optimizer.zero_grad()
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                pred = model(hazy)
            loss, parts = criterion(pred.float(), clear)       # losses are computed in float32
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item()

        scheduler.step()
        msg = (f"epoch {epoch + 1:4d}/{args.epochs} | loss {running / len(train_loader):.4f} "
               f"| lr {scheduler.get_last_lr()[0]:.1e} | {time.time() - t0:.0f}s")

        if val_loader is not None:
            val_psnr, val_ssim = validate(model, val_loader, device, args.val_limit)
            msg += f" | val PSNR {val_psnr:.2f} dB, SSIM {val_ssim:.4f}"
            if val_psnr > best["psnr"]:                              # keep the best model seen so far
                best = {"psnr": val_psnr, "ssim": val_ssim, "epoch": epoch + 1}
                torch.save(model.state_dict(), out_dir / "best.pth")
        print(msg)

        # One-line summary per run, so results from different runs/people can be tabulated (collect_results.py)
        (out_dir / "results.json").write_text(json.dumps({
            "best_psnr": best["psnr"], "best_ssim": best["ssim"], "best_epoch": best["epoch"],
            "epochs_done": epoch + 1, "params": n_params, "model": model_cfg,
            "loss_terms": sorted(terms), "seed": args.seed}, indent=2))

        # Full checkpoint every epoch so a crashed Colab session can be resumed
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "epoch": epoch, "best": best},
                   out_dir / "last.pth")


if __name__ == "__main__":
    main()
