"""Evaluate a trained MSAFF-Net on a paired test set, and/or dehaze a single image / folder.

    # Quantitative: average PSNR / SSIM on SOTS-indoor, saving outputs
    python evaluate.py --weights runs/exp1/best.pth \
                       --hazy_dir data/SOTS/indoor/hazy --clear_dir data/SOTS/indoor/gt --save_dir results

    # Just dehaze images (no ground truth needed)
    python evaluate.py --weights runs/exp1/best.pth --hazy_dir my_photos --save_dir results
"""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image
import torchvision.transforms.functional as TF

from dataset import HazeDataset, IMG_EXTS
from metrics import psnr, ssim
from model import MSAFFNet


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--hazy_dir", required=True)
    p.add_argument("--clear_dir", default=None, help="ground-truth folder (omit to only dehaze)")
    p.add_argument("--save_dir", default=None)
    p.add_argument("--out_json", default=None, help="write the average PSNR/SSIM to this file (paired mode)")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Rebuild the exact variant that was trained (train.py saves config.json beside the weights)
    cfg_path = Path(args.weights).parent / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    model = MSAFFNet(**cfg).to(device)
    ckpt = torch.load(args.weights, map_location=device)
    model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)   # works for best.pth AND last.pth
    model.eval()

    save_dir = Path(args.save_dir) if args.save_dir else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)

    if args.clear_dir:                                  # ---- paired evaluation ----
        data = HazeDataset(args.hazy_dir, args.clear_dir, train=False)
        psnrs, ssims = [], []
        for hazy, clear, name in data:
            out = model(hazy.unsqueeze(0).to(device)).clamp(0, 1)
            clear = clear.unsqueeze(0).to(device)
            psnrs.append(psnr(out, clear).item())
            ssims.append(ssim(out, clear).item())
            if save_dir:
                TF.to_pil_image(out.squeeze(0).cpu()).save(save_dir / name)
        mean_psnr, mean_ssim = sum(psnrs) / len(psnrs), sum(ssims) / len(ssims)
        print(f"{len(psnrs)} images | PSNR {mean_psnr:.2f} dB | SSIM {mean_ssim:.4f}")
        if args.out_json:                                # keep the number next to the run, so it can be merged later
            Path(args.out_json).write_text(json.dumps(
                {"n_images": len(psnrs), "psnr": mean_psnr, "ssim": mean_ssim, "weights": args.weights}, indent=2))
    else:                                               # ---- plain dehazing ----
        for path in sorted(Path(args.hazy_dir).iterdir()):
            if path.suffix.lower() not in IMG_EXTS:
                continue
            hazy = TF.to_tensor(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
            out = model(hazy).clamp(0, 1).squeeze(0).cpu()
            TF.to_pil_image(out).save((save_dir or Path(".")) / path.name)
            print("saved", path.name)


if __name__ == "__main__":
    main()
