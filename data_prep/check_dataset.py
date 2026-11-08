"""Sanity-check a hazy/clear folder pair BEFORE training. No torch needed.

    python check_dataset.py --hazy_dir data/ITS/hazy --clear_dir data/ITS/clear
    python check_dataset.py --hazy_dir data/SOTS/indoor/hazy --clear_dir data/SOTS/indoor/gt

Expected for RESIDE: ITS = 13990 hazy / 1399 clear.  SOTS indoor = 500 hazy / 50 clear.
"""
import argparse
from pathlib import Path

from PIL import Image

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hazy_dir", required=True)
    p.add_argument("--clear_dir", required=True)
    args = p.parse_args()

    hazy = sorted(f for f in Path(args.hazy_dir).iterdir() if f.suffix.lower() in IMG_EXTS)
    clear = {f.stem: f for f in Path(args.clear_dir).iterdir() if f.suffix.lower() in IMG_EXTS}
    print(f"hazy images : {len(hazy)}\nclear images: {len(clear)}")

    # Same pairing rule as HazeDataset: clear name = hazy name up to the first underscore
    missing = [h.name for h in hazy if h.stem.split("_")[0] not in clear]
    print(f"hazy images with NO clear match: {len(missing)}" + (f"  e.g. {missing[:3]}" if missing else "  (good)"))

    # Look at a few pairs: sizes must be identical or training will crash / misalign
    bad_size = 0
    for h in hazy[:: max(1, len(hazy) // 20)]:           # ~20 evenly spaced samples
        c = clear.get(h.stem.split("_")[0])
        if c is not None and Image.open(h).size != Image.open(c).size:
            bad_size += 1
    print(f"size mismatches among ~20 sampled pairs: {bad_size}" + ("  (good)" if bad_size == 0 else "  <-- PROBLEM"))
    if hazy:
        print(f"example: {hazy[0].name}  size {Image.open(hazy[0]).size}")


if __name__ == "__main__":
    main()
