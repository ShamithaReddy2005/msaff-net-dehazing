"""Split RESIDE-Standard ITS into train / val BY CLEAR-IMAGE ID (so no scene is in both).

ITS has 1399 clear images, each with 10 hazy versions (1_1_0.9.png ... 1_10_0.98.png).
Default: 99 ids -> val (990 hazy images, the paper's validation size), 1300 ids -> train (13,000).
Uses symlinks, so nothing is copied and no disk space is used.

    python split_its.py --its_dir <ITS folder with hazy/ and clear/> --out_dir /content/data/ITS_split
"""
import argparse
import random
from pathlib import Path

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def link(src: Path, dst_dir: Path):
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / src.name
    if not dst.exists():
        dst.symlink_to(src.resolve())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--its_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--val_ids", type=int, default=99)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    its, out = Path(args.its_dir), Path(args.out_dir)
    clear = {f.stem: f for f in (its / "clear").iterdir() if f.suffix.lower() in IMG_EXTS}
    hazy = [f for f in sorted((its / "hazy").iterdir()) if f.suffix.lower() in IMG_EXTS]

    ids = sorted(clear)
    random.Random(args.seed).shuffle(ids)                 # same seed -> same split for you and your teammate
    val_ids = set(ids[: args.val_ids])

    for img_id, path in clear.items():
        link(path, out / ("val" if img_id in val_ids else "train") / "clear")
    skipped = 0
    for path in hazy:
        img_id = path.stem.split("_")[0]
        if img_id not in clear:
            skipped += 1
            continue
        link(path, out / ("val" if img_id in val_ids else "train") / "hazy")

    for split in ("train", "val"):
        n_h = len(list((out / split / "hazy").iterdir()))
        n_c = len(list((out / split / "clear").iterdir()))
        print(f"{split}: {n_h} hazy, {n_c} clear")
    if skipped:
        print(f"WARNING: {skipped} hazy images had no clear match and were skipped")


if __name__ == "__main__":
    main()
