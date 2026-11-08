"""Print one table of every finished/ongoing run, so you and your teammate can merge results.

    python collect_results.py runs          # scans runs/*/results.json
Copy each person's runs/ folders (only the small results.json + config.json are needed) into one place first.
"""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "runs")
rows = []
for f in sorted(root.glob("*/results.json")):
    r = json.loads(f.read_text())
    m = r["model"]
    changes = []                                   # describe only what differs from the full model
    if not m["use_channel_attention"]: changes.append("no channel attn")
    if m["pooling"] != "both": changes.append(f"pool={m['pooling']}")
    if m["kernel_sizes"] != [1, 3, 5, 7]: changes.append("kernels=" + ",".join(map(str, m["kernel_sizes"])))
    if not m["use_spatial_attention"]: changes.append("no spatial attn")
    if not m["use_nin"]: changes.append("no NIN")
    if m["num_units"] != 3: changes.append(f"units={m['num_units']}")
    if r["loss_terms"] != ["l1", "perc", "ssim"]: changes.append("loss=" + "+".join(r["loss_terms"]))
    if r.get("seed", 0) != 0: changes.append(f"seed={r['seed']}")
    rows.append((f.parent.name, ", ".join(changes) or "FULL MODEL", r))

print(f"{'run':<18}{'what changed':<30}{'val PSNR':>9}{'val SSIM':>9}{'SOTS PSNR':>11}{'SOTS SSIM':>10}{'epochs':>7}")
for name, what, r in rows:
    ev = root / name / "eval_sots.json"                  # written by evaluate.py --out_json
    if ev.exists():
        e = json.loads(ev.read_text())
        sots = f"{e['psnr']:>11.2f}{e['ssim']:>10.4f}"
    else:
        sots = f"{'-':>11}{'-':>10}"
    print(f"{name:<18}{what:<30}{r['best_psnr']:>9.2f}{r['best_ssim']:>9.4f}{sots}{r['epochs_done']:>7}")
