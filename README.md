# MSAFF-Net for Single Image Dehazing: Implementation and Component Analysis

[![Open the demo in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ShamithaReddy2005/msaff-net-dehazing/blob/main/notebooks/MSAFF-Net_Demo.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A PyTorch re-implementation of **MSAFF-Net** (Lin, Rong & Yu, *IEEE Transactions on Multimedia*, 2023), a lightweight network that removes haze from a single image using channel attention and multiscale spatial attention. We trained the full model and **11 variants** under identical settings to measure how much each component contributes.

> This is an independent re-implementation written from the paper's description. It is not the authors' code. Where the paper leaves details open we made a choice, listed under [Implementation notes](#implementation-notes).

## Try it

Open the demo notebook (badge above), choose *Runtime → Run all*, then upload a hazy image. It loads the trained baseline weights from this repository. No GPU is required.

The model was trained on synthetic **indoor** haze only (RESIDE ITS) for 5 epochs, so it works best on similar images; real outdoor haze may look worse.

## Results

Test set: **SOTS-indoor, 500 images**. Weights after the last epoch (5 epochs), seed 0, one run per row. The paper trains for 10,000 epochs and reports 35.82 dB / 0.9976 for the full model, so our absolute numbers are much lower; the table is meant for comparing variants with each other.

| Run | What changed | PSNR (dB) | SSIM | Parameters |
|---|---|---|---|---|
| *hazy input* | *no processing* | *11.97* | *0.6945* | – |
| `full` | **baseline** (full MSAFF-Net) | 21.56 | 0.8948 | 433,447 |
| `no_ca` | channel attention removed | 19.98 | 0.8752 | 301,863 |
| `no_attn` | channel and spatial attention removed | 20.09 | 0.8791 | 280,387 |
| `pool_avg` | average pooling only | 19.76 | 0.8787 | 367,655 |
| `pool_max` | max pooling only | 20.90 | 0.8913 | 367,655 |
| `k_1_3_5` | spatial kernels 1,3,5 | 21.76 | 0.8950 | 426,126 |
| `k_1_3_5_7_9` | spatial kernels 1,3,5,7,9 | 20.94 | 0.8898 | 441,024 |
| `k_1_3_5_7_9_11` | spatial kernels 1,3,5,7,9,11 | 21.61 | 0.8955 | 448,921 |
| `loss_l1` | L1 loss only | 23.33 | 0.8902 | 433,447 |
| `loss_l2` | L2 loss only | 22.38 | 0.8749 | 433,447 |
| `loss_perc_ssim` | perceptual + SSIM loss | 21.13 | 0.8877 | 433,447 |
| `loss_l2_perc_ssim` | L2 + perceptual + SSIM loss | 21.35 | 0.8885 | 433,447 |

The baseline uses L1 + 2·(1 − SSIM) + 2·perceptual loss, as in the paper.
Per-run files, including the two extra baseline seeds (`full_seed1`, `full_seed2`), are in [`results/`](results/).

### Run-to-run variation

The baseline was repeated with three seeds (same settings, SOTS-indoor, 500 images):

| Seed | PSNR (dB) | SSIM |
|---|---|---|
| 0 | 21.56 | 0.8948 |
| 1 | 21.02 | 0.8901 |
| 2 | 21.78 | 0.8962 |
| **mean ± sd** | **21.45 ± 0.39** | **0.8937 ± 0.0032** |

The spread between seeds is 0.76 dB, and two standard deviations is about 0.8 dB. The ablation runs use seed 0 only, so differences from the baseline of less than about 0.8 dB should not be read as real effects. Three seeds give only a rough estimate of the spread.

**What the runs suggest:**

- The trained model improves PSNR by about 9.6 dB over the unprocessed hazy images.
- Removing attention lowers PSNR by about 1.5 dB, and average-only pooling is about 1.8 dB lower than using both. Both gaps are larger than the seed-to-seed spread and match the direction the paper reports. Max-only pooling (-0.66 dB) is within about two standard deviations of the baseline.
- Changing the set of spatial-attention kernel sizes shows no effect beyond the seed-to-seed spread.
- Pixel-only losses give higher PSNR than the mixed losses (L1 +1.77 dB, L2 +0.82 dB, both beyond the spread), while the baseline's mixed loss has the best SSIM. The paper reports the mixed loss as best on both metrics, so this part is not reproduced under our short schedule. The three mixed-loss variants differ from each other by less than the spread.

![Qualitative results](figures/qualitative.png)

*Four SOTS-indoor scenes (1400, 1415, 1430, 1445), chosen in advance and not by quality. The dB values are PSNR against the ground truth for that single image.*

## Run the experiments

Every experiment is the same code with one flag changed.
Open [`notebooks/MSAFF-Net_Train_Evaluate.ipynb`](notebooks/MSAFF-Net_Train_Evaluate.ipynb) in Google Colab (T4 GPU), set `RUN_NAME`, and run the cells. One run takes about 70 minutes.

From the command line, the baseline is:

```bash
pip install -r requirements.txt
python data_prep/split_its.py --its_dir <ITS folder with hazy/ and clear/> --out_dir data/ITS_split
python train.py --hazy_dir data/ITS_split/train/hazy --clear_dir data/ITS_split/train/clear \
                --val_hazy_dir data/ITS_split/val/hazy --val_clear_dir data/ITS_split/val/clear \
                --out_dir runs/full --epochs 5 --lr_step 4 --val_limit 100 --seed 0 --amp
python evaluate.py --weights runs/full/last.pth --hazy_dir <SOTS>/indoor/hazy --clear_dir <SOTS>/indoor/clear
```

Add one flag for an ablation, for example `--pooling max`, `--no_channel_attention`, `--kernels 1,3,5` or `--loss_terms l2,perc,ssim` (full list in the notebook).

**Data (not included).** RESIDE-Standard: ITS for training and validation, SOTS-indoor for testing ([RESIDE](https://sites.google.com/view/reside-dehaze-datasets/reside-standard)). ITS is split by clear-image ID into 13,000 training and 990 validation hazy images, so no scene appears in both.

## Training settings (identical for every run)

Adam, learning rate 1e-4 for epochs 1-4 and 1e-5 for epoch 5, batch size 6, random 256×256 crops with flips and rotations, mixed precision, seed 0, 5 epochs (about 65,000 training crops and 10,830 updates), one NVIDIA T4 GPU.

## Implementation notes

Choices we made where the paper does not specify the detail:

- Spatial attention uses the channel-wise mean as a single-channel map, followed by a k×k convolution, ReLU and a 1×1 convolution.
- A ReLU sits between the two 1×1 convolutions of each feature extraction unit.
- Channel width is 64, giving 433,447 parameters (about 1.7 MB in float32).
- The perceptual loss is the MSE between VGG-16 `relu3_3` features; the weight of the L2 term in the L2 runs is 1.
- Kernel-size runs are read as larger kernels added to a fixed 1×1 unit, because the paper's 3×3, 5×5, 7×7 row matches its main result.

## Repository structure

```
model.py            MSAFF-Net and the ablation switches
losses.py           L1, L2, SSIM and VGG perceptual losses
metrics.py          PSNR and SSIM
dataset.py          paired hazy/clear image dataset
train.py            training (all experiments)
evaluate.py         evaluation on a paired test set, or dehazing of your own images
collect_results.py  one table of all runs
data_prep/          ITS train/validation split and data checks
notebooks/          demo and training/evaluation notebooks
weights/            trained baseline weights
results/            results of all runs
figures/            qualitative figure
```

## Limitations

- 5 epochs per run against 10,000 in the paper, so models are not converged.
- One run (seed 0) per ablation configuration; run-to-run variation was measured only for the baseline (three seeds).
- Only synthetic indoor haze (RESIDE ITS / SOTS-indoor); no outdoor or real-world haze evaluation.
- Several implementation details are our interpretation of the paper (see above).
- Per-epoch training logs were not saved.

## References

- C. Lin, X. Rong, X. Yu, "MSAFF-Net: Multiscale Attention Feature Fusion Networks for Single Image Dehazing and Beyond," *IEEE Transactions on Multimedia*, vol. 25, pp. 3089-3100, 2023. DOI: 10.1109/TMM.2022.3155937
- B. Li et al., "Benchmarking Single-Image Dehazing and Beyond," *IEEE Transactions on Image Processing*, vol. 28, pp. 492-505, 2019 (RESIDE dataset).

## Authors

Shamitha, Harshadha, Advitiya, Bhavika. Supervisor: Dr. Himanshu Mittal.
Department of Artificial Intelligence and Data Sciences, Indira Gandhi Delhi Technical University for Women (IGDTUW), Delhi, India.

## License

MIT (see [LICENSE](LICENSE)). The datasets have their own terms.
