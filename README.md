# PhyTA-Net: Physics-Guided Single-Image Dehazing with Learned Transmission and Atmospheric Light Estimation

Official test code and trained models for our ICIP 2026 paper.

**Paper:** *Physics-Guided Single-Image Dehazing with Learned Transmission and Atmospheric Light Estimation*, IEEE International Conference on Image Processing (ICIP), 2026.

PhyTA-Net estimates the transmission and the atmospheric light with two small branches and inverts the atmospheric scattering model, J = (I − A) / T + A. A compact refinement network then adds a learned residual on top of this physics-based estimate, so the physical model stays the anchor of the result. 2.43 M parameters.

## Results (SateHaze1k, PSNR dB / SSIM)

| Subset | PSNR | SSIM |
|---|---|---|
| Thin | 25.38 | 0.9722 |
| Moderate | 27.47 | 0.9748 |
| Thick | 22.98 | 0.9415 |

These are the values `test.py` prints with the released models (the paper lists SSIM to three decimals).

## Setup

```bash
pip install -r requirements.txt
```

Tested with Python 3.6 and PyTorch 1.x; newer versions should also work.

## Data

Download SateHaze1k (Huang et al., WACV 2020) and arrange each test set as:

```
<data_dir>/input/0.png  ...   hazy images
<data_dir>/target/0.png ...   clean images (same file names)
```

## Testing

```bash
python test.py --data_dir <thin test set>  --weights checkpoints/phyta_thin.pth  --save_dir results/thin
python test.py --data_dir <mod test set>   --weights checkpoints/phyta_mod.pth   --save_dir results/mod
python test.py --data_dir <thick test set> --weights checkpoints/phyta_thick.pth --save_dir results/thick
```

`test.py` prints PSNR and SSIM for every image and the averages. PSNR is computed on the full-resolution output; SSIM on both images average-pooled by `round(min(H, W) / 256)` (256×256 for 512×512 images), as in the paper. Images whose size is not a multiple of 32 are reflect-padded for the network and cropped back. Add `--cpu` to run without a GPU.

## Citation

```bibtex
@inproceedings{phytanet2026,
  title     = {Physics-Guided Single-Image Dehazing with Learned Transmission and Atmospheric Light Estimation},
  author    = {TODO: author list as in the paper},
  booktitle = {IEEE International Conference on Image Processing (ICIP)},
  year      = {2026}
}
```

## License

MIT (see `LICENSE`).
