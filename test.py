"""
Test PhyTA-Net on a paired dehazing test set and report PSNR / SSIM.

Folder layout expected under --data_dir:
    input/<name>.png     hazy images
    target/<name>.png    clean images (paired with input in sorted order)

Evaluation is the one used in the paper:
  - PSNR = 20 log10(1 / RMSE) on the clamped full-resolution output, averaged over images;
  - SSIM = pytorch_msssim on both images average-pooled by round(min(H, W) / 256)
    (512x512 images are scored at 256x256).
Images whose size is not a multiple of 32 are reflect-padded for the network and cropped back;
512x512 SateHaze1k images need no padding.

Example:
    python test.py --data_dir ./SateHaze1k/thin/test_data --weights checkpoints/phyta_thin.pth --save_dir results/thin
"""
import os
import argparse
import time
from collections import OrderedDict

import torch
import torch.nn.functional as F
from torchvision.transforms import functional as TF
from PIL import Image
from pytorch_msssim import ssim

from models.phyta_net import build_net

FACTOR = 32
EXT = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')


def load_model(weights, device):
    model = build_net()
    ckpt = torch.load(weights, map_location='cpu')
    sd = ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt
    if any(k.startswith('module.') for k in sd):
        sd = OrderedDict((k[7:], v) for k, v in sd.items())
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', required=True, help='folder containing input/ and target/')
    ap.add_argument('--weights', required=True, help='checkpoint (.pth)')
    ap.add_argument('--save_dir', default='', help='if set, dehazed images are written here')
    ap.add_argument('--cpu', action='store_true', help='run on CPU')
    args = ap.parse_args()

    device = torch.device('cpu' if args.cpu or not torch.cuda.is_available() else 'cuda')
    model = load_model(args.weights, device)
    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)

    inp = sorted(n for n in os.listdir(os.path.join(args.data_dir, 'input')) if n.lower().endswith(EXT))
    tar = sorted(n for n in os.listdir(os.path.join(args.data_dir, 'target')) if n.lower().endswith(EXT))
    assert len(inp) == len(tar), 'input/ and target/ hold different numbers of images'

    psnrs, ssims, times = [], [], []
    with torch.no_grad():
        for i, (ni, nt) in enumerate(zip(inp, tar)):
            x = TF.to_tensor(Image.open(os.path.join(args.data_dir, 'input', ni)).convert('RGB'))[None].to(device)
            y = TF.to_tensor(Image.open(os.path.join(args.data_dir, 'target', nt)).convert('RGB'))[None].to(device)

            h, w = x.shape[2], x.shape[3]
            ph, pw = (-h) % FACTOR, (-w) % FACTOR
            xp = F.pad(x, (0, pw, 0, ph), 'reflect') if (ph or pw) else x

            if device.type == 'cuda':
                torch.cuda.synchronize()
            t0 = time.time()
            r = model(xp)[:, :, :h, :w]
            if device.type == 'cuda':
                torch.cuda.synchronize()
            times.append(time.time() - t0)

            r = torch.clamp(r, 0, 1)
            y = torch.clamp(y, 0, 1)
            p = (20 * torch.log10(1 / ((r - y) ** 2).mean().sqrt())).item()
            k = max(1, round(min(h, w) / 256))
            s = ssim(F.adaptive_avg_pool2d(r, (int(h / k), int(w / k))),
                     F.adaptive_avg_pool2d(y, (int(h / k), int(w / k))),
                     data_range=1.0, size_average=True).item()
            psnrs.append(p)
            ssims.append(s)
            print('%3d %-20s PSNR %.2f  SSIM %.4f' % (i + 1, ni, p, s))

            if args.save_dir:
                TF.to_pil_image(r.squeeze(0).cpu()).save(os.path.join(args.save_dir, ni))

    print('=' * 50)
    print('Images: %d' % len(inp))
    print('Average PSNR: %.2f dB' % (sum(psnrs) / len(psnrs)))
    print('Average SSIM: %.4f' % (sum(ssims) / len(ssims)))
    print('Average time: %.4f s / image' % (sum(times[1:]) / max(1, len(times) - 1)))


if __name__ == '__main__':
    main()
