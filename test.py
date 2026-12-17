"""Restore images with a trained DAIR model.

    python test.py --weights 6d --input <dir> --output results/

--weights takes 6d or 5d (released weights, downloaded once to weights/) or a
path to a .pth file.

<dir> can hold images directly or one sub-folder per test set; the folder
structure is mirrored under --output.

--resize W H reproduces the paper protocol (6D: 512 512 for every task;
5D compound: 640 480). Without it, images are reflect-padded to a multiple
of 8 and cropped back after restoration.
"""
import argparse
import glob
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T
from torchvision.utils import save_image

from dair.models import load_dair

EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def find_images(root):
    files = [p for p in glob.glob(os.path.join(root, "**", "*"), recursive=True)
             if p.lower().endswith(EXTS)]
    return sorted(files)


def save_map(deg, size, path):
    """Save a degradation map, upsampled to the image size, as a grey PNG."""
    m = F.interpolate(deg, size=size, mode="bilinear", align_corners=False)[0, 0]
    m = (m - m.min()) / (m.max() - m.min() + 1e-8)
    Image.fromarray((m.cpu().numpy() * 255).astype(np.uint8)).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="6d, 5d, or a path to a .pth file")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--resize", type=int, nargs=2, metavar=("W", "H"),
                    help="resize inputs before restoration (paper protocol)")
    ap.add_argument("--skip-resize", default="",
                    help="comma-separated path substrings that keep native size when --resize is set")
    ap.add_argument("--save-maps", action="store_true", help="also save the 4 degradation maps")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    model = load_dair(args.weights, device)
    to_tensor = T.Compose([T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])
    skip = [s for s in args.skip_resize.split(",") if s]

    images = find_images(args.input)
    if not images:
        raise SystemExit(f"No images found under {args.input}")
    for i, path in enumerate(images, 1):
        img = Image.open(path).convert("RGB")
        if args.resize and not any(s in path for s in skip):
            img = img.resize(tuple(args.resize))
        x = to_tensor(img).unsqueeze(0).to(device)

        h, w = x.shape[2:]
        ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        out, maps = model(x)
        out = out[:, :, :h, :w]

        rel = os.path.relpath(path, args.input)
        dst = os.path.join(args.output, os.path.splitext(rel)[0] + ".png")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        save_image(out * 0.5 + 0.5, dst)
        if args.save_maps:
            for k, m in enumerate(maps):  # map k is at 1/2^k resolution
                s = 2 ** k
                m = m[:, :, : -(-h // s), : -(-w // s)]  # drop padding (ceil division)
                save_map(m, (h, w), dst[:-4] + f"_map{k + 1}.png")
        print(f"[{i}/{len(images)}] {rel}", flush=True)


if __name__ == "__main__":
    main()
