"""Paired training data for DAIR.

Expected layout (one folder per degradation task)::

    <root>/<task_folder>/inputImages/<name>.png   degraded image
    <root>/<task_folder>/gtImages/<name>.png      clean reference (same filename)

Each task folder gets an integer label (used by the supervised contrastive
loss of the SDP) and an optional resampling count to balance the tasks.
"""
import glob
import math
import os
import random

import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

IMG_EXTS = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.PNG", "*.JPG")


def _list_images(folder):
    files = []
    for ext in IMG_EXTS:
        files.extend(glob.glob(os.path.join(folder, ext)))
    return sorted(files)


def _resample(items, count, rng):
    """Return exactly `count` items: subsample, or repeat-and-shuffle."""
    if count is None:
        return list(items)
    if len(items) >= count:
        return rng.sample(items, count)
    repeated = (list(items) * math.ceil(count / len(items)))[:count]
    rng.shuffle(repeated)
    return repeated


def build_sample_list(root, tasks, seed=0):
    """tasks: list of dicts with keys folder, label and optional samples."""
    rng = random.Random(seed)
    samples = []
    for task in tasks:
        gt_dir = os.path.join(root, task["folder"], "gtImages")
        in_dir = os.path.join(root, task["folder"], "inputImages")
        pairs = []
        for gt in _list_images(gt_dir):
            inp = os.path.join(in_dir, os.path.basename(gt))
            if os.path.exists(inp):
                pairs.append((inp, gt, int(task["label"])))
        if not pairs:
            raise FileNotFoundError(f"No paired images found in {in_dir} / {gt_dir}")
        pairs = _resample(pairs, task.get("samples"), rng)
        print(f"[data] {task['folder']:<24s} label={task['label']}  samples={len(pairs)}")
        samples.extend(pairs)
    rng.shuffle(samples)
    return samples


class PairedDataset(Dataset):
    """Random 256x256 crops of (degraded, clean) pairs, normalised to [-1, 1].

    Images of labels listed in ``resize_labels`` (low-light in the paper
    setting) are resized to the patch size instead of cropped; images
    smaller than the patch are also resized.
    """

    def __init__(self, samples, patch_size=256, resize_labels=()):
        self.samples = samples
        self.patch = patch_size
        self.resize_labels = set(resize_labels)
        self.to_tensor = T.Compose([T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        inp_path, gt_path, label = self.samples[i]
        inp = Image.open(inp_path).convert("RGB")
        gt = Image.open(gt_path).convert("RGB")
        p = self.patch
        w, h = inp.size
        if label in self.resize_labels or w < p or h < p:
            inp, gt = inp.resize((p, p)), gt.resize((p, p))
        else:
            x, y = random.randint(0, w - p), random.randint(0, h - p)
            inp = inp.crop((x, y, x + p, y + p))
            gt = gt.crop((x, y, x + p, y + p))
        return self.to_tensor(inp), self.to_tensor(gt), torch.tensor(label, dtype=torch.long)
