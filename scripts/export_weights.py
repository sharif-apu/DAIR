"""Strip optimizer/scheduler state from a training checkpoint.

    python scripts/export_weights.py <training_checkpoint.pth> weights/dair_6d.pth --setting 6D

Writes {'sdp': ..., 'restorer': ..., 'meta': ...}; the output loads with
dair.models.load_dair() and test.py.
"""
import argparse
import hashlib
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dair.models import load_dair  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--setting", required=True, help="e.g. 6D or 5D-compound")
    args = ap.parse_args()

    ck = torch.load(args.src, map_location="cpu", weights_only=False)
    if "stateDictED" in ck:
        sdp, rest = ck["stateDictED"], ck["stateDictEG"]
    else:
        sdp, rest = ck["sdp"], ck["restorer"]
    out = {"sdp": sdp, "restorer": rest,
           "meta": {"setting": args.setting, "source_step": int(ck.get("step", -1))}}
    os.makedirs(os.path.dirname(os.path.abspath(args.dst)), exist_ok=True)
    torch.save(out, args.dst)

    load_dair(args.dst)  # strict load check
    sha = hashlib.sha256(open(args.dst, "rb").read()).hexdigest()
    n = sum(v.numel() for v in list(sdp.values()) + list(rest.values()))
    print(f"wrote {args.dst}  params={n / 1e6:.2f}M  sha256={sha}")


if __name__ == "__main__":
    main()
