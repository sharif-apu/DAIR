import hashlib
import os

import torch
import torch.nn as nn

from .sdp import SDP
from .restorer import DAIRRestorer

__all__ = ["SDP", "DAIRRestorer", "DAIR", "load_dair"]


class DAIR(nn.Module):
    """SDP prior encoder + restoration network, for inference."""

    def __init__(self):
        super().__init__()
        self.sdp = SDP()
        self.restorer = DAIRRestorer()

    @torch.no_grad()
    def forward(self, img):
        """img: [B, 3, H, W] in [-1, 1]; H and W must be multiples of 8.

        Returns the restored image in [-1, 1] and the four degradation maps.
        """
        _, mu, _, x1, x2, x3, x4, _ = self.sdp(img, skip_decoder=True)
        return self.restorer(img, x1, x2, x3, x4, mu)


def _extract_state_dicts(ckpt):
    if "sdp" in ckpt and "restorer" in ckpt:          # released weights
        return ckpt["sdp"], ckpt["restorer"]
    if "stateDictED" in ckpt and "stateDictEG" in ckpt:  # training checkpoint
        return ckpt["stateDictED"], ckpt["stateDictEG"]
    raise KeyError("Unrecognised checkpoint format: expected 'sdp'/'restorer' "
                   "or 'stateDictED'/'stateDictEG' keys.")


RELEASE_URL = "https://github.com/sharif-apu/DAIR/releases/download/v1.0/"
PRETRAINED = {  # name: (file, sha256)
    "6d": ("dair_6d.pth", "462aeb2bae32b04aeca8679afa6502cfc5f14a1f5f9c19f808836921f69890cb"),
    "5d": ("dair_5d.pth", "cb042f89d6aba5bf45f05a35358e0392932127f6a867bd221541b6a14989e440"),
}
WEIGHTS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "weights")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_weights(name_or_path):
    """Return a local path. '6d' or '5d' downloads the released weights to weights/ once."""
    if name_or_path not in PRETRAINED:
        return name_or_path
    fname, sha = PRETRAINED[name_or_path]
    path = os.path.normpath(os.path.join(WEIGHTS_DIR, fname))
    if not os.path.isfile(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f"Downloading {fname} from {RELEASE_URL}")
        torch.hub.download_url_to_file(RELEASE_URL + fname, path, progress=True)
    if _sha256(path) != sha:
        raise RuntimeError(f"{path} does not match the released SHA-256; delete it and retry.")
    return path


def load_dair(path, device="cpu"):
    """Build DAIR and load released weights ('6d', '5d' or a .pth path) or a training checkpoint."""
    ckpt = torch.load(resolve_weights(path), map_location="cpu", weights_only=False)
    sdp_sd, rest_sd = _extract_state_dicts(ckpt)
    model = DAIR()
    model.sdp.load_state_dict(sdp_sd, strict=True)
    model.restorer.load_state_dict(rest_sd, strict=True)
    return model.to(device).eval()
