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


def load_dair(path, device="cpu"):
    """Build DAIR and load released weights or a training checkpoint."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    sdp_sd, rest_sd = _extract_state_dicts(ckpt)
    model = DAIR()
    model.sdp.load_state_dict(sdp_sd, strict=True)
    model.restorer.load_state_dict(rest_sd, strict=True)
    return model.to(device).eval()
