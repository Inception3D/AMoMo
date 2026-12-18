"""Optional observed-frame contact, in unpadded frame-normalized UV coordinates."""

from __future__ import annotations

import torch
from torch import nn


def contact_condition(data):
    """Validate the external prompt; absent slots are independent of their stored UV.

    No prompt keys (or contact_uv=None) means no contact. A UV tensor alone
    means every sample has a contact. A boolean mask permits mixed batches.
    Present points are finite and in [0,1), on the observed RGB frame.
    """
    rgb = data["rgb"]
    uv, present = data.get("contact_uv"), data.get("contact_present")
    if uv is None:
        if present is not None:
            raise ValueError("contact_present requires contact_uv")
        return rgb.new_zeros((rgb.shape[0], 2), dtype=torch.float32), torch.zeros(
            rgb.shape[0], device=rgb.device, dtype=torch.bool
        )
    if (
        not isinstance(uv, torch.Tensor)
        or uv.shape != (rgb.shape[0], 2)
        or not uv.is_floating_point()
        or uv.device != rgb.device
    ):
        raise ValueError("contact_uv must be a floating [B,2] tensor on the RGB device")
    if present is None:
        present = torch.ones(rgb.shape[0], device=rgb.device, dtype=torch.bool)
    if (
        not isinstance(present, torch.Tensor)
        or present.shape != (rgb.shape[0],)
        or present.dtype != torch.bool
        or present.device != rgb.device
    ):
        raise ValueError(
            "contact_present must be a boolean [B] tensor on the RGB device"
        )
    active = uv[present]
    if not torch.isfinite(active).all() or ((active < 0) | (active >= 1)).any():
        raise ValueError(
            "present contact_uv must be finite and inside the observed frame [0,1)"
        )
    return torch.where(present[:, None], uv.float(), 0), present


def prompt_raster(uv, present, hw, *, frame_hw, stride):
    """Gaussian + presence at feature pixel centres, in frame units, never pad units.

    The Gaussian sigma is 4 RGB pixels, or one feature cell at coarse scales.
    Presence is zero beyond the observed frame, including right/bottom padding.
    """
    height, width = frame_hw
    y = (torch.arange(hw[0], device=uv.device).float() + 0.5) * stride
    x = (torch.arange(hw[1], device=uv.device).float() + 0.5) * stride
    squared = (x[None, None, :] - uv[:, 0, None, None] * width).square() + (
        y[None, :, None] - uv[:, 1, None, None] * height
    ).square()
    observed = ((y[:, None] < height) & (x[None, :] < width))[None] & present[
        :, None, None
    ]
    gaussian = (-squared / (2 * max(4, stride) ** 2)).exp() * observed
    return torch.stack((gaussian, observed.float()), 1)


class ContactPrompt(nn.Module):
    """Coarse and fine contact residuals are exactly zero for absent clicks.

    Every parameter stays in the graph for all-absent batches, for DDP. Zero final layers preserve the initial decoder output.
    """

    def __init__(self):
        super().__init__()
        self.coarse = self._projection(256)
        self.fine = self._projection(32)

    @staticmethod
    def _projection(channels):
        layer = nn.Sequential(
            nn.Conv2d(2, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, channels, 1)
        )
        nn.init.zeros_(layer[-1].weight)
        nn.init.zeros_(layer[-1].bias)
        return layer

    def forward(self, value, uv, present, *, frame_hw, coarse):
        maps = prompt_raster(
            uv, present, value.shape[-2:], frame_hw=frame_hw, stride=32 if coarse else 2
        )
        projected = (self.coarse if coarse else self.fine)(maps)
        return value + (projected * present[:, None, None, None]).to(value.dtype)


def sample_frame_point(field, uv):
    """Bilinear sample [B,C,H,W] at frame UV, with pixel-centre border clamping.

    Separable contraction avoids grid_sample's nondeterministic CUDA backward.
    This is for the full-resolution predicted depth, not a sensor-depth lookup.
    """
    height, width = field.shape[-2:]
    xy = uv.float() * uv.new_tensor((width, height)) - 0.5
    x, y = xy[:, 0].clamp(0, width - 1), xy[:, 1].clamp(0, height - 1)
    wx = (
        1 - (torch.arange(width, device=field.device)[None] - x[:, None]).abs()
    ).clamp_min(0)
    wy = (
        1 - (torch.arange(height, device=field.device)[None] - y[:, None]).abs()
    ).clamp_min(0)
    return torch.einsum("bchw,bh,bw->bc", field.float(), wy, wx)
