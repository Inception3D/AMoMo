"""Pixel-centre camera geometry and the metric trajectory readout."""

import torch

from .contact import contact_condition, sample_frame_point


def softargmax(logits):
    """Independent spatial normalization for every trajectory heatmap channel."""
    batch, channels, height, width = logits.shape
    probability = logits.float().flatten(2).softmax(-1).reshape_as(logits)
    x = (torch.arange(width, device=logits.device).float() + 0.5) / width
    y = (torch.arange(height, device=logits.device).float() + 0.5) / height
    return torch.stack(
        ((probability * x).sum((-2, -1)), (probability * y[:, None]).sum((-2, -1))), -1
    )


def ray_map(intrinsics, hw, *, pad=0):
    """Per-pixel ((u-cx)/fx, (v-cy)/fy) at the raster's pixel centres, extended `pad` pixels past every edge; K normalized."""
    height, width = hw
    fx, fy, cx, cy = intrinsics.tolist()
    x = (
        (torch.arange(-pad, width + pad, device=intrinsics.device).float() + 0.5)
        / width
        - cx
    ) / fx
    y = (
        (torch.arange(-pad, height + pad, device=intrinsics.device).float() + 0.5)
        / height
        - cy
    ) / fy
    return torch.stack(
        (x[None].expand(height + 2 * pad, -1), y[:, None].expand(-1, width + 2 * pad))
    )


def clamped(uv, hw):
    """Heatmap target: the projection clamped to the raster's outer pixel centres."""
    height, width = hw
    low = uv.new_tensor([0.5 / width, 0.5 / height])
    return torch.minimum(torch.maximum(uv, low), 1 - low)


def read(maps, weights):
    """Weighted spatial readout of per-point maps: [B,P,(C,)H,W] x [B,P,H,W]."""
    if maps.ndim == 5:
        weights = weights[:, :, None]
    return (maps.float() * weights.float()).sum((-2, -1))


def back_project(uv, z, intrinsics):
    fx, fy, cx, cy = intrinsics.unbind(-1)
    return torch.stack(
        (
            (uv[..., 0] - cx[..., None]) / fx[..., None] * z,
            (uv[..., 1] - cy[..., None]) / fy[..., None] * z,
            z,
        ),
        -1,
    )


def decode(outputs, data):
    """Decode normalized UV, then metric XYZ in the observed camera frame."""
    heat, depth, offset = outputs
    probability = heat.float().flatten(2).softmax(-1).reshape_as(heat)
    uv = softargmax(heat) + read(offset, probability)
    log_depth = read(depth, probability)
    if data.get("contact_uv") is not None:
        point, present = contact_condition(data)
        uv = torch.cat(
            (torch.where(present[:, None], point, uv[:, 0])[:, None], uv[:, 1:]), 1
        )
        z0 = torch.where(
            present, sample_frame_point(depth[:, :1], point)[:, 0], log_depth[:, 0]
        )
        log_depth = torch.cat((z0[:, None], log_depth[:, 1:]), 1)
    z = (
        log_depth[:, :1]
        + torch.cat((torch.zeros_like(log_depth[:, :1]), log_depth[:, 1:]), 1)
    ).exp()
    return uv, back_project(uv, z, data["intrinsics"].float())
