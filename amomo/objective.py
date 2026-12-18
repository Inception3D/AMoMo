"""Trajectory supervision and training-time contact selection."""

import hashlib

import torch

from .geometry import clamped, decode, read

DROP_STREAM_ID = "amomo.contact_dropout/v1"


def with_training_contact(data, *, step, seed, drop_probability):
    """A supplied point is the target's t0 projection, never its XYZ/depth.

    Offscreen starts cannot be observed-frame clicks and stay unprompted.
    The draw depends on sample, seed and absolute step, independently of rank,
    batch order, future-noise streams and the global torch RNG.
    """
    uv = data["uv"][:, 0].detach().float()
    present = torch.tensor(
        [
            int.from_bytes(
                hashlib.sha256(
                    f"{DROP_STREAM_ID}\0{seed}\0{sample_id}\0{step}".encode()
                ).digest()[:8],
                "big",
            )
            / 2**64
            >= drop_probability
            for sample_id in data["sample_id"]
        ],
        device=uv.device,
        dtype=torch.bool,
    )
    present &= torch.isfinite(uv).all(-1) & ((uv >= 0) & (uv < 1)).all(-1)
    return dict(
        data, contact_uv=torch.where(present[:, None], uv, 0), contact_present=present
    )


def gaussian_log_target(uv, valid, hw, *, sigma_pixels=8):
    """Per-channel normalized log Gaussian at pixel centers; invalid channels sit at 0."""
    height, width = hw
    safe = torch.where(valid[..., None], uv, 0).float()
    x = torch.arange(width, device=uv.device).float() + 0.5
    y = torch.arange(height, device=uv.device).float() + 0.5
    distance = (x[None, None, None] - safe[..., 0, None, None] * width).square() + (
        y[None, None, :, None] - safe[..., 1, None, None] * height
    ).square()
    return (
        (-distance / (2 * sigma_pixels**2))
        .flatten(2)
        .log_softmax(-1)
        .reshape(*uv.shape[:2], height, width)
    )


def trajectory_loss(outputs, data):
    """Fully labelled, 16-waypoint main-paper objective on a same-geometry batch."""
    heat, depth, offset = outputs
    xyz = data["xyz"].float()
    uv = data["uv"].float()
    target = clamped(uv, heat.shape[-2:])
    log_weights = gaussian_log_target(
        target, torch.ones_like(uv[..., 0], dtype=torch.bool), heat.shape[-2:]
    )
    weights = log_weights.exp()
    log_heat = heat.float().flatten(2).log_softmax(-1).reshape_as(heat)
    kl = (weights * (log_weights - log_heat)).sum((-2, -1)).mean(-1).mean()
    log_z = xyz[..., 2].log()
    prediction = read(depth, weights)
    depth_loss = (
        (prediction[:, 0] - log_z[:, 0]).abs()
        + (prediction[:, 1:] - (log_z[:, 1:] - log_z[:, :1])).abs().mean(-1)
    ).mean()
    offset_loss = (read(offset, weights) - (uv - target)).abs().mean((-2, -1)).mean()
    _, points = decode(outputs, data)

    def distance(delta):
        return (delta.square().sum(-1) + 1e-12).sqrt()

    point_loss = distance(points - xyz).mean()
    endpoint = distance(
        (points[:, -1] - points[:, 0]) - (xyz[:, -1] - xyz[:, 0])
    ).mean()
    length = (
        (distance(points.diff(dim=1)).sum(-1) - distance(xyz.diff(dim=1)).sum(-1))
        .abs()
        .mean()
    )
    return kl + depth_loss + offset_loss + point_loss + endpoint + length
