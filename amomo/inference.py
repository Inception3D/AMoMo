"""Predict a 16-waypoint camera-frame trajectory from one encoded RGB-D observation."""

from pathlib import Path

import torch

from amomo.backbone import sample_future_noise
from amomo.checkpoints import (
    default_checkpoint_path,
    load_wan22_transformer,
    load_weights,
)
from amomo.geometry import decode
from amomo.inputs import place_for_inference
from amomo.model import AMoMo


@torch.no_grad()
def predict(
    model, observation, *, sample_id, contact_uv=None, seed=None, device="cuda"
):
    device = torch.device(device)
    data = {
        k: v[None].to(device) if torch.is_tensor(v) else v
        for k, v in observation.items()
    }
    if data.get("future_noise") is None and seed is not None:
        data["future_noise"] = sample_future_noise(
            data["latent"], seed=seed, sample_id=sample_id
        )
    if contact_uv is not None:
        data["contact_uv"] = torch.tensor(
            [contact_uv], device=device, dtype=torch.float32
        )
    with torch.autocast(device.type, dtype=torch.bfloat16):
        uv, xyz = decode(model(data), data)
    if (
        not torch.isfinite(xyz).all()
        or not torch.isfinite(uv).all()
        or (xyz[..., 2] <= 0).any()
    ):
        raise ValueError("Invalid trajectory prediction")
    return dict(
        sample_id=sample_id, xyz_camera_m=xyz[0].tolist(), uv_normalized=uv[0].tolist()
    )


def add_checkpoint_arguments(parser):
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument(
        "--checkpoint",
        type=Path,
        help="Official step010000.safetensors (defaults to $AMOMO_WEIGHTS or ckpt/step010000.safetensors)",
    )
    weights.add_argument(
        "--retrained-checkpoint", type=Path, help="Weights from amomo-train"
    )


def prediction_model(args):
    model = AMoMo(load_wan22_transformer(args.model_root)).eval()
    ckpt = args.retrained_checkpoint or args.checkpoint or default_checkpoint_path()
    load_weights(
        model,
        ckpt,
        retrained=args.retrained_checkpoint is not None,
    )
    place_for_inference(model, "cuda", args.cpu_offload)
    return model
