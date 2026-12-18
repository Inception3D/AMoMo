"""First-frame RGB, metric depth and instruction encoders."""

import html
import math
import re
from pathlib import Path

import ftfy
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .geometry import ray_map


def clean_prompt(prompt: str) -> str:
    """Apply the pinned Diffusers Wan prompt-cleaning semantics."""

    if not isinstance(prompt, str) or not prompt:
        raise ValueError("Instruction must be a non-empty string")
    value = ftfy.fix_text(prompt)
    value = html.unescape(html.unescape(value)).strip()
    value = re.sub(r"\s+", " ", value).strip()
    if not value:
        raise ValueError("Instruction is empty after cleaning")
    return value


def masked_resize(log_depth, valid, size):
    """Antialiased downsample that averages valid pixels only; keep >50% coverage."""
    total = torch.nn.functional.interpolate(
        (log_depth * valid)[None, None],
        size=size,
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )[0, 0]
    weight = torch.nn.functional.interpolate(
        valid.float()[None, None],
        size=size,
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )[0, 0]
    keep = weight > 0.5
    return torch.where(keep, total / weight.clamp_min(1e-6), 0), keep


def raster_hw(native_hw, long_edge):
    if long_edge == 0:
        return tuple(native_hw)
    scale = min(1.0, long_edge / max(native_hw))
    return tuple(max(1, round(size * scale)) for size in native_hw)


def resize_encoder_rgb(rgb, geometry):
    size = tuple(geometry["content_hw"])
    if rgb.ndim != 3 or rgb.shape[0] != 3:
        raise ValueError("encoder RGB must be float CHW in [0,1]")
    if rgb.shape[-2:] != size:
        rgb = F.interpolate(
            rgb[None], size=size, mode="bilinear", align_corners=False, antialias=True
        )[0]
    return rgb.clamp(0, 1).mul(255).round().to(torch.uint8)


def encoder_geometry(native_hw):
    candidates = []
    for cells in range(1, 129):
        scale = cells * 32 / max(native_hw)
        size = tuple(max(1, round(n * scale)) for n in native_hw)
        grid = tuple(math.ceil(n / 32) for n in size)
        count = math.prod(grid)
        if 800 <= count <= 900:
            candidates.append((abs(count - 864), count * 1024 - math.prod(size), size))
    if not candidates:
        raise ValueError("Image aspect ratio cannot fit the encoder token budget")
    content = min(candidates)[2]
    return {
        "content_hw": list(content),
        "grid_hw": [math.ceil(n / 32) for n in content],
    }


def read_observation(rgb_path, depth_path, depth_unit, intrinsics, *, native_hw=None):
    """Read aligned rasters. Intrinsics use unpadded, normalized frame coordinates."""
    with Image.open(rgb_path) as image:
        if native_hw is not None and image.size != tuple(reversed(native_hw)):
            raise ValueError(
                f"Image dimensions differ from the training row: {rgb_path}"
            )
        rgb = (
            torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1).float()
            / 255
        )
    if Path(depth_path).suffix.lower() == ".npy":
        depth = np.load(depth_path, allow_pickle=False)
    elif Path(depth_path).suffix.lower() == ".png":
        with Image.open(depth_path) as image:
            depth = np.array(image)
    else:
        raise ValueError("Depth must be a single-channel .npy or .png file")
    if depth.shape != tuple(rgb.shape[-2:]) or depth.dtype.kind not in "uif":
        raise ValueError("Depth must be numeric and aligned to the native RGB raster")
    k = torch.as_tensor(intrinsics, dtype=torch.float32)
    if k.shape != (4,) or not torch.isfinite(k).all() or (k[:2] <= 0).any():
        raise ValueError(
            "Provide finite normalized fx fy cx cy with positive focal lengths"
        )
    if depth_unit not in ("m", "mm"):
        raise ValueError("Specify the depth unit as m or mm")
    metres = torch.from_numpy(depth.astype(np.float32)) / (
        1000 if depth_unit == "mm" else 1
    )
    valid = torch.isfinite(metres) & (metres > 0) & (metres < 65)
    geometry = encoder_geometry(rgb.shape[-2:])
    encoder_rgb = resize_encoder_rgb(rgb, geometry)
    hw = raster_hw(rgb.shape[-2:], 256)
    if hw != tuple(rgb.shape[-2:]):
        rgb = F.interpolate(
            rgb[None], size=hw, mode="bilinear", align_corners=False, antialias=True
        )[0]
    rgb = rgb.clamp(0, 1).mul(255).round().div(255)
    log_depth, valid = masked_resize(torch.where(valid, metres, 1).log(), valid, hw)
    t0_input = torch.stack(
        (
            torch.where(valid, log_depth.half().float(), 0),
            valid.float(),
            *ray_map(k, hw),
        )
    )
    return encoder_rgb, {
        "geometry": geometry,
        "rgb": rgb,
        "intrinsics": k,
        "t0_input": t0_input,
    }


def place_for_inference(model, device, cpu_offload):
    if cpu_offload:
        from accelerate import cpu_offload as offload

        offload(model, execution_device=torch.device(device))
    else:
        model.to(device)
    return model


class ObservationEncoder:
    def __init__(self, model_root, device, *, cpu_offload=False):
        from diffusers import AutoencoderKLWan
        from transformers import AutoTokenizer, UMT5EncoderModel

        from .checkpoints import validate_encoders

        root = Path(model_root)
        validate_encoders(root)
        self.device = device
        self.vae = (
            AutoencoderKLWan.from_pretrained(
                root / "vae", torch_dtype=torch.float32, local_files_only=True
            )
            .eval()
            .requires_grad_(False)
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            root / "tokenizer", local_files_only=True
        )
        self.text_encoder = (
            UMT5EncoderModel.from_pretrained(
                root / "text_encoder", torch_dtype=torch.bfloat16, local_files_only=True
            )
            .eval()
            .requires_grad_(False)
        )

        place_for_inference(self.vae, device, cpu_offload)
        place_for_inference(self.text_encoder, device, cpu_offload)

    @torch.no_grad()
    def encode_rgb(self, encoder_rgb):
        pixels = encoder_rgb.permute(1, 2, 0).contiguous().permute(2, 0, 1)
        frame = (
            pixels[None, :, None].to(device=self.device, dtype=torch.float32) / 127.5
            - 1
        )
        frame = F.pad(frame, (0, -frame.shape[-1] % 32, 0, -frame.shape[-2] % 32))
        mean = torch.tensor(self.vae.config.latents_mean, device=self.device).view(
            1, 48, 1, 1, 1
        )
        std = torch.tensor(self.vae.config.latents_std, device=self.device).view(
            1, 48, 1, 1, 1
        )
        latent = (self.vae.encode(frame).latent_dist.mode().float() - mean) / std
        return latent[0, :, 0].to(torch.bfloat16).contiguous()

    @torch.no_grad()
    def encode_text(self, instructions):
        tokens = self.tokenizer(
            [clean_prompt(instruction) for instruction in instructions],
            padding="max_length",
            max_length=64,
            truncation=True,
            add_special_tokens=True,
            return_tensors="pt",
        ).to(self.device)
        attention = tokens.attention_mask.bool()
        text = self.text_encoder(**tokens).last_hidden_state.masked_fill(
            ~attention[..., None], 0
        )
        return text, attention

    def encode(self, encoder_rgb, instruction):
        latent = self.encode_rgb(encoder_rgb)
        text, attention = self.encode_text([instruction])
        return dict(latent=latent, text=text[0], attention=attention[0])
