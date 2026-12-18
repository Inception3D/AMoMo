"""Pixel-aligned heatmap and geometry decoders."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from .contact import ContactPrompt, contact_condition


def _conv(in_channels, out_channels, *, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1),
        nn.GroupNorm(8, out_channels),
        nn.GELU(),
    )


class SpatialResidual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            _conv(channels, channels),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(8, channels),
        )

    def forward(self, value):
        return F.gelu(value + self.layers(value))


def _bilinear_weights(
    source_cells,
    target_cells,
    *,
    source_content,
    source_stride,
    target_content,
    target_stride,
    device,
    dtype,
):
    position = (
        torch.arange(target_cells, device=device).float() + 0.5
    ) * target_stride * source_content / target_content / source_stride - 0.5
    low = position.floor().long()
    fraction = position - low
    return (
        F.one_hot(low.clamp(0, source_cells - 1), source_cells)
        * (1 - fraction[:, None])
        + F.one_hot((low + 1).clamp(0, source_cells - 1), source_cells)
        * fraction[:, None]
    ).to(dtype)


def align_field(
    value,
    *,
    source_content_hw,
    source_stride,
    target_grid_hw,
    target_content_hw,
    target_stride,
):
    """Match unpadded image coordinates. Separable matmul avoids CUDA scatter."""
    if (
        tuple(source_content_hw) == tuple(target_content_hw)
        and source_stride == target_stride
        and tuple(target_grid_hw) == tuple(value.shape[-2:])
    ):
        return value
    weights = [
        _bilinear_weights(
            value.shape[-2 + axis],
            target_grid_hw[axis],
            source_content=source_content_hw[axis],
            source_stride=source_stride,
            target_content=target_content_hw[axis],
            target_stride=target_stride,
            device=value.device,
            dtype=value.dtype,
        )
        for axis in (0, 1)
    ]
    return (weights[0] @ value) @ weights[1].transpose(0, 1)


def concatenate_readouts(observed, maps, grid):
    batch, layers, spatial, channels = observed.shape
    if layers != 3 or maps.shape != (batch, 3, spatial) or spatial != math.prod(grid):
        raise ValueError("Expected three aligned observed features and attention maps")
    features = observed.permute(0, 1, 3, 2).flatten(1, 2).float()
    return torch.cat((features, maps.float()), 1).reshape(
        batch, 3 * channels + 3, *grid
    )


class SpatialDecoder(nn.Module):
    def __init__(self, channels, feature_dim=3072):
        super().__init__()
        # Preserve the original seed-42 head initialization, including RNG draws
        # made by discarded projections before the active layers were created.
        for _ in range(4):
            nn.Linear(feature_dim, 256)
        self.coarse = SpatialResidual(256)
        self.vae_skip = nn.Conv2d(48, 192, 1)
        self.rgb2 = _conv(3, 32, stride=2)
        self.rgb4 = _conv(32, 64, stride=2)
        self.rgb8 = _conv(64, 128, stride=2)
        self.upsample_projections = nn.ModuleList(
            nn.Conv2d(a, b, 1) for a, b in ((256, 192), (192, 128), (128, 64), (64, 32))
        )
        self.refinements = nn.ModuleList(SpatialResidual(n) for n in (192, 128, 64, 32))
        nn.Conv2d(32, 1, 1)
        nn.Linear(256, 1, bias=False)
        nn.Conv2d(5, 256, 1, bias=False)
        self.coarse = nn.Sequential(nn.Conv2d(3 * feature_dim + 3, 256, 1), self.coarse)
        self.output = nn.Conv2d(32, channels, 1)
        with torch.random.fork_rng(devices=[]):
            self.wan16 = nn.Conv2d(256, 192, 1)
            self.wan8 = nn.Conv2d(256, 128, 1)
            self.vae4 = nn.Conv2d(48, 64, 1)
        self.depth_in = nn.Sequential(
            nn.Conv2d(4, 32, 3, stride=2, padding=1), nn.GELU(), nn.Conv2d(32, 32, 1)
        )
        for projection in (self.wan16, self.wan8, self.vae4, self.depth_in[-1]):
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)
        with torch.random.fork_rng(devices=[]):
            self.contact_prompt = ContactPrompt()

    def forward(self, data, features, contact):
        rgb = data["rgb"]
        height, width = rgb.shape[-2:]
        grid = (math.ceil(height / 32), math.ceil(width / 32))

        def align(field, stride, target):
            return align_field(
                field,
                source_content_hw=data["geometry"]["content_hw"],
                source_stride=stride,
                target_grid_hw=tuple(n * 32 // target for n in grid),
                target_content_hw=(height, width),
                target_stride=target,
            )

        semantic8 = self.coarse[0](align(features, 32, 8))
        latent4 = align(data["latent"].float(), 16, 4)
        uv, present = contact
        coarse = self.contact_prompt(
            F.avg_pool2d(semantic8, 4),
            uv,
            present,
            frame_hw=(height, width),
            coarse=True,
        )
        value = self.coarse[1](coarse)
        padding = (0, -width % 32, 0, -height % 32)
        fine = self.rgb2(F.pad(rgb.float() * 2 - 1, padding))
        fine = self.contact_prompt(
            fine, uv, present, frame_hw=(height, width), coarse=False
        )
        fine = fine + self.depth_in(F.pad(data["t0_input"].float(), padding)).to(
            fine.dtype
        )
        rgb4 = self.rgb4(fine)
        rgb8 = self.rgb8(rgb4)
        skips = (
            self.vae_skip(F.avg_pool2d(latent4, 4))
            + self.wan16(F.avg_pool2d(semantic8, 2)),
            rgb8 + self.wan8(semantic8),
            rgb4 + self.vae4(latent4),
            None,
        )
        for projection, refine, skip in zip(
            self.upsample_projections, self.refinements, skips, strict=True
        ):
            value = projection(
                F.interpolate(
                    value, scale_factor=2, mode="bilinear", align_corners=False
                )
            )
            value = refine(value if skip is None else value + skip)
        logits = F.interpolate(
            self.output(value),
            size=tuple(n * 32 for n in grid),
            mode="bilinear",
            align_corners=False,
        )
        return logits[:, :, :height, :width].float().contiguous()


class TrajectoryHead(nn.Module):
    def __init__(self, feature_dim=3072):
        super().__init__()
        self.decoder = SpatialDecoder(16, feature_dim)
        self.geometry = SpatialDecoder(48, feature_dim)
        nn.init.zeros_(self.geometry.output.weight)
        nn.init.zeros_(self.geometry.output.bias)

    def forward(self, data, observed, maps):
        features = concatenate_readouts(observed, maps, data["geometry"]["grid_hw"])
        contact = contact_condition(data)
        heat = self.decoder(data, features, contact)
        geometry = self.geometry(data, features, contact)
        return heat, geometry[:, :16], geometry[:, 16:].unflatten(1, (16, 2))
