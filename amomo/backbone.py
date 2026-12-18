"""Wan attention adapters and future-to-observed readouts."""

import functools
import hashlib
import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint


def wan_rope(value, rotary):
    """Native interleaved Wan RoPE after head splitting, retaining native dtype."""
    even, odd = value.unflatten(-1, (-1, 2)).unbind(-1)
    cosine, sine = rotary[0][..., 0::2], rotary[1][..., 1::2]
    return (
        torch.stack((even * cosine - odd * sine, even * sine + odd * cosine), -1)
        .flatten(-2)
        .to(value.dtype)
    )


class LoraLinear(nn.Module):
    def __init__(self, base, *, rank, alpha):
        super().__init__()
        if not isinstance(base, nn.Linear) or rank < 1 or alpha <= 0:
            raise ValueError("LoRA requires a native linear and positive rank/alpha")
        self.base = base.requires_grad_(False)
        self.scale = alpha / rank
        a = torch.empty(rank, base.in_features, device=base.weight.device)
        self.lora_a = nn.Parameter(nn.init.kaiming_uniform_(a, a=math.sqrt(5)))
        self.lora_b = nn.Parameter(
            torch.zeros(base.out_features, rank, device=base.weight.device)
        )

    def forward(self, value):
        native = self.base(value)
        with torch.autocast(value.device.type, enabled=False):
            delta = F.linear(F.linear(value.float(), self.lora_a), self.lora_b)
        return native + (delta * self.scale).to(native.dtype)


def block_with_source(hidden, context, modulation, rotary, *, block, grid_hw):
    """Install hooks within the checkpoint function, including recomputation."""
    captured = {}
    attention = block.attn1
    hooks = [
        attention.norm_q.register_forward_hook(
            lambda module, args, value: captured.update(query=value)
        ),
        attention.norm_k.register_forward_hook(
            lambda module, args, value: captured.update(key=value)
        ),
    ]
    try:
        output = block(hidden, context, modulation, rotary)
    finally:
        for hook in hooks:
            hook.remove()
    query, key = [
        wan_rope(captured[name].unflatten(-1, (attention.heads, -1)), rotary).transpose(
            1, 2
        )
        for name in ("query", "key")
    ]
    return output, source_mass(query, key, grid_hw=grid_hw)


def add_adapters(transformer):
    transformer.requires_grad_(False)
    for block in transformer.blocks:
        for name in ("attn1", "attn2"):
            attention = getattr(block, name)
            if (
                attention.fused_projections
                or getattr(attention, "add_k_proj", None) is not None
            ):
                raise ValueError("Expected separate Wan Q/K/V projections")
            for projection in ("to_q", "to_k", "to_v", "to_out.0"):
                parent, key = (
                    (attention.to_out, "0")
                    if projection == "to_out.0"
                    else (attention, projection)
                )
                adapter = LoraLinear(
                    getattr(parent, key),
                    rank=32,
                    alpha=32,
                )
                setattr(parent, key, adapter)


def sample_future_noise(latent, *, seed=None, sample_id=None):
    if seed is None:
        return torch.randn_like(latent, dtype=torch.float32).to(latent.dtype)
    if sample_id is not None:
        key = hashlib.sha256(
            f"amomo.future_noise/v1\0{seed}\0{sample_id}".encode()
        ).digest()[:8]
        seed = int.from_bytes(key, "big") % (2**63)
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randn(
        latent.shape, generator=generator, dtype=torch.float32, device="cpu"
    ).to(device=latent.device, dtype=latent.dtype)


def source_mass(query, key, *, grid_hw, query_chunk=256):
    """Sum incoming future-query probabilities on each observed key, in native training scale."""
    batch, heads, length, dim = query.shape
    spatial = math.prod(grid_hw)
    if length != 2 * spatial or key.shape != query.shape:
        raise ValueError("Expected observed and future planes on the same grid")
    source = query.new_zeros((batch, spatial), dtype=torch.float32)
    with torch.autocast(query.device.type, enabled=False):
        keys = key.float().transpose(-1, -2)
        for start in range(spatial, length, query_chunk):
            scores = (
                query[:, :, start : start + query_chunk].float() @ keys / math.sqrt(dim)
            )
            source = source + scores.softmax(-1)[..., :spatial].sum((1, 2))
    return source * spatial / (spatial * heads)


def read_features(transformer, video, text, attention, *, taps=(10, 20, 30)):
    """Post-block observed features and incoming future attention at the three readouts."""
    batch, _, _, height, width = video.shape
    grid = (height // 2, width // 2)
    spatial = math.prod(grid)
    with torch.autocast(video.device.type, enabled=False):
        timesteps = torch.full((batch, 2 * spatial), 1000.0, device=video.device)
        timesteps[:, :spatial] = 0
        rotary = transformer.rope(video)
        hidden = transformer.patch_embedding(video).flatten(2).transpose(1, 2)
        _, modulation, context, _ = transformer.condition_embedder(
            timesteps.flatten(),
            text.masked_fill(~attention[..., None], 0).to(video.dtype),
            None,
            timestep_seq_len=2 * spatial,
        )
        modulation = modulation.unflatten(2, (6, -1))
        observed, maps = [], []
        for index, block in enumerate(transformer.blocks, 1):
            function = (
                functools.partial(block_with_source, block=block, grid_hw=grid)
                if index in taps
                else block
            )
            args = (hidden, context, modulation, rotary)
            result = (
                checkpoint(function, *args, use_reentrant=False)
                if torch.is_grad_enabled()
                else function(*args)
            )
            if index in taps:
                hidden, mass = result
                maps.append(mass)
                observed.append(hidden[:, :spatial])
            else:
                hidden = result
    return torch.stack(observed, 1).contiguous(), torch.stack(maps, 1)
