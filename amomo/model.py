"""One-pass, camera-frame affordance motion prediction."""

import torch
from torch import nn

from .backbone import add_adapters, read_features, sample_future_noise
from .decoder import TrajectoryHead


class AMoMo(nn.Module):
    def __init__(self, transformer):
        super().__init__()
        self.head = TrajectoryHead()
        self.transformer = transformer
        add_adapters(transformer)
        self.transformer.eval()

    def train(self, mode=True):
        super().train(mode)
        self.transformer.eval()
        return self

    def forward(self, data):
        latent = data["latent"]
        noise = data.get("future_noise")
        if noise is None:
            noise = sample_future_noise(latent)
        video = torch.stack((latent, noise), dim=2)
        observed, maps = read_features(
            self.transformer, video, data["text"], data["attention"]
        )
        return self.head(data, observed, maps)
