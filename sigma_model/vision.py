from __future__ import annotations

import torch
from torch import nn


class VisionEncoder(nn.Module):
    """Trainable patch encoder for RGB images; learns visual features from scratch."""
    def __init__(self, width: int, image_size: int = 224, patch_size: int = 16):
        super().__init__()
        if image_size % patch_size:
            raise ValueError("image_size must be divisible by patch_size")
        self.image_size = image_size
        self.patch_size = patch_size
        self.grid_size = image_size // patch_size
        self.patch_count = self.grid_size * self.grid_size
        self.patch_projection = nn.Conv2d(
            3, width, kernel_size=patch_size, stride=patch_size, bias=True
        )
        self.position_embedding = nn.Parameter(torch.zeros(1, self.patch_count, width))
        nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        if pixels.ndim != 4 or pixels.shape[1] != 3:
            raise ValueError("Vision input must have shape [batch, 3, height, width]")
        if pixels.shape[-2:] != (self.image_size, self.image_size):
            pixels = torch.nn.functional.interpolate(
                pixels, size=(self.image_size, self.image_size),
                mode="bilinear", align_corners=False,
            )
        patches = self.patch_projection(pixels).flatten(2).transpose(1, 2)
        return patches + self.position_embedding
