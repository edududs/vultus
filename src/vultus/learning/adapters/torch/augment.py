"""Batch augmentation on the training device, driven by one seeded generator (no torchvision)."""

import math

import torch
import torch.nn.functional as fn

FLIP = 0.5
ROTATION_DEGREES = 15.0
SCALE = (0.9, 1.1)
SHIFT = 0.08
"""Largest shift, as a fraction of the image side."""
BRIGHTNESS = 0.2
CONTRAST = 0.2
ERASE = 0.25
ERASE_AREA = (0.02, 0.15)


def _uniform(
    count: int, low: float, high: float, generator: torch.Generator, like: torch.Tensor
) -> torch.Tensor:
    return low + (high - low) * torch.rand(count, generator=generator, device=like.device, dtype=like.dtype)


def augment(faces: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Randomly flip, rotate/scale/shift, re-light and partly erase `(N, 1, H, W)` faces in `[0, 1]`."""
    count, _, height, width = faces.shape
    flipped = torch.rand(count, generator=generator, device=faces.device) < FLIP
    faces = torch.where(flipped[:, None, None, None], faces.flip(-1), faces)

    angle = _uniform(count, -ROTATION_DEGREES, ROTATION_DEGREES, generator, faces) * (math.pi / 180)
    scale = _uniform(count, *SCALE, generator, faces)
    shift = _uniform(2 * count, -2 * SHIFT, 2 * SHIFT, generator, faces).view(count, 2)  # grid spans [-1, 1]
    cos, sin = torch.cos(angle) / scale, torch.sin(angle) / scale
    theta = torch.stack(
        [torch.stack([cos, -sin, shift[:, 0]], 1), torch.stack([sin, cos, shift[:, 1]], 1)], 1
    )
    grid = fn.affine_grid(theta, list(faces.shape), align_corners=False)
    faces = fn.grid_sample(faces, grid, mode="bilinear", padding_mode="border", align_corners=False)

    mean = faces.mean(dim=(1, 2, 3), keepdim=True)
    contrast = _uniform(count, 1 - CONTRAST, 1 + CONTRAST, generator, faces).view(count, 1, 1, 1)
    brightness = _uniform(count, 1 - BRIGHTNESS, 1 + BRIGHTNESS, generator, faces).view(count, 1, 1, 1)
    faces = (((faces - mean) * contrast + mean) * brightness).clamp(0.0, 1.0)

    area = _uniform(count, *ERASE_AREA, generator, faces) * (height * width)
    aspect = torch.exp(_uniform(count, math.log(0.3), math.log(3.3), generator, faces))
    erase_h = torch.sqrt(area * aspect).clamp(1, height)
    erase_w = torch.sqrt(area / aspect).clamp(1, width)
    top = _uniform(count, 0, 1, generator, faces) * (height - erase_h)
    left = _uniform(count, 0, 1, generator, faces) * (width - erase_w)
    rows = torch.arange(height, device=faces.device, dtype=faces.dtype).view(1, height, 1)
    cols = torch.arange(width, device=faces.device, dtype=faces.dtype).view(1, 1, width)
    inside = (
        (rows >= top.view(-1, 1, 1))
        & (rows < (top + erase_h).view(-1, 1, 1))
        & (cols >= left.view(-1, 1, 1))
        & (cols < (left + erase_w).view(-1, 1, 1))
    )
    erased = inside & (torch.rand(count, generator=generator, device=faces.device) < ERASE).view(-1, 1, 1)
    noise = torch.rand(faces.shape, generator=generator, device=faces.device, dtype=faces.dtype)
    return torch.where(erased[:, None], noise, faces)
