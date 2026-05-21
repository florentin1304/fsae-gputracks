"""Cone observation categories (mirrors C++ ConeObsCategory)."""

from __future__ import annotations

import torch

NUM_CONE_CATEGORIES = 4

CONE_CATEGORY_UNKNOWN = 0
CONE_CATEGORY_LEFT = 1
CONE_CATEGORY_RIGHT = 2
CONE_CATEGORY_ORANGE = 3


def one_hot_cone_categories(fc: torch.Tensor) -> torch.Tensor:
    """Expand ``[..., 4]`` front-cone obs to ``[..., 7]`` (geom + one-hot category).

    Input layout per cone: ``[forward, lateral, dist, category]``.
    One-hot order: unknown, left, right, orange.
    """
    geom = fc[..., :3]
    cat = fc[..., 3].long().clamp(0, NUM_CONE_CATEGORIES - 1)
    oh = torch.nn.functional.one_hot(cat, num_classes=NUM_CONE_CATEGORIES).float()
    return torch.cat([geom, oh], dim=-1)
