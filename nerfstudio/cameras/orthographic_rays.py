"""
Orthographic RayBundle with optional ground alignment.
"""
from __future__ import annotations

import math
import torch
from torch import Tensor
from nerfstudio.cameras.rays import RayBundle

class OrthographicRayBundle:
    """
    An orthographic ray bundle with rays starting at different origins and parallel to each other.
    """
    def __init__(self, c2w: Tensor):
        self.__rotation: Tensor = c2w[:3, :3]
        self.__translation : Tensor = c2w[:3, 3]
        self.__device = c2w.device
        self.__dtype = c2w.dtype

    def get_rays(self,
                 height: int,
                 width: int,
                 ground_alignment: Tensor | None,
                 scene_normal: Tensor | None,
                 spacing: float = 1.0,
                 camera_index: int = 0) -> RayBundle:

        x = (torch.arange(width, device=self.__device, dtype=self.__dtype) - (width - 1) * 0.5) * spacing
        y = ((height - 1) * 0.5 - torch.arange(height, device=self.__device, dtype=self.__dtype)) * spacing
        rows, cols = torch.meshgrid(y, x, indexing="ij")
        grid = torch.stack((cols, rows, torch.zeros_like(cols)), dim=-1)

        origins = grid @ ground_alignment + self.__translation
        direction = scene_normal / torch.linalg.vector_norm(scene_normal)
        directions = direction.expand(height, width, 3)
        camera_indices = torch.full((height, width, 1), camera_index, device=self.__device, dtype=torch.long)

        return RayBundle(
            origins=origins,
            directions=directions,
            pixel_area=torch.zeros((height, width, 1), device=self.__device, dtype=self.__dtype),
            camera_indices=camera_indices,
            metadata={"directions_norm": torch.ones((height, width, 1), device=self.__device, dtype=self.__dtype)}
        )
