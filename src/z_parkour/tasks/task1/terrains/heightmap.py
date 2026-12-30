"""GPU tables of terrain height, ray hits, and step edges in world coordinates."""

from __future__ import annotations

import math

import torch
import trimesh
import warp as wp
from torch.nn import functional as F

from isaaclab.utils.warp import convert_to_warp_mesh


@wp.kernel
def _rasterize(
    mesh: wp.uint64,
    origin: wp.vec3,
    resolution: float,
    ray_length: float,
    height: wp.array2d(dtype=float),
    valid: wp.array2d(dtype=bool),
):
    i, j = wp.tid()
    start = origin + wp.vec3(float(i) * resolution, float(j) * resolution, 0.0)
    hit = wp.mesh_query_ray(mesh, start, wp.vec3(0.0, 0.0, -1.0), ray_length)
    valid[i, j] = hit.result
    if hit.result:
        height[i, j] = start[2] - hit.t


class TerrainHeightMap:
    """A shared map indexed by world X then Y. Heights are in meters."""

    def __init__(
        self,
        height: torch.Tensor,
        valid: torch.Tensor,
        edge: torch.Tensor,
        origin_xy: tuple[float, float],
        resolution: float,
    ):
        self.height = height
        self.valid = valid
        self.edge = edge
        self.origin_xy = origin_xy
        self.resolution = resolution
        self._origin = height.new_tensor(origin_xy)
        self._last_index = height.new_tensor((height.shape[0] - 1, height.shape[1] - 1))

    @classmethod
    def from_mesh(
        cls,
        mesh: trimesh.Trimesh,
        device: str,
        tile_size: tuple[float, float],
        tile_count: tuple[int, int],
        resolution: float = 0.04,
        edge_height_threshold: float = 0.03,
    ) -> TerrainHeightMap:
        """Rasterize the imported mesh once and derive an edge mask from its height samples."""
        if not math.isfinite(resolution) or resolution <= 0.0:
            raise ValueError("Height map resolution must be finite and positive.")

        lo, hi = mesh.bounds
        shape = tuple(math.ceil(round((hi[axis] - lo[axis]) / resolution, 9)) + 1 for axis in (0, 1))
        warp_mesh = convert_to_warp_mesh(mesh.vertices, mesh.faces, device=device)
        heights = wp.zeros(shape, dtype=float, device=device)
        hits = wp.zeros(shape, dtype=bool, device=device)
        wp.launch(
            _rasterize,
            dim=shape,
            inputs=[
                warp_mesh.id,
                wp.vec3(float(lo[0]), float(lo[1]), float(hi[2]) + 1.0),
                resolution,
                float(hi[2] - lo[2]) + 2.0,
            ],
            outputs=[heights, hits],
            device=device,
        )
        wp.synchronize_device(device)

        height = wp.to_torch(heights)
        valid = wp.to_torch(hits)
        origin_xy = (float(lo[0]), float(lo[1]))

        radius = max(1, round(0.04 / resolution))
        window = 2 * radius + 1
        highest = F.max_pool2d(height.masked_fill(~valid, -torch.inf)[None, None], window, stride=1, padding=radius)[
            0, 0
        ]
        lowest = -F.max_pool2d((-height).masked_fill(~valid, -torch.inf)[None, None], window, stride=1, padding=radius)[
            0, 0
        ]
        edge = valid & (highest - lowest > edge_height_threshold)

        # Isaac Lab centers the tile grid at world XY zero. Discard cells whose
        # comparison window touches a shared tile boundary or the outer border.
        interior = []
        margin = radius * resolution + 1e-5
        for axis, (size, count) in enumerate(zip(tile_size, tile_count, strict=True)):
            grid_span = size * count
            position = torch.arange(shape[axis], device=height.device) * resolution + (origin_xy[axis] + grid_span / 2)
            within_tile = position.remainder(size)
            interior.append(
                (position >= 0) & (position < grid_span) & (within_tile > margin) & (within_tile < size - margin)
            )
        edge &= interior[0][:, None] & interior[1][None, :]
        return cls(height, valid, edge, origin_xy, resolution)

    def query(self, xy_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return bilinear height and validity for world XY points."""
        i, j, weights, inside = self._bilinear_coordinates(xy_w)
        height = (self._corners(self.height, i, j) * weights).sum(dim=-1)
        valid = inside & (self._corners(self.valid, i, j) | (weights == 0)).all(dim=-1)
        return torch.where(valid, height, 0.0), valid

    def query_nearest(self, xy_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the nearest height sample without interpolating across step risers."""
        xy, inside = self._grid_coordinates(xy_w)
        i, j = xy.round().long().unbind(dim=-1)
        valid = inside & self.valid[i, j]
        return torch.where(valid, self.height[i, j], 0.0), valid

    def query_edge(self, xy_w: torch.Tensor) -> torch.Tensor:
        """Return an interpolated edge score in [0, 1] for world XY points."""
        i, j, weights, inside = self._bilinear_coordinates(xy_w)
        edge = (self._corners(self.edge, i, j) * weights).sum(dim=-1)
        return torch.where(inside, edge, 0.0)

    def _grid_coordinates(self, xy_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xy = (xy_w - self._origin) / self.resolution
        # Permit float32 rounding at the sampled boundary before clamping to valid indices.
        inside = ((xy >= -1e-4) & (xy <= self._last_index + 1e-4)).all(dim=-1)
        xy = torch.where(inside.unsqueeze(-1), xy, 0.0)
        return torch.minimum(xy.clamp_min(0.0), self._last_index), inside

    def _bilinear_coordinates(self, xy_w: torch.Tensor) -> tuple[torch.Tensor, ...]:
        xy, inside = self._grid_coordinates(xy_w)
        base = torch.minimum(xy.floor(), self._last_index - 1)
        i, j = base.long().unbind(dim=-1)
        u, v = (xy - base).unbind(dim=-1)
        weights = torch.stack(((1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v), dim=-1)
        return i, j, weights, inside

    @staticmethod
    def _corners(grid: torch.Tensor, i: torch.Tensor, j: torch.Tensor) -> torch.Tensor:
        return torch.stack((grid[i, j], grid[i + 1, j], grid[i, j + 1], grid[i + 1, j + 1]), dim=-1)
