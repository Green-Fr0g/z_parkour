"""Shared terrain height map with world-coordinate queries."""

import math
from collections.abc import Callable, Sequence

import torch
import warp as wp
from torch.nn import functional as F

from isaaclab.utils.math import quat_apply, yaw_quat


def hole_scan_offsets(reference: torch.Tensor) -> torch.Tensor:
    """Build the TGI 5 by 5 scan covering ±0.3 m around the root."""
    axis = torch.linspace(-0.3, 0.3, 5, device=reference.device, dtype=reference.dtype)
    xy = torch.cartesian_prod(axis, axis)
    return torch.cat((xy, torch.zeros_like(xy[:, :1])), dim=-1)


def nearby_terrain_clearance(
    root_pos: torch.Tensor,
    root_quat: torch.Tensor,
    offsets: torch.Tensor,
    height_query: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
) -> torch.Tensor:
    """Measure the root's vertical clearance above the highest valid scan sample."""
    heading = yaw_quat(root_quat).unsqueeze(-2)
    samples = root_pos.unsqueeze(-2) + quat_apply(heading, offsets)
    heights, valid = height_query(samples[..., :2])
    best = heights.detach().masked_fill(~valid, -torch.inf).argmax(dim=-1, keepdim=True)
    highest = heights.gather(-1, best).squeeze(-1)
    return torch.where(valid.any(dim=-1), root_pos[..., 2] - highest, torch.inf)


@wp.kernel
def _rasterize(
    mesh: wp.uint64,
    origin: wp.vec3,
    resolution: float,
    ray_length: float,
    heights: wp.array2d(dtype=float),
    hits: wp.array2d(dtype=bool),
):
    i, j = wp.tid()
    start = origin + wp.vec3(float(i) * resolution, float(j) * resolution, 0.0)
    query = wp.mesh_query_ray(mesh, start, wp.vec3(0.0, 0.0, -1.0), ray_length)
    hits[i, j] = query.result
    if query.result:
        heights[i, j] = start[2] - query.t


class TerrainHeightMap:
    """A shared array of elevations [m] indexed by world X and Y."""

    def __init__(
        self,
        heights: torch.Tensor,
        valid: torch.Tensor,
        origin_xy: tuple[float, float],
        resolution: float,
        *,
        gap_tiles: Sequence[tuple[float, float, float, float, float]] = (),
    ):
        self.heights = heights
        self.valid = valid
        self.origin_xy = origin_xy
        self.resolution = resolution
        self._origin = heights.new_tensor(origin_xy)
        self._hole_offsets = hole_scan_offsets(heights)
        self._support: torch.Tensor | None = None
        self._edge: torch.Tensor | None = None
        self._gap_floor: torch.Tensor | None = None
        self._hole_heights = heights
        if gap_tiles:
            self._mark_gap_floors(gap_tiles)

    def _mark_gap_floors(self, tiles: Sequence[tuple[float, float, float, float, float]]) -> None:
        """Mark surfaces over 10 cm below a square-gap tile's rim, as in TGI."""
        self._gap_floor = torch.zeros_like(self.valid)
        self._hole_heights = self.heights.clone()
        for x_min, x_max, y_min, y_max, rim_z in tiles:
            # The raster covers the world-space terrain, including the border outside the tiles.
            x0 = max(0, math.ceil((x_min - self.origin_xy[0]) / self.resolution - 1e-6))
            y0 = max(0, math.ceil((y_min - self.origin_xy[1]) / self.resolution - 1e-6))
            x1 = max(0, math.ceil((x_max - self.origin_xy[0]) / self.resolution - 1e-6))
            y1 = max(0, math.ceil((y_max - self.origin_xy[1]) / self.resolution - 1e-6))
            region = (slice(x0, x1), slice(y0, y1))
            height = self.heights[region]
            floor = self.valid[region] & (height < rim_z - 0.10)
            self._gap_floor[region] = floor
            self._hole_heights[region] = torch.where(floor, rim_z, height)

    def hole_clearance(self, root_pos: torch.Tensor, root_quat: torch.Tensor) -> torch.Tensor:
        """Return clearance above nearby terrain, using the rim height over a gap floor."""
        return nearby_terrain_clearance(
            root_pos, root_quat, self._hole_offsets, lambda xy: self._query(self._hole_heights, xy)
        )

    @classmethod
    def from_mesh(
        cls,
        mesh: wp.Mesh,
        bounds: tuple,
        resolution: float = 0.04,
        *,
        gap_tiles: Sequence[tuple[float, float, float, float, float]] = (),
    ) -> "TerrainHeightMap":
        """Trace downward through the supplied terrain bounds once."""
        if not math.isfinite(resolution) or resolution <= 0.0:
            raise ValueError("Height map resolution must be finite and positive.")
        lo, hi = bounds
        shape = tuple(math.ceil((hi[axis] - lo[axis]) / resolution) + 1 for axis in (0, 1))
        heights = wp.full(shape, float(lo[2]), dtype=float, device=mesh.device)
        hits = wp.zeros(shape, dtype=bool, device=mesh.device)
        wp.launch(
            _rasterize,
            dim=shape,
            inputs=[mesh.id, wp.vec3(lo[0], lo[1], hi[2] + 1.0), resolution, hi[2] - lo[2] + 2.0],
            outputs=[heights, hits],
            device=mesh.device,
        )
        wp.synchronize_device(mesh.device)
        return cls(wp.to_torch(heights), wp.to_torch(hits), (lo[0], lo[1]), resolution, gap_tiles=gap_tiles)

    def query(self, xy_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Bilinear height and validity for world XY points."""
        return self._query(self.heights, xy_w)

    def _query(self, grid: torch.Tensor, xy_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        i, j, u, v, inside = self._bilinear_coordinates(xy_w)
        height = self._interpolate(grid, i, j, u, v)
        valid = (
            inside
            & (self.valid[i, j] | ((1 - u) * (1 - v) == 0))
            & (self.valid[i + 1, j] | (u * (1 - v) == 0))
            & (self.valid[i, j + 1] | ((1 - u) * v == 0))
            & (self.valid[i + 1, j + 1] | (u * v == 0))
        )
        return height, valid

    def _bilinear_coordinates(self, xy_w: torch.Tensor) -> tuple[torch.Tensor, ...]:
        xy = (xy_w - self._origin) / self.resolution
        nx, ny = self.heights.shape
        x, y = xy.unbind(dim=-1)
        inside = (x >= 0) & (x <= nx - 1) & (y >= 0) & (y <= ny - 1)
        x, y = x.clamp(0, nx - 1), y.clamp(0, ny - 1)
        i = x.floor().long().clamp(max=nx - 2)
        j = y.floor().long().clamp(max=ny - 2)
        return i, j, x - i, y - j, inside

    @staticmethod
    def _interpolate(grid: torch.Tensor, i: torch.Tensor, j: torch.Tensor, u: torch.Tensor, v: torch.Tensor):
        return torch.lerp(
            torch.lerp(grid[i, j], grid[i + 1, j], u),
            torch.lerp(grid[i, j + 1], grid[i + 1, j + 1], u),
            v,
        )

    def query_nearest(self, xy_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return height and validity at the nearest grid cell without blending terrain edges."""
        x, y = ((xy_w - self._origin) / self.resolution).unbind(dim=-1)
        nx, ny = self.heights.shape
        inside = (x >= 0) & (x <= nx - 1) & (y >= 0) & (y <= ny - 1)
        i = x.round().long().clamp(0, nx - 1)
        j = y.round().long().clamp(0, ny - 1)
        return self.heights[i, j], inside & self.valid[i, j]

    @torch.no_grad()
    def _build_support_field(self) -> torch.Tensor:
        """Blur the TGI support mask so gradients point toward stable ground."""
        heights = self.heights.cpu()[None, None]
        valid = self.valid.cpu()[None, None]
        window = max(3, int(round(0.5 / self.resolution)) | 1)
        local_top = F.max_pool2d(heights.masked_fill(~valid, -torch.inf), window, stride=1, padding=window // 2)
        solid = valid & (heights > local_top - 0.25)
        if self._gap_floor is not None:
            solid &= ~self._gap_floor.cpu()[None, None]
        solid = solid.to(heights.dtype)
        sigma = 0.05
        radius = max(1, int(round(3 * sigma / self.resolution)))
        distance = torch.arange(-radius, radius + 1, dtype=heights.dtype) * self.resolution
        kernel = torch.exp(-0.5 * (distance / sigma).square())
        kernel = kernel / kernel.sum()
        support = F.conv2d(F.pad(solid, (0, 0, radius, radius), mode="replicate"), kernel.view(1, 1, -1, 1))
        support = F.conv2d(F.pad(support, (radius, radius, 0, 0), mode="replicate"), kernel.view(1, 1, 1, -1))
        return support[0, 0].clamp_(0.0, 1.0).to(self.heights.device)

    def query_support(self, xy_w: torch.Tensor) -> torch.Tensor:
        """Query the cached smooth support field with bilinear XY gradients."""
        if self._support is None:
            self._support = self._build_support_field()
        i, j, u, v, inside = self._bilinear_coordinates(xy_w)
        return torch.where(inside, self._interpolate(self._support, i, j, u, v), 0.0)

    @torch.no_grad()
    def _build_edge_field(self) -> torch.Tensor:
        """Flag terrain nodes with more than 3 cm of relief within a 4 cm neighborhood."""
        heights = self.heights.cpu()[None, None]
        valid = self.valid.cpu()[None, None]
        radius = max(1, int(round(0.04 / self.resolution)))
        window = 2 * radius + 1
        highest = F.max_pool2d(heights.masked_fill(~valid, -torch.inf), window, stride=1, padding=radius)
        lowest = -F.max_pool2d(-heights.masked_fill(~valid, torch.inf), window, stride=1, padding=radius)
        edge = valid & (highest - lowest > 0.03)
        return edge[0, 0].to(device=self.heights.device, dtype=self.heights.dtype)

    def query_edge(self, xy_w: torch.Tensor) -> torch.Tensor:
        """Query the cached edge field with bilinear interpolation."""
        if self._edge is None:
            self._edge = self._build_edge_field()
        i, j, u, v, inside = self._bilinear_coordinates(xy_w)
        return torch.where(inside, self._interpolate(self._edge, i, j, u, v), 0.0)
