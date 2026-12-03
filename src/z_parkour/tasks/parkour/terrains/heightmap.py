"""World-space terrain heights and differentiable local patches."""

import math

import torch
import warp as wp

from isaaclab.utils.math import quat_apply, yaw_quat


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

    def __init__(self, heights: torch.Tensor, valid: torch.Tensor, origin_xy: tuple[float, float], resolution: float):
        self.heights = heights
        self.valid = valid
        self.origin_xy = origin_xy
        self.resolution = resolution
        self._origin = heights.new_tensor(origin_xy)
        offsets = torch.arange(-10, 11, device=heights.device, dtype=heights.dtype) * 0.1
        x, y = torch.meshgrid(offsets, offsets, indexing="ij")
        self._patch_grid = torch.stack((x, y, torch.zeros_like(x)), dim=-1)

    @classmethod
    def from_mesh(cls, mesh: wp.Mesh, bounds: tuple, resolution: float = 0.04) -> "TerrainHeightMap":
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
        return cls(wp.to_torch(heights), wp.to_torch(hits), (lo[0], lo[1]), resolution)

    def query(self, xy_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Bilinear height and validity for world XY points."""
        xy = (xy_w - self._origin) / self.resolution
        nx, ny = self.heights.shape
        x, y = xy.unbind(dim=-1)
        inside = (x >= 0) & (x <= nx - 1) & (y >= 0) & (y <= ny - 1)
        x, y = x.clamp(0, nx - 1), y.clamp(0, ny - 1)
        i = x.floor().long().clamp(max=nx - 2)
        j = y.floor().long().clamp(max=ny - 2)
        u, v = x - i, y - j
        height = torch.lerp(
            torch.lerp(self.heights[i, j], self.heights[i + 1, j], u),
            torch.lerp(self.heights[i, j + 1], self.heights[i + 1, j + 1], u),
            v,
        )
        valid = (
            inside
            & (self.valid[i, j] | ((1 - u) * (1 - v) == 0))
            & (self.valid[i + 1, j] | (u * (1 - v) == 0))
            & (self.valid[i, j + 1] | ((1 - u) * v == 0))
            & (self.valid[i + 1, j + 1] | (u * v == 0))
        )
        return height, valid

    def local_patch(self, root_pos_w: torch.Tensor, root_quat_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return a heading-aligned 21 × 21 patch of terrain height minus root height, in meters."""
        heading = yaw_quat(root_quat_w)[..., None, None, :]
        xy = root_pos_w[..., None, None, :2] + quat_apply(heading, self._patch_grid)[..., :2]
        height, valid = self.query(xy)
        return height - root_pos_w[..., None, None, 2], valid
