"""Keep the generated world-space terrain mesh available for reward queries."""

from isaaclab.terrains import TerrainGenerator, TerrainImporter
from isaaclab.utils.warp import convert_to_warp_mesh

from .heightmap import TerrainHeightMap
from .terrains import HfSquareGapTerrainCfg


class ParkourTerrainGenerator(TerrainGenerator):
    """Record which generated tiles contain square gaps and their rim heights."""

    def __init__(self, cfg, device="cpu"):
        self._gap_cells: list[tuple[int, int]] = []
        super().__init__(cfg, device)
        width, length = self.cfg.size
        gap_tiles = []
        for row, col in self._gap_cells:
            x = (row - self.cfg.num_rows / 2) * width
            y = (col - self.cfg.num_cols / 2) * length
            rim_z = float(self.terrain_origins[row, col, 2])
            gap_tiles.append((x, x + width, y, y + length, rim_z))
        self.terrain_mesh.metadata["square_gap_tiles"] = tuple(gap_tiles)

    def _add_sub_terrain(self, mesh, origin, row, col, sub_terrain_cfg):
        super()._add_sub_terrain(mesh, origin, row, col, sub_terrain_cfg)
        if isinstance(sub_terrain_cfg, HfSquareGapTerrainCfg):
            self._gap_cells.append((row, col))


class ParkourTerrainImporter(TerrainImporter):
    """Provide cached Warp geometry for reward and local-elevation queries."""

    def import_mesh(self, name, mesh):
        super().import_mesh(name, mesh)
        if name == "terrain":
            self.support_mesh = convert_to_warp_mesh(mesh.vertices, mesh.faces, device=self.device)
            self._terrain_bounds = tuple(tuple(float(value) for value in corner) for corner in mesh.bounds)
            self._gap_tiles = mesh.metadata.get("square_gap_tiles", ())
            self._height_maps: dict[float, TerrainHeightMap] = {}

    def get_height_map(self, resolution: float = 0.04) -> TerrainHeightMap:
        """Share one height map per requested raster resolution."""
        if resolution not in self._height_maps:
            self._height_maps[resolution] = TerrainHeightMap.from_mesh(
                self.support_mesh, self._terrain_bounds, resolution, gap_tiles=self._gap_tiles
            )
        return self._height_maps[resolution]
