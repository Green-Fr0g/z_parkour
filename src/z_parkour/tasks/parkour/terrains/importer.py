"""Keep the generated world-space terrain mesh available for reward queries."""

from isaaclab.terrains import TerrainImporter
from isaaclab.utils.warp import convert_to_warp_mesh

from .heightmap import TerrainHeightMap


class ParkourTerrainImporter(TerrainImporter):
    """Provide cached Warp geometry for reward and local-elevation queries."""

    def import_mesh(self, name, mesh):
        super().import_mesh(name, mesh)
        if name == "terrain":
            self.support_mesh = convert_to_warp_mesh(mesh.vertices, mesh.faces, device=self.device)
            self._terrain_bounds = tuple(tuple(float(value) for value in corner) for corner in mesh.bounds)
            self._height_maps: dict[float, TerrainHeightMap] = {}

    def get_height_map(self, resolution: float = 0.04) -> TerrainHeightMap:
        """Share one height map per requested raster resolution."""
        if resolution not in self._height_maps:
            self._height_maps[resolution] = TerrainHeightMap.from_mesh(
                self.support_mesh, self._terrain_bounds, resolution
            )
        return self._height_maps[resolution]
