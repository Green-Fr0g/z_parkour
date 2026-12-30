"""Import Task 1 geometry and cache terrain data shared across environments."""

from __future__ import annotations

import trimesh

from isaaclab.terrains import TerrainImporter, TerrainImporterCfg

from .heightmap import TerrainHeightMap


class Task1TerrainImporter(TerrainImporter):
    """Keep one elevation and edge map for the imported curriculum mesh."""

    def __init__(self, cfg: TerrainImporterCfg):
        self._height_map: TerrainHeightMap | None = None
        super().__init__(cfg)

    def import_mesh(self, name: str, mesh: trimesh.Trimesh) -> None:
        """Build the tables from the same mesh that is used for collision."""
        super().import_mesh(name, mesh)
        cfg = self.cfg.terrain_generator
        if self.cfg.terrain_type == "generator" and cfg is not None and name == "terrain":
            self._height_map = TerrainHeightMap.from_mesh(mesh, self.device, cfg.size, (cfg.num_rows, cfg.num_cols))

    def get_height_map(self) -> TerrainHeightMap:
        """Return the cached map shared by observations and rewards."""
        if self._height_map is None:
            raise RuntimeError("The terrain height map is only available after importing the generated terrain mesh.")
        return self._height_map
