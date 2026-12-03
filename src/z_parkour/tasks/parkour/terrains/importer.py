"""Keep the generated world-space terrain mesh available for reward queries."""

from isaaclab.terrains import TerrainImporter
from isaaclab.utils.warp import convert_to_warp_mesh


class ParkourTerrainImporter(TerrainImporter):
    def import_mesh(self, name, mesh):
        super().import_mesh(name, mesh)
        if name == "terrain":
            self.support_mesh = convert_to_warp_mesh(mesh.vertices, mesh.faces, device=self.device)
