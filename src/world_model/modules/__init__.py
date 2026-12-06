"""Task-specific networks for AMP and visual Parkour."""

from .depth_autoencoder import DepthAutoencoder
from .discriminator import Discriminator
from .dynamics import Dynamics, DynamicsOutput
from .terrain_contact import TerrainContact
from .vision_actor import VisionVelocityActor
from .vision_dynamics import VisionDynamics, VisionDynamicsOutput

__all__ = [
    "DepthAutoencoder",
    "Discriminator",
    "Dynamics",
    "DynamicsOutput",
    "TerrainContact",
    "VisionDynamics",
    "VisionDynamicsOutput",
    "VisionVelocityActor",
]
