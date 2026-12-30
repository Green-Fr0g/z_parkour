"""Task 1 Camera experiment with a locomotion motion prior."""

from isaaclab.utils import configclass

from ..camera_env_cfg import ObservationsCfg
from .camera_env_cfg import Task1CameraEnvCfg
from .scan_amp_cfg import AmpCfg


@configclass
class CameraAmpObservationsCfg(ObservationsCfg):
    """Add the discriminator input to the Camera policy observations."""

    amp: AmpCfg = AmpCfg()


@configclass
class Task1CameraAmpEnvCfg(Task1CameraEnvCfg):
    """Use Camera observations and task rewards with AMP."""

    observations: CameraAmpObservationsCfg = CameraAmpObservationsCfg()
