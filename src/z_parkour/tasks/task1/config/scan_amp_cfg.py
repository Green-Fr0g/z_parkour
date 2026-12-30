"""Task 1 Scan experiment with a locomotion motion prior."""

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from ..mdp.observations import amp_feature
from ..scan_env_cfg import ObservationsCfg
from .base_env_cfg import Task1ScanEnvCfg


@configclass
class AmpCfg(ObsGroup):
    """Provide the raw robot state to the AMP discriminator."""

    amp_feature = ObsTerm(
        func=amp_feature,
        params={"asset_cfg": SceneEntityCfg("robot", preserve_order=True)},
    )


@configclass
class ScanAmpObservationsCfg(ObservationsCfg):
    """Add a clean discriminator observation to the Scan policy observations."""

    amp: AmpCfg = AmpCfg()


@configclass
class Task1ScanAmpEnvCfg(Task1ScanEnvCfg):
    """Use the Scan task rewards and expose clean frames to the AMP discriminator."""

    observations: ScanAmpObservationsCfg = ScanAmpObservationsCfg()
