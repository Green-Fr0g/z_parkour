"""G1-23 Parkour with online foothold prediction and a privileged critic."""

from isaaclab.envs.mdp import reset_scene_to_default
from isaaclab.managers import EventTermCfg, ObservationTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from z_parkour.tasks.parkour import mdp
from z_parkour.tasks.parkour.parkour_env_cfg import EventsCfg, ObservationsCfg

from .parkour_env_cfg import G1_23DOFParkourEnvCfg


@configclass
class FpmEventsCfg(EventsCfg):
    reset_robot = EventTermCfg(func=reset_scene_to_default, mode="reset", params={"reset_joint_targets": True})


@configclass
class FpmObservationsCfg(ObservationsCfg):
    @configclass
    class CriticCfg(ObservationsCfg.CriticCfg):
        foothold_heightmap = ObservationTermCfg(
            func=mdp.FootholdPrediction,
            params={
                "asset_cfg": SceneEntityCfg("robot", preserve_order=True),
                "sensor_cfg": SceneEntityCfg("contact_forces", preserve_order=True),
                "patch_size": 7,
                "patch_spacing": 0.05,
                "bootstrap_steps": 12_000,
                "refit_steps": 24_000,
                "record_steps": 128,
                "max_record_samples": 262_144,
                "fit_epochs": 8,
                "train": True,
                "model_file": None,
            },
        )

    critic: CriticCfg = CriticCfg()


@configclass
class G1_23DOFFpmParkourEnvCfg(G1_23DOFParkourEnvCfg):
    observations: FpmObservationsCfg = FpmObservationsCfg()
    events: FpmEventsCfg = FpmEventsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        params = self.observations.critic.foothold_heightmap.params
        params["asset_cfg"].body_names = self.foot_links
        params["sensor_cfg"].body_names = self.foot_links
        for kind in ("hold", "edge", "flat"):
            term = getattr(self.rewards, f"foot_{kind}")
            term.func = mdp.foothold_terrain_cost
            term.params["kind"] = kind

    def play_mode(self) -> None:
        super().play_mode()
        self.observations.critic.foothold_heightmap.params["train"] = False
