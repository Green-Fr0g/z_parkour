"""Registered visual world-model agent for the G1 23-DOF Parkour task."""

from isaaclab.utils import configclass

from z_parkour.tasks.parkour.rl_cfg import ParkourRunnerCfg


@configclass
class G1_23DOFParkourWorldModelRunnerCfg(ParkourRunnerCfg):
    """Train the G1 23-DOF visual policy with GenCoord dynamics and AMP."""

    experiment_name: str = "ZParkour-Parkour-GenCoord-G1-23DOF"
