"""Target timing and terrain curriculum regression tests."""

from math import pi
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from isaaclab.managers import TerminationManager

from world_model.envs import ParkourImaginationEnv
from world_model.kinematics import ForwardKinematics, RobotModel
from world_model.modules import DepthAutoencoder, DynamicsOutput, VisionDynamics
from world_model.utils.rewards import ParkourRewards
from z_parkour.tasks.parkour.mdp.commands import ParkourGoalCommand, ParkourGoalCommandCfg
from z_parkour.tasks.parkour.mdp.curriculums import SuccessGuidedTerrain
from z_parkour.tasks.parkour.mdp.rewards import foothold
from z_parkour.tasks.parkour.parkour_env_cfg import TerminationsCfg
from z_parkour.tasks.parkour.terrains.heightmap import TerrainHeightMap
from z_parkour.tasks.parkour.utils.foot_support import unsupported_sole_fraction


class Scene(dict):
    pass


def test_simulated_and_imagined_foothold_rewards_share_tgi_support():
    heights = torch.zeros(41, 41)
    heights[10:20] = -0.5
    height_map = TerrainHeightMap(heights, torch.ones_like(heights, dtype=torch.bool), (-1.0, -1.0), 0.05)
    positions = torch.tensor([[[0.02, 0.0, 0.0], [0.6, 0.0, 0.0]]], requires_grad=True)
    rotations = torch.tensor([[[0.0, 0.0, 0.0, 1.0]]]).expand(1, 2, 4)
    forces = torch.tensor([[[0.0, 0.0, 100.0], [0.0, 0.0, 0.0]]])
    robot = SimpleNamespace(
        data=SimpleNamespace(
            body_link_pos_w=SimpleNamespace(torch=positions.detach()),
            body_link_quat_w=SimpleNamespace(torch=rotations),
        )
    )
    scene = Scene(robot=robot)
    scene.terrain = SimpleNamespace(get_height_map=lambda: height_map)
    scene.sensors = {"contact": SimpleNamespace(data=SimpleNamespace(net_forces_w=SimpleNamespace(torch=forces)))}
    env = SimpleNamespace(scene=scene)
    foot_cfg = SimpleNamespace(name="robot", body_ids=[0, 1])
    sensor_cfg = SimpleNamespace(name="contact", body_ids=[0, 1])
    sole = {
        "sole_local_x_start": -0.1,
        "sole_local_x_spacing": 0.05,
        "sole_local_y_start": -0.04,
        "sole_local_y_spacing": 0.04,
        "sole_local_z": -0.037,
    }
    measured = foothold(env, foot_cfg, sensor_cfg, **sole)

    # Two of the five sample columns straddle the lower side of the edge.
    xy = torch.cartesian_prod(torch.tensor([-0.08, -0.03, 0.02, 0.07, 0.12]), torch.tensor([-0.04, 0.0, 0.04]))
    expected_geometry = (2 + 3 * torch.tensor(-3.0).sigmoid()) / 5
    geometry = unsupported_sole_fraction(xy, positions.detach()[0, 0, :2], height_map.query, height_map.query_nearest)
    torch.testing.assert_close(geometry, expected_geometry)
    torch.testing.assert_close(measured, (expected_geometry + 1 - height_map.query_support(xy).mean()).unsqueeze(0))
    torch.testing.assert_close(height_map.query_support(positions.detach()[0, 1, :2]), torch.tensor(1.0))

    rewards = ParkourRewards(
        {"foothold": -3.0},
        {"foothold": sole},
        torch.tensor([[-1.0, 1.0]]),
        dt=0.02,
        body_names=("left", "right"),
        root_name="left",
        anchor_name="left",
        foot_names=("left", "right"),
        height_map=height_map,
    )
    state = torch.zeros(1, 15)
    state[:, 6] = 1
    zero_action = torch.zeros(1, 1)
    velocity = torch.zeros_like(positions)
    predicted, _ = rewards(
        state,
        DynamicsOutput(state, torch.tensor([[0.0, -torch.inf]]), forces),
        bodies=(positions, rotations, velocity, velocity),
        command=torch.zeros(1, 3),
        action=zero_action,
        pre_action=zero_action,
        standing_requested=torch.zeros(1, dtype=torch.bool),
    )
    torch.testing.assert_close(predicted, measured * (-3.0 * 0.02 * 0.5))
    gradient = torch.autograd.grad(predicted.sum(), positions)[0]
    assert gradient.isfinite().all() and gradient[0, 0, 0] > 0
    assert gradient[0, 1].count_nonzero() == 0


def test_gap_termination_in_task_manager():
    heights = torch.zeros(101, 101)
    heights[42:59] = -0.5
    height_map = TerrainHeightMap(
        heights,
        torch.ones_like(heights, dtype=torch.bool),
        (-2.0, -2.0),
        0.04,
        gap_tiles=((-2.0, 2.0, -2.0, 0.8, 0.0),),
    )
    positions = torch.tensor([[0.0, 0.0, 0.75], [0.0, 0.0, 0.25], [0.0, 0.0, 0.3], [3.0, 0.0, 0.1], [0.0, 1.4, 0.25]])
    quaternions = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(len(positions), 1)
    # The wide floor remains visible to dynamics, but only the marked region is excluded from support.
    torch.testing.assert_close(height_map.query(positions[:1, :2])[0], torch.tensor([-0.5]))
    support = height_map.query_support(positions[[0, 4], :2])
    assert support[0] < 1e-6 and support[1] > 0.9
    robot = SimpleNamespace(
        data=SimpleNamespace(
            root_link_pos_w=SimpleNamespace(torch=positions),
            root_link_quat_w=SimpleNamespace(torch=quaternions),
        )
    )
    scene = Scene(robot=robot)
    scene.terrain = SimpleNamespace(get_height_map=lambda: height_map)
    env = SimpleNamespace(
        num_envs=len(positions), device="cpu", scene=scene, sim=SimpleNamespace(is_playing=lambda: True)
    )
    config = TerminationsCfg().fallen_into_gap
    manager = TerminationManager({"fallen_into_gap": config}, env)
    assert manager.compute().tolist() == [False, True, False, False, False]
    assert manager.terminated.tolist() == [False, True, False, False, False]
    assert not manager.time_outs.any()

    manager.get_term_cfg("fallen_into_gap").params["min_hole_clearance"] = 0.0
    assert not manager.compute().any()


@pytest.fixture
def setup_env():
    scene = Scene()
    origins = torch.zeros(2, 1, 3)
    origins[1, :, 0] = 8
    n = 4
    pos = torch.zeros(n, 3)
    quat = torch.zeros(n, 4)
    # Isaac Lab 3 uses xyzw.
    quat[:, 3] = 1
    quat[1] = torch.tensor([0, 0, 1, 0])
    data = SimpleNamespace(
        root_link_pos_w=SimpleNamespace(torch=pos),
        root_link_quat_w=SimpleNamespace(torch=quat),
        root_link_lin_vel_b=SimpleNamespace(torch=pos.clone()),
        root_link_ang_vel_b=SimpleNamespace(torch=pos.clone()),
    )
    scene["robot"] = SimpleNamespace(data=data)
    goal_sites = origins.unsqueeze(2).clone()
    goal_sites[..., 0] += 4
    scene.terrain = SimpleNamespace(
        terrain_origins=origins,
        env_origins=pos.clone(),
        terrain_levels=torch.zeros(n, dtype=torch.long),
        terrain_types=torch.zeros(n, dtype=torch.long),
        flat_patches={"target": goal_sites},
        cfg=SimpleNamespace(terrain_generator=SimpleNamespace(sub_terrains={"stairs": SimpleNamespace(proportion=1)})),
    )
    env = SimpleNamespace(
        scene=scene,
        num_envs=n,
        device="cpu",
        step_dt=0.02,
        common_step_counter=0,
        episode_length_buf=torch.zeros(n, dtype=torch.long),
    )
    env.sim = SimpleNamespace(vis_marker_registry=SimpleNamespace(clear_debug_vis_callback=lambda handle: None))
    cmd = ParkourGoalCommand(ParkourGoalCommandCfg(forward_speed_range=(0.6, 0.6)), env)
    cmd.reset()
    env.command_manager = SimpleNamespace(get_term=lambda name: cmd)
    return env, cmd


def test_goal_record_tracks_world_target_and_clock(setup_env):
    env, cmd = setup_env
    cmd.goal_w[0, :2] = torch.tensor([8.0, -2.0])
    cmd.goal_deadline[0] = 20.0
    cmd._goal_start_step[0] = 90
    cmd._hold_steps[0] = 4
    env.common_step_counter = 100
    record = cmd.goal_record()[0]
    # World-frame target, speed limits, elapsed and allotted seconds.
    assert record.tolist() == pytest.approx([8.0, -2.0, 0.6, 1.0, 0.2, 20.0, 4.0])
    # A standing environment commands no forward speed but keeps its target and clock.
    cmd._is_standing_env[0] = True
    assert cmd.goal_record()[0, 2].item() == 0.0
    assert cmd.goal_record()[0, 4].item() == pytest.approx(0.2)


def test_turn_deadline_and_dwell(setup_env):
    env, cmd = setup_env
    assert cmd.goal_deadline.tolist() == pytest.approx([12, 12 + 1.5 * pi, 12, 12])
    pos = env.scene["robot"].data.root_link_pos_w.torch
    for step in range(1, 52):
        env.common_step_counter = step
        pos[0, 0] = 0 if step == 25 else 4
        cmd.compute(env.step_dt)
        assert cmd.command_counter[0] == (2 if step == 51 else 1)
    assert cmd.first_goal_reached.tolist() == [True, False, False, False]
    # A missed goal is replaced only after its grace period.
    env.common_step_counter = 650
    cmd.compute(env.step_dt)
    assert cmd.command_counter[2] == 1
    env.common_step_counter += 1
    cmd.compute(env.step_dt)
    assert cmd.command_counter[2] == 2
    assert not cmd.first_goal_reached[2]


def test_imagined_goal_dwell_and_deadline_switch_within_the_recorded_tiles(monkeypatch):
    dynamics = VisionDynamics(torch.ones(1), torch.zeros(1), 0.02, 4, latent_dim=4, hidden_dims=())
    with torch.no_grad():
        dynamics.network[-1].weight.zero_()
        dynamics.network[-1].bias.zero_()
    fk = ForwardKinematics(RobotModel("root", {}, ("joint",), ("root",)))
    goal_cfg = ParkourGoalCommandCfg(forward_speed_range=(0.6, 0.6), goal_hold_s=0.04)
    standing_at_reward = []

    def reward(state, prediction, *, standing_requested, **kwargs):
        standing_at_reward.append(standing_requested)
        return state[:, 0] * 0.0, {}

    imagination = ParkourImaginationEnv(
        dynamics,
        DepthAutoencoder(1, (4, 4), 4),
        fk,
        reward,
        goal_cfg,
        torch.zeros(1),
        torch.zeros(1),
        orientation_limit=1.0,
        terrain_half_extent=(10.0, 10.0),
        candidate_goals_w=torch.tensor([[[[4.0, 0.0, 0.0]]], [[[6.0, 0.0, 0.0]]]]),
        proprio_noise_bounds=torch.tensor([0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0]),
    )
    state = torch.zeros(2, 15)
    state[:, 6] = 1
    record = torch.tensor([[0.0, 0.0, 0.6, 1.0, 0.02, 10.0, 1.0], [1.0, 0.0, 0.6, 1.0, 1.0, 0.97, 0.0]])
    starts = TensorDict(
        state=state,
        goal_record=record,
        terrain_cell=torch.tensor([[0, 0], [1, 0]]),
        sim_ctx=torch.zeros(2, 5),
        actor_obs=torch.zeros(2, 2, 8),
        pre_action=torch.zeros(2, 2, 1),
        history_padding=torch.tensor([[True, False], [False, False]]),
        depth=torch.zeros(2, 1, 4, 4),
        batch_size=[2],
    )

    def noise_draw(observation):
        if observation.ndim == 3:
            return observation.new_tensor([0.25, 0.75])[None, :, None].expand_as(observation)
        return torch.full_like(observation, 0.975)

    monkeypatch.setattr(torch, "rand_like", noise_draw)
    initial = imagination.reset(starts)
    torch.testing.assert_close(initial["actor_obs"][..., 2], torch.tensor([[0.25, 0.25], [-0.25, 0.25]]))
    assert starts["actor_obs"].count_nonzero() == 0
    observations, _, termination = imagination.step(torch.zeros(2, 1))
    torch.testing.assert_close(observations["actor_obs"][:, -1, 2], torch.full((2,), -0.525))
    assert (termination < 1e-5).all()
    assert standing_at_reward[0].tolist() == [True, False]
    torch.testing.assert_close(observations["command"][:, 0], torch.full((2,), 0.6))
    assert imagination._goal_record[:, 0].tolist() == [4.0, 6.0]
    assert imagination._goal_record[:, [4, 6]].count_nonzero() == 0
    assert starts["goal_record"][:, 0].tolist() == [0.0, 1.0]


def test_terminal_frame_and_failure_priority(setup_env):
    env, cmd = setup_env
    cfg = SimpleNamespace(params={"window": 16})
    term = SuccessGuidedTerrain(cfg, env)
    env.common_step_counter = 600  # Terminal frame exactly at the first deadline.
    env.episode_length_buf[:] = 600
    env.scene["robot"].data.root_link_pos_w.torch[:, 0] = 4
    cmd.first_goal_valid[3] = False
    dones = {"time_out": torch.ones(4, dtype=torch.bool), "terrain_out_bound": torch.tensor([0, 0, 1, 0]).bool()}
    env.termination_manager = SimpleNamespace(terminated=torch.tensor([0, 1, 0, 0]).bool(), get_term=dones.get)
    term(env, slice(None), 16, 0.8, 0.25, 0.25)
    assert term.count.tolist() == [3, 0]
    assert term.history[0, :3].tolist() == [1, 0, 0]


def test_batch_larger_than_window(setup_env):
    env, _ = setup_env
    term = SuccessGuidedTerrain(SimpleNamespace(params={"window": 16}), env)
    cells = torch.arange(80) % 2
    outcomes = torch.cat((torch.zeros(48), torch.tensor([1, 0] * 16)))
    term.record(cells, outcomes)
    assert term.count.tolist() == [40, 40]
    assert term.history.sum(dim=1).tolist() == [16, 0]
    term.record(torch.zeros(4, dtype=torch.long), torch.zeros(4))
    probabilities = term.probabilities(0.8, 0.25, 0.25)
    assert probabilities.sum().item() == pytest.approx(1)
    assert probabilities[0] > probabilities[1]
