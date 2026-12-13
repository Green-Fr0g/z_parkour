"""Target timing and terrain curriculum regression tests."""

from math import cos, pi, sin, sqrt
from types import SimpleNamespace

import pytest
import torch

from isaaclab.managers import TerminationManager

from z_parkour.tasks.parkour.config.g1_23.parkour_env_cfg import G1_23DOFParkourEnvCfg
from z_parkour.tasks.parkour.mdp.commands import ParkourGoalCommand, ParkourGoalCommandCfg
from z_parkour.tasks.parkour.mdp.curriculums import SuccessGuidedTerrain
from z_parkour.tasks.parkour.mdp.rewards import foot_hold, foot_stumble
from z_parkour.tasks.parkour.parkour_env_cfg import RewardsCfg, TerminationsCfg
from z_parkour.tasks.parkour.terrains.heightmap import TerrainHeightMap


class Scene(dict):
    pass


def test_foot_stumble_penalizes_horizontal_impacts_only():
    forces = torch.zeros(2, 2, 2, 3)
    forces[0, 0, 0] = torch.tensor([401.0, 0.0, 100.0])
    forces[0, 1, 1] = torch.tensor([20.0, 0.0, 100.0])
    forces[1, 0, 0] = torch.tensor([400.0, 0.0, 100.0])
    forces[1, 1, 1] = torch.tensor([0.0, 0.0, 200.0])
    sensor_data = SimpleNamespace(net_forces_w_history=SimpleNamespace(torch=forces))
    contact_sensor = SimpleNamespace(data=sensor_data)
    env = SimpleNamespace(scene=SimpleNamespace(sensors={"contact": contact_sensor}))
    sensor_cfg = SimpleNamespace(name="contact", body_ids=[0, 1])

    measured = foot_stumble(env, sensor_cfg, horizontal_to_vertical_ratio=4.0)

    torch.testing.assert_close(measured, torch.tensor([1.0, 0.0]))


def test_foot_hold_reward_accounts_for_unsupported_sole():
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
    measured = foot_hold(env, foot_cfg, sensor_cfg, **sole)

    # Two of the five sample columns straddle the lower side of the edge.
    xy = torch.cartesian_prod(torch.tensor([-0.08, -0.03, 0.02, 0.07, 0.12]), torch.tensor([-0.04, 0.0, 0.04]))
    query_xy = torch.cat((xy, positions.detach()[0, 0, None, :2]), dim=0)
    heights_xy, valid_xy = height_map.query(query_xy)
    nearest_xy, nearest_valid_xy = height_map.query_nearest(query_xy)
    relative = (heights_xy[:-1] - heights_xy[-1]).clamp(-1.0, 1.0)
    relative = torch.where(valid_xy[:-1] & valid_xy[-1], relative, 0.0)
    nearest_relative = (nearest_xy[:-1] - nearest_xy[-1]).clamp(-1.0, 1.0)
    relative += (nearest_relative - relative).detach()
    geometry = torch.where(
        nearest_valid_xy[:-1] & nearest_valid_xy[-1],
        torch.sigmoid((relative.abs() - 0.03) / 0.01),
        1.0,
    ).mean()
    expected = geometry + 1 - height_map.query_support(xy).mean()
    torch.testing.assert_close(measured, expected.unsqueeze(0))
    torch.testing.assert_close(height_map.query_support(positions.detach()[0, 1, :2]), torch.tensor(1.0))


def test_foot_edge_penalizes_contact_near_a_step_without_straddling_it():
    heights = torch.zeros(25, 25)
    heights[10:] = 0.15
    height_map = TerrainHeightMap(heights, torch.ones_like(heights, dtype=torch.bool), (0.0, 0.0), 0.04)
    near_step = [[0.2, 0.2, 0.0], [0.2, 0.4, 0.0]]
    far_from_step = [[0.6, 0.2, 0.0], [0.6, 0.4, 0.0]]
    positions = torch.tensor([near_step, near_step, near_step, far_from_step])
    rotations = torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(4, 2, 4)
    forces = torch.zeros(4, 2, 3)
    forces[..., 2] = torch.tensor([[100.0, 100.0], [100.0, 1.0], [0.0, 0.0], [100.0, 100.0]])
    robot = SimpleNamespace(
        data=SimpleNamespace(
            body_link_pos_w=SimpleNamespace(torch=positions),
            body_link_quat_w=SimpleNamespace(torch=rotations),
        )
    )
    scene = Scene(robot=robot)
    scene.terrain = SimpleNamespace(get_height_map=lambda: height_map)
    sensor = SimpleNamespace(data=SimpleNamespace(net_forces_w=SimpleNamespace(torch=forces)))
    scene.sensors = {"contact_forces": sensor}
    env = SimpleNamespace(scene=scene)
    term = G1_23DOFParkourEnvCfg().rewards.foot_edge
    term.params["foot_cfg"].body_ids = [0, 1]
    term.params["sensor_cfg"].body_ids = [0, 1]

    # The toe column is at x=0.34 m, halfway between edge scores 0 and 1.
    assert term.weight == -0.5
    torch.testing.assert_close(term.func(env, **term.params), torch.tensor([0.2, 0.1, 0.0, 0.0]))


def test_foot_flat_penalizes_gap_variation_under_contacting_feet():
    x = torch.arange(25) * 0.04
    heights = torch.zeros(25, 25)
    heights[:, :12] = -0.5 * x[:, None]
    heights[10:, 12:] = 0.15
    height_map = TerrainHeightMap(heights, torch.ones_like(heights, dtype=torch.bool), (0.0, 0.0), 0.04)
    positions = torch.tensor([[[0.36, y, 0.1]] for y in (0.2, 0.7, 0.7, 2.0)])
    rotations = torch.zeros(4, 1, 4)
    rotations[:, 0, 3] = 1.0
    rotations[0, 0] = torch.tensor([0.0, sin(pi / 12), 0.0, cos(pi / 12)])
    forces = torch.zeros(4, 1, 3)
    forces[:, 0, 2] = torch.tensor([100.0, 100.0, 1.0, 100.0])
    robot = SimpleNamespace(
        data=SimpleNamespace(
            body_link_pos_w=SimpleNamespace(torch=positions),
            body_link_quat_w=SimpleNamespace(torch=rotations),
        )
    )
    scene = Scene(robot=robot)
    scene.terrain = SimpleNamespace(get_height_map=lambda: height_map)
    sensor = SimpleNamespace(data=SimpleNamespace(net_forces_w=SimpleNamespace(torch=forces)))
    scene.sensors = {"contact_forces": sensor}
    env = SimpleNamespace(scene=scene)
    rewards = G1_23DOFParkourEnvCfg().rewards
    term = rewards.foot_flat
    term.params["foot_cfg"].body_ids = [0]
    term.params["sensor_cfg"].body_ids = [0]

    assert rewards.foot_flat_ori.weight == 0.0
    assert term.weight == -300.0
    # The fitted slope has constant gaps. The step clips all gap deviations to 5 cm in magnitude.
    torch.testing.assert_close(term.func(env, **term.params), torch.tensor([0.0, 0.05**2, 0.0, 0.0]))


def test_foot_clearance_uses_lowest_sole_point_and_horizontal_speed():
    heights = torch.zeros(25, 25)
    height_map = TerrainHeightMap(heights, torch.ones_like(heights, dtype=torch.bool), (0.0, 0.0), 0.04)
    pitch = pi / 6
    ankle_z = 0.02 + 0.14 * sin(pitch) + 0.037 * cos(pitch)
    positions = torch.tensor([0.36, 0.4, ankle_z]).repeat(5, 2, 1)
    positions[4, :, 1] = 2.0
    rotations = torch.tensor([0.0, sin(pitch / 2), 0.0, cos(pitch / 2)]).repeat(5, 2, 1)
    velocities = torch.zeros_like(positions)
    velocities[:, :, 0] = 1.0
    velocities[1] = 0.0
    velocities[3, 1] = 0.0
    commands = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.1], [1.0, 0.0, 0.0]])
    robot = SimpleNamespace(
        data=SimpleNamespace(
            body_link_pos_w=SimpleNamespace(torch=positions),
            body_link_quat_w=SimpleNamespace(torch=rotations),
            body_link_lin_vel_w=SimpleNamespace(torch=velocities),
            body_link_ang_vel_w=SimpleNamespace(torch=torch.zeros_like(velocities)),
        )
    )
    scene = Scene(robot=robot)
    scene.terrain = SimpleNamespace(get_height_map=lambda: height_map)
    env = SimpleNamespace(scene=scene, command_manager=SimpleNamespace(get_command=lambda name: commands))
    term = G1_23DOFParkourEnvCfg().rewards.foot_clearance
    term.params["foot_cfg"].body_ids = [0, 1]

    # The pitched toe is 2 cm above the ground, giving an 8 cm deficit per moving foot.
    assert term.weight == -2.0
    torch.testing.assert_close(term.func(env, **term.params), torch.tensor([0.16, 0.0, 0.0, 0.08, 0.0]))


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
        body_link_lin_vel_w=SimpleNamespace(torch=torch.zeros(n, 2, 3)),
        body_link_quat_w=SimpleNamespace(torch=quat[:, None].repeat(1, 2, 1)),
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


def test_goal_progress_rewards_commanded_speed(setup_env):
    env, cmd = setup_env
    data = env.scene["robot"].data
    # Full command, turn in place, near-goal slowdown, and arrival.
    data.root_link_pos_w.torch[:, 0] = torch.tensor([0.0, 0.0, 3.65, 4.0])
    cmd.compute(env.step_dt)

    reward = RewardsCfg().goal_progress
    reward.params["anchor_cfg"].body_ids = [1]
    speed = data.body_link_lin_vel_w.torch[:, 1]
    speed[:, 0] = torch.tensor([0.30, -0.60, 0.30, 0.60])
    # The near-goal command is 0.21 m/s, which still earns full credit once matched.
    torch.testing.assert_close(reward.func(env, **reward.params), torch.tensor([0.5, 0.0, 1.0, 0.0]))

    # Exercise overspeed and backward motion, plus a command below the normalization floor.
    cmd.command[2, 0] = 0.10
    speed[:, 0] = torch.tensor([0.90, -0.60, 0.10, 0.60])
    torch.testing.assert_close(reward.func(env, **reward.params), torch.tensor([1.0, 0.0, 0.5, 0.0]))
    speed[0, 0] = -1.20
    assert reward.func(env, **reward.params)[0].item() == -1.0


def test_lin_vel_z_penalizes_anchor_local_z(setup_env):
    env, _ = setup_env
    data = env.scene["robot"].data
    data.body_link_lin_vel_w.torch[:, 1] = torch.tensor(
        [[0.4, 0.0, 0.0], [0.0, 0.0, 0.4], [0.0, 0.0, -0.4], [0.4, 0.0, 0.0]]
    )
    data.body_link_quat_w.torch[3, 1] = torch.tensor([0.0, sqrt(0.5), 0.0, sqrt(0.5)])
    reward = RewardsCfg().anchor_lin_vel_z_l2
    reward.params["anchor_cfg"].body_ids = [1]

    torch.testing.assert_close(reward.func(env, **reward.params), torch.tensor([0.0, 0.16, 0.16, 0.16]))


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
