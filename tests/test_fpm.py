"""Regression tests for FPM frame alignment and privileged terrain costs."""

from types import SimpleNamespace

import pytest
import torch
from rsl_rl.algorithms import PPO
from rsl_rl.utils import resolve_callable

from isaaclab_tasks.utils import resolve_task_config

from z_parkour.tasks.parkour.mdp import rewards
from z_parkour.tasks.parkour.mdp.foothold import MISSING_HEIGHT, foothold_terrain_cost, future_foothold_labels
from z_parkour.tasks.parkour.terrains.heightmap import TerrainHeightMap

TASK = "ZParkour-Parkour-PPO-G1-23DOF-FPM"


def test_fpm_registration():
    env, agent = resolve_task_config(TASK, "rsl_rl_cfg_entry_point", overrides=["physics=newton_mjwarp"])
    base, base_agent = resolve_task_config(
        TASK.removesuffix("-FPM"), "rsl_rl_cfg_entry_point", overrides=["physics=newton_mjwarp"]
    )

    algorithm = resolve_callable(str(agent.algorithm.class_name))
    assert issubclass(algorithm, PPO)
    assert algorithm.update is PPO.update
    assert agent.obs_groups == base_agent.obs_groups == {"actor": ["actor", "vision"], "critic": ["critic"]}
    assert agent.actor.to_dict() == base_agent.actor.to_dict()
    for group in ("actor", "vision"):
        assert getattr(env.observations, group).to_dict() == getattr(base.observations, group).to_dict()
    critic = env.observations.critic.to_dict()
    patch = critic.pop("foothold_heightmap")
    assert critic == base.observations.critic.to_dict()
    assert (patch["params"]["patch_size"], patch["params"]["patch_spacing"]) == (7, 0.05)
    assert not hasattr(env.observations, "amp")
    assert not hasattr(env.events, "reset_from_expert")
    assert not hasattr(agent.algorithm, "amp_motion_files")
    assert env.rewards.foot_swing_height.weight == 0
    for kind in ("hold", "edge", "flat"):
        term = f"foot_{kind}"
        assert getattr(env.rewards, term).weight == getattr(base.rewards, term).weight
    env.play_mode()
    assert not env.observations.critic.foothold_heightmap.params["train"]


def test_strictly_future_touchdowns_use_the_current_state_frame_and_episode():
    # Left starts grounded, right starts airborne. Environment 1 resets without an XY jump.
    contact = torch.tensor([[1, 0], [0, 0], [1, 1], [1, 1], [0, 0], [1, 0], [1, 0]], dtype=torch.bool)
    contact = contact[:, None].repeat(1, 2, 1)
    episode = torch.zeros((7, 2), dtype=torch.long)
    episode[2:, 1] = 1
    root = torch.zeros((7, 2, 3))
    root[..., 1] = torch.arange(7)[:, None] / 10
    yaw = torch.tensor([0.0, 0.0, 2**-0.5, 2**-0.5]).expand(7, 2, 4)
    feet = torch.zeros((7, 2, 2, 3))
    feet[..., 1] = torch.arange(7)[:, None, None] + torch.tensor([0.0, 10.0])

    target, valid = future_foothold_labels(contact, root, yaw, feet, episode)

    assert valid[:, 0, 0].tolist() == [True, True, True, True, True, False, False]
    assert valid[:, 0, 1].tolist() == [True, True, False, False, False, False, False]
    assert valid[:, 1, 0].tolist() == [False, False, True, True, True, False, False]
    assert not valid[:, 1, 1].any()
    torch.testing.assert_close(target[:5, 0, 0, 0], torch.tensor([2.0, 1.9, 4.8, 4.7, 4.6]))
    torch.testing.assert_close(target[:2, 0, 1, 0], torch.tensor([12.0, 11.9]))
    torch.testing.assert_close(target[..., 1], torch.zeros_like(target[..., 1]), atol=2e-6, rtol=0)


@pytest.mark.parametrize("kind", ["hold", "edge", "flat"])
def test_cost_blend_and_fallback_use_original_sole_costs(kind):
    from z_parkour.tasks.parkour.mdp.foothold import FootholdPrediction

    step = torch.zeros((41, 41))
    step[21:] = 0.18
    height_map = TerrainHeightMap(step, torch.ones_like(step, dtype=torch.bool), (-1.0, -1.0), 0.05)
    actual = torch.tensor([[[-0.08, 0.0, 0.04], [-0.55, 0.0, 0.04]]] * 3)
    future = torch.tensor([[[-0.03, 0.0, 0.04], [-0.04, 0.1, 0.04]]] * 3)
    future[2, :, 0] = 2.0  # Outside the map.
    heading = torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 3)
    data = SimpleNamespace(
        body_link_pos_w=SimpleNamespace(torch=actual),
        body_link_quat_w=SimpleNamespace(torch=heading[:, None].expand(-1, 2, -1)),
    )
    forces = torch.tensor([[[0.0, 0.0, 10.0], [0.0, 0.0, 0.0]]] * 3)
    sensor = SimpleNamespace(data=SimpleNamespace(net_forces_w=SimpleNamespace(torch=forces)))
    scene = type("Scene", (dict,), {})({"robot": SimpleNamespace(data=data)})
    scene.terrain = SimpleNamespace(get_height_map=lambda: height_map)
    scene.sensors = {"contact": sensor}
    command = SimpleNamespace(command=torch.zeros((3, 3)), standing_requested=torch.tensor([False, True, False]))
    env = SimpleNamespace(
        scene=scene, common_step_counter=1, command_manager=SimpleNamespace(get_term=lambda _: command)
    )
    term = object.__new__(FootholdPrediction)
    term.reward_step, term.step_count, term.train, term.model = -1, 0, True, None
    term.bootstrap_steps = 2
    env.foothold_prediction = term
    config = (SimpleNamespace(name="robot", body_ids=[0, 1]), SimpleNamespace(name="contact", body_ids=[0, 1]))
    sole = (-0.06, 0.05, -0.04, 0.04, -0.037)
    original = getattr(rewards, f"foot_{kind}")
    actual_cost = original(env, *config, *sole)
    torch.testing.assert_close(foothold_terrain_cost(env, *config, *sole, kind), actual_cost)
    assert term.step_count == 1

    term.robot = scene["robot"]
    data.root_link_pos_w = SimpleNamespace(torch=torch.zeros(3, 3))
    data.root_link_quat_w = SimpleNamespace(torch=heading)
    term.model = object()
    term._state = lambda *_: None
    term._predict = lambda *_: (None, future, torch.ones((3, 2), dtype=torch.bool))
    env.common_step_counter = 2
    mixed = foothold_terrain_cost(env, *config, *sole, kind)
    # The reference reward on the future geometry, with both soles in contact,
    # gives the geometry-only cost independently of their current contact state.
    data.body_link_pos_w.torch = future
    sensor.data.net_forces_w.torch = torch.ones_like(forces) * 10
    predicted_cost = original(env, *config, *sole)
    assert predicted_cost[0] > 0
    assert not torch.isclose(actual_cost[0], predicted_cost[0])
    expected = actual_cost.clone()
    expected[0] = 0.5 * (actual_cost[0] + predicted_cost[0])
    torch.testing.assert_close(mixed, expected)
    assert term.step_count == 2


def test_invalid_height_patch_has_an_out_of_range_marker():
    from z_parkour.tasks.parkour.mdp.foothold import FootholdPrediction

    term = object.__new__(FootholdPrediction)
    heading = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    root = torch.zeros((1, 3))
    term.robot = SimpleNamespace(
        data=SimpleNamespace(
            root_link_pos_w=SimpleNamespace(torch=root), root_link_quat_w=SimpleNamespace(torch=heading)
        )
    )
    term.model = object()
    term._state = lambda *_: None
    term._predict = lambda *_: (
        torch.tensor([[[0.25, 0.25], [1.25, 0.25]]]),
        torch.tensor([[[0.25, 0.25, 0.0], [1.25, 0.25, 0.0]]]),
        torch.ones(1, 2, dtype=torch.bool),
    )
    term.patch_offsets = torch.tensor([[0.0, 0.0, 0.0], [-0.5, 0.0, 0.0]])
    height_map = TerrainHeightMap(torch.zeros(3, 3), torch.ones(3, 3, dtype=torch.bool), (0.0, 0.0), 0.5)
    env = SimpleNamespace(
        scene=SimpleNamespace(terrain=SimpleNamespace(get_height_map=lambda: height_map)),
        command_manager=SimpleNamespace(get_command=lambda _: None),
    )
    obs = term(env, None, None, 7, 0.05, 0, 10, 10, 100, 1, False, None)
    torch.testing.assert_close(
        obs, torch.tensor([[0.25, 0.25, 0.0, MISSING_HEIGHT, 0.0, 0.0, MISSING_HEIGHT, MISSING_HEIGHT]])
    )
