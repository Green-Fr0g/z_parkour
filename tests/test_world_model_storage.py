"""Storage boundaries for recorder rows, AMP windows and camera history."""

import pytest
import torch

from world_model.storage import AMPReplayBuffer, ReplayBuffer, Transition


def _transition(num_envs, depth_shape=None):
    return Transition(
        state=torch.zeros(num_envs, 59),
        actor_obs=torch.zeros(num_envs, 52),
        goal_record=torch.zeros(num_envs, 4),
        action=torch.zeros(num_envs, 23),
        pre_action=torch.zeros(num_envs, 23),
        sim_ctx=torch.zeros(num_envs, 27),
        foot_contact=torch.zeros(num_envs, 2),
        depth=None if depth_shape is None else torch.zeros(num_envs, *depth_shape),
        clean_depth=None if depth_shape is None else torch.zeros(num_envs, *depth_shape),
        foot_contact_force=torch.zeros(num_envs, 2, 3),
        terminated=torch.zeros(num_envs, dtype=torch.bool),
        truncated=torch.zeros(num_envs, dtype=torch.bool),
    )


def test_streaming_amp_window_and_stride_across_resets():
    replay = AMPReplayBuffer(1, 8, num_frames=2, frame_stride=2)
    for t in range(4):
        replay.insert(torch.tensor([[t], [10 + t]]).float(), torch.tensor([t == 1, False]))
    assert replay.size == 8
    expected = [[0, 0], [10, 10], [0, 1], [10, 11], [2, 2], [10, 12], [2, 3], [11, 13]]
    assert replay._windows[:, :, 0].tolist() == expected
    replay.insert(torch.tensor([[4], [14]], dtype=torch.float64), torch.zeros(2, dtype=torch.bool))
    assert replay.size == 8
    torch.testing.assert_close(replay._windows[:2, :, 0], torch.tensor([[2.0, 4.0], [12.0, 14.0]]))


def test_transition_fields_survive_ring_wrap():
    row = _transition(1)
    replay = ReplayBuffer(row.schema(), 3, 1)
    for i in range(5):
        row.foot_contact_force.fill_(i)
        row.goal_record.fill_(i + 10)
        row.truncated.fill_(i == 3)
        replay.insert(row)
    batch = replay.sample(2, 4)
    assert batch["foot_contact_force"].shape == (4, 2, 2, 3)
    assert batch["foot_contact_force"][:, :, 0, 0].tolist() == [[3, 4]] * 4
    assert batch["goal_record"][:, :, 0].tolist() == [[13, 14]] * 4


def test_world_model_sample_preserves_single_depth_frame_per_step():
    row = _transition(1, (1, 2, 2))
    replay = ReplayBuffer(row.schema(), 3, 1)
    for i in range(3):
        row.state.fill_(i)
        row.depth.fill_(i + 0.5)
        replay.insert(row)
    result = replay.sample(3, 1)
    assert result["state"][0, :, 0].tolist() == [0, 1, 2]
    assert result["depth"].shape == (1, 3, 1, 2, 2)
    assert result["depth"][0, :, 0, 0, 0].tolist() == [0.5, 1.5, 2.5]
    assert result["action"].shape == (1, 3, 23)


def test_world_model_sample_builds_each_depth_stack_within_its_episode(monkeypatch):
    row = _transition(1, (1, 2, 2))
    replay = ReplayBuffer(row.schema(), 6, 1)
    for step in range(10):
        row.state.fill_(step)
        row.depth.fill_(step)
        row.clean_depth.fill_(step + 20)
        row.truncated.fill_(step == 5)
        replay.insert(row)

    # The retained ages correspond to steps 4–9. Only steps 5, 6, and 7 can
    # start a three-row sequence, so the midpoint draw selects step 6.
    monkeypatch.setattr(torch, "rand", lambda size, *, device: torch.full((size,), 0.5, device=device))
    batch = replay.sample(3, 1, keys=("state", "depth", "clean_depth"), v_frame=3, v_stride=2)

    assert batch.batch_size == (1, 3)
    assert batch["state"][0, :, 0].tolist() == [6, 7, 8]
    assert batch["depth"].shape == (1, 3, 3, 2, 2)
    assert batch["depth"][0, :, :, 0, 0].tolist() == [[5, 5, 6], [5, 5, 7], [5, 6, 8]]
    torch.testing.assert_close(batch["clean_depth"], batch["depth"] + 20)
    assert batch["vision_padding"][0].tolist() == [[True, True, False], [True, False, False], [True, False, False]]

    clean_only = replay.sample(3, 1, keys=("clean_depth",), v_frame=3, v_stride=2)
    assert set(clean_only.keys()) == {"clean_depth", "vision_padding"}
    torch.testing.assert_close(clean_only["clean_depth"], batch["clean_depth"])


def test_causal_history_respects_per_env_resets_and_ring_wrap(monkeypatch):
    step = torch.arange(2, dtype=torch.float32) * 100
    row = _transition(2, (1, 1, 1))
    replay = ReplayBuffer(row.schema(), 5, 2)
    for t in range(12):
        row.state[:, 0].copy_(step + t)
        row.actor_obs[:, 0].copy_(step + t)
        row.pre_action[:, 0].copy_(step + t - 1)
        row.depth[:, 0, 0, 0].copy_(step + t)
        row.clean_depth[:, 0, 0, 0].copy_(step + t + 20)
        row.terminated[0] = t == 10
        if t == 10:
            row.pre_action[0, 0] = 0
        replay.insert(row)

    physics = replay.sample(5, 1, keys=("state",))
    assert physics["state"][..., 0].tolist() == [[107, 108, 109, 110, 111]]
    assert replay.sample(5, 1)["depth"][0, :, 0, 0, 0].tolist() == [107, 108, 109, 110, 111]

    # Both starts are at t=11. Only environment 0 has reset within the sampled history.
    draws = iter((torch.tensor([0, 1]), torch.tensor([[4], [4]])))
    monkeypatch.setattr(torch, "randint", lambda *args, **kwargs: next(draws))
    batch = replay.sample_causal(4, 4, 3)
    assert batch["state"][:, 0].tolist() == [11, 111]
    assert batch["actor_obs"][..., 0].tolist() == [[10, 10, 10, 11], [108, 109, 110, 111]]
    assert batch["pre_action"][..., 0].tolist() == [[0, 0, 0, 10], [107, 108, 109, 110]]
    assert batch["depth"][..., 0, 0].tolist() == [[10, 10, 10, 11], [107, 107, 108, 111]]
    assert torch.equal(batch["clean_depth"], batch["depth"] + 20)
    assert batch["history_padding"].tolist() == [[True, True, False, False], [False] * 4]
    assert batch["vision_padding"].tolist() == [[True, True, True, False], [True, True, False, False]]

    # A start on the reset row itself has no history from the preceding episode.
    draws = iter((torch.tensor([0, 0]), torch.tensor([[3], [3]])))
    reset_batch = replay.sample_causal(4, 4, 3)
    assert reset_batch["actor_obs"][..., 0].tolist() == [[10] * 4] * 2
    assert reset_batch["pre_action"][..., 0].tolist() == [[0] * 4] * 2
    assert reset_batch["depth"][..., 0, 0].tolist() == [[10] * 4] * 2
    assert reset_batch["history_padding"].tolist() == [[True, True, True, False]] * 2


def test_policy_sampling_without_camera_pads_first_frame():
    row = _transition(1)
    replay = ReplayBuffer(row.schema(), 1, 1)
    row.actor_obs.fill_(3)
    row.pre_action.fill_(4)
    replay.insert(row)
    sample = replay.sample_causal(4, 0, 1)
    assert sample["actor_obs"][..., 0].tolist() == [[3] * 4]
    assert sample["pre_action"][..., 0].tolist() == [[4] * 4]
    assert sample["history_padding"].tolist() == [[True, True, True, False]]
    assert "depth" not in sample


def test_collector_aligns_contacts_and_previous_flags_with_input_observation():
    from types import SimpleNamespace

    from world_model.runners.replay_collector import ReplayCollector

    def observation(value):
        return dict(
            actor=torch.full((3, 75), float(value)),
            goal=dict(record=(torch.arange(6, dtype=torch.float32) + value + 1).repeat(3, 1)),
            vision=dict(depth=torch.full((3, 1, 2, 2), float(value)), depth_clean=torch.zeros(3, 1, 2, 2)),
            world_model=dict(
                state=torch.full((3, 59), float(value)),
                foot_contact=torch.full((3, 2), value + 1.0),
                foot_contact_force=torch.full((3, 2, 3), value + 2.0),
            ),
        )

    class Env:
        def __init__(self):
            self.unwrapped = self
            cfg = SimpleNamespace(asset_name="robot", joint_names=[".*"], preserve_order=True)
            self.action_manager = SimpleNamespace(
                action=torch.full((3, 23), -5.0), get_term=lambda name: SimpleNamespace(cfg=cfg)
            )
            self.scene = {"robot": SimpleNamespace(find_joints=lambda *args, **kwargs: (list(reversed(range(23))), []))}
            self.parkour_foot_friction = torch.full((3, 1), 0.75)
            self.parkour_com_offset = torch.tensor([[0.01, 0.02, 0.03]]).repeat(3, 1)
            self.encoder_bias = torch.arange(23, dtype=torch.float32).repeat(3, 1) / 1000
            self.obs_buf = observation(0)
            self.terminated = torch.zeros(3, dtype=torch.bool)
            self.truncated = torch.zeros(3, dtype=torch.bool)
            self.step_count = 0

        def step(self, action):
            self.step_count += 1
            self.action_manager.action.copy_(action)
            self.terminated[0] = self.step_count == 1
            self.truncated[2] = self.step_count == 1
            done = self.terminated | self.truncated
            self.action_manager.action[done] = 0
            next_obs = observation(2 * self.step_count)
            for name in ("foot_contact", "foot_contact_force"):
                contact = self.obs_buf["world_model"][name]
                contact.copy_(next_obs["world_model"][name])
                contact[done] = 0
                next_obs["world_model"][name] = contact
            self.obs_buf = next_obs
            return next_obs, None, self.terminated, self.truncated, {"final_obs": observation(10)}

    env = Env()
    collector = ReplayCollector(env, 3)
    obs, _, terminated, truncated, _ = collector.step(env.obs_buf, torch.ones(3, 23))
    assert terminated.tolist() == [True, False, False]
    assert truncated.tolist() == [False, False, True]
    with pytest.raises(RuntimeError, match="replay buffer does not contain a full sequence"):
        collector.replay_buffer.sample(2, 4, v_frame=3, v_stride=1)
    obs, *_ = collector.step(obs, torch.full((3, 23), 2.0))
    collector.step(obs, torch.full((3, 23), 3.0))
    rows = collector.replay_buffer._storage
    assert rows["state"][:, :, 0].tolist() == [[0, 2, 4]] * 3
    assert rows["actor_obs"].shape[-1] == 52
    assert rows["goal_record"][:, 0].tolist() == [[1, 2, 3, 4]] * 3
    assert rows["pre_action"][:, :, 0].tolist() == [[-5, 0, 2], [-5, 1, 2], [-5, 0, 2]]
    assert rows["action"][:, :, 0].tolist() == [[1, 2, 3]] * 3
    expected_ctx = torch.tensor([0.75, 0.01, 0.02, 0.03, 0.022])
    torch.testing.assert_close(rows["sim_ctx"][:, 0, :5], expected_ctx.expand(3, -1))
    assert rows["foot_contact"][:, :, 0].tolist() == [[1, 0, 5], [1, 3, 5], [1, 0, 5]]
    assert rows["foot_contact_force"][:, :, 0, 0].tolist() == [[2, 0, 6], [2, 4, 6], [2, 0, 6]]
    assert rows["terminated"].tolist() == [[False, True, False], [False] * 3, [False] * 3]
    assert rows["truncated"].tolist() == [[False] * 3, [False] * 3, [False, True, False]]

    # Only the uninterrupted environment can furnish a full three-row window.
    batch = collector.replay_buffer.sample(3, 4, v_frame=3, v_stride=1)
    assert batch["foot_contact_force"][..., 0, 0].tolist() == [[2, 4, 6]] * 4
    assert batch["depth"][..., 0, 0].tolist() == [[[0, 0, 0], [0, 0, 2], [0, 2, 4]]] * 4
