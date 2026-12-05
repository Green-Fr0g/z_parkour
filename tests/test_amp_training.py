"""Episode boundaries are per environment, and expert link order comes from the motion file."""

import numpy as np
import torch
from pxr import Usd

from world_model.kinematics import ForwardKinematics, load_robot_model
from world_model.learners import DiscriminatorLearner
from world_model.modules import Discriminator
from world_model.storage import AMPReplayBuffer, ExpertTransitions
from world_model.storage.amp_replay_buffer import amp_windows
from world_model.utils.amp_features import AMPFeatures
from z_parkour.tasks.parkour.config.g1_23.parkour_env_cfg import MOTION_DIR, G1_23DOFParkourEnvCfg


def test_windows_stop_at_reset_for_each_environment():
    frames = torch.arange(8).reshape(4, 2, 1)
    done = torch.zeros((4, 2), dtype=torch.bool)
    done[1, 0] = True
    done[2, 1] = True
    windows = amp_windows(frames, done, 3)
    torch.testing.assert_close(windows.squeeze(-1), torch.tensor([[1, 3, 5]]))


def test_discriminator_trains_from_replay_and_scores_with_frozen_parameters(tmp_path):
    path = tmp_path / "motion.npz"
    positions = np.zeros((5, 1, 3), dtype=np.float32)
    rotations = np.zeros((5, 1, 4), dtype=np.float32)
    rotations[..., -1] = 1
    np.savez(
        path,
        fps=50,
        body_names=["root"],
        body_positions=positions,
        body_rotations=rotations,
        body_linear_velocities=positions,
        body_angular_velocities=positions,
    )
    expert = ExpertTransitions(path, ["root"], "root", control_dt=0.02, frame_stride=2)
    replay = AMPReplayBuffer(expert.observation_dim, 8, frame_stride=2)
    for step in range(5):
        replay.insert(torch.full((1, expert.observation_dim), 0.01 * step), torch.tensor([False]))

    discriminator = Discriminator(expert.observation_dim, hidden_dims=(4,))
    with torch.no_grad():
        discriminator.trunk[0].weight.fill_(0.01)
        discriminator.trunk[0].bias.fill_(0.5)
        discriminator.head.weight.fill_(0.05)
        discriminator.head.bias.zero_()
    learner = DiscriminatorLearner(discriminator)
    initial_head = discriminator.head.weight.detach().clone()
    losses = learner.update(expert, replay, batch_size=4, num_batches=2)
    assert all(value.isfinite() for value in losses.values())
    assert not torch.equal(discriminator.head.weight, initial_head)
    assert learner.normalizer.count.item() == 32

    windows = learner.normalizer.mean.expand(1, discriminator.num_frames, -1).clone().requires_grad_()
    discriminator.zero_grad(set_to_none=True)
    with learner.frozen():
        learner.reward(windows).sum().backward()
        assert not learner.normalizer.training
    assert discriminator.training and learner.normalizer.training
    assert windows.grad.isfinite().all() and windows.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in discriminator.parameters())


def test_expert_and_gencoord_features_agree():
    cfg = G1_23DOFParkourEnvCfg()
    stage = Usd.Stage.Open(cfg.scene.robot.spawn.usd_path)
    body_names = list(dict.fromkeys([cfg.anchor_link_name, *cfg.amp_body_names]))
    model = load_robot_model(stage.GetDefaultPrim(), cfg.joint_names, body_names, root_name=cfg.root_link_name)
    fk = ForwardKinematics(model)
    features = AMPFeatures(fk, cfg.anchor_link_name, cfg.amp_body_names)
    path = MOTION_DIR / "walk_forward_loop_002__A022_from_g1_g1_23.npz"
    expert = ExpertTransitions.load_motion(
        path, 50, cfg.anchor_link_name, cfg.amp_body_names, fk.consts.device, fk.consts.dtype
    )
    with np.load(path) as clip:
        root = clip["body_names"].tolist().index(cfg.root_link_name)
        joints = [clip["dof_names"].tolist().index(name) for name in cfg.joint_names]
        state = np.concatenate(
            (
                clip["body_positions"][:8, root],
                clip["body_rotations"][:8, root],
                clip["dof_positions"][:8, joints],
                clip["body_linear_velocities"][:8, root],
                clip["body_angular_velocities"][:8, root],
                clip["dof_velocities"][:8, joints],
            ),
            axis=-1,
        )
    state = torch.from_numpy(state).to(fk.consts)
    torch.testing.assert_close(features(state), expert[:8], atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(features(state[0]), expert[0], atol=2e-5, rtol=1e-5)
