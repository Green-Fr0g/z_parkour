"""Regression tests for the standalone world-model networks."""

import math

import torch
from tensordict import TensorDict
from torch import nn

from world_model.envs import ParkourImaginationEnv
from world_model.kinematics import ForwardKinematics
from world_model.kinematics.robot_model import Hinge, Link, RobotModel
from world_model.learners import WorldModelLearner
from world_model.models import MLP, EmpiricalNormalization
from world_model.modules import (
    DepthAutoencoder,
    Discriminator,
    Dynamics,
    DynamicsOutput,
    TerrainContact,
    VisionDynamics,
    VisionVelocityActor,
)
from z_parkour.tasks.parkour.mdp.commands import ParkourGoalCommandCfg
from z_parkour.tasks.parkour.terrains.heightmap import TerrainHeightMap


def test_mlp_layer_norm_is_optional_and_applies_only_to_hidden_layers():
    default = MLP(4, 2, (8, 6), activation="gelu")
    normalized = MLP(4, 2, (8, 6), activation="gelu", layer_norm=True)
    assert [type(layer) for layer in default] == [nn.Linear, nn.GELU, nn.Linear, nn.GELU, nn.Linear]
    assert [type(layer) for layer in normalized] == [
        nn.Linear,
        nn.LayerNorm,
        nn.GELU,
        nn.Linear,
        nn.LayerNorm,
        nn.GELU,
        nn.Linear,
    ]
    assert normalized[1].normalized_shape == (8,)
    assert normalized[4].normalized_shape == (6,)
    gains = (1.0, 0.0, 2.0, 0.0, 3.0)
    normalized.init_weights(gains)
    for layer, gain in zip((normalized[0], normalized[3], normalized[-1]), gains[::2], strict=True):
        weight = layer.weight
        if layer.out_features > layer.in_features:
            weight = weight.mT
        gram = weight @ weight.mT
        torch.testing.assert_close(gram, torch.eye(gram.shape[0]) * gain**2, atol=1e-5, rtol=1e-5)
    assert normalized(torch.randn(3, 5, 4)).shape == (3, 5, 2)


def test_empirical_normalization_merges_batches_and_freezes_in_eval():
    samples = torch.arange(24, dtype=torch.float32).reshape(3, 4, 2)
    normalizer = EmpiricalNormalization(2)
    normalizer.update(samples[:1])
    normalizer.update(samples[1:])
    normalizer.update(samples[:0])
    normalizer.eval()
    normalizer.update(torch.zeros_like(samples))

    flat = samples.flatten(0, 1)
    assert normalizer.count.item() == len(flat)
    torch.testing.assert_close(normalizer.mean, flat.mean(dim=0))
    torch.testing.assert_close(normalizer.std, flat.std(dim=0, correction=0))
    torch.testing.assert_close(normalizer.inverse(normalizer(samples)), samples)


def test_discriminator_scores_windows_and_penalizes_the_input_gradient():
    discriminator = Discriminator(2, hidden_dims=(4,))
    windows = torch.ones(3, 2, 2)
    with torch.no_grad():
        discriminator.trunk[0].weight.fill_(0.25)
        discriminator.trunk[0].bias.zero_()
        discriminator.head.weight.fill_(1.0)
        discriminator.head.bias.zero_()
    torch.testing.assert_close(discriminator(windows), torch.full((3, 1), 4.0))
    penalty = discriminator.gradient_penalty(windows, 2.0)
    torch.testing.assert_close(penalty, torch.tensor(8.0))
    penalty.backward()
    assert discriminator.head.weight.grad.abs().sum() > 0


def test_dynamics_integrates_velocity_deltas_and_rotates_force_into_world_axes():
    model = Dynamics(torch.tensor([2.0]), torch.tensor([0.5]), 0.02, 4, num_feet=1, hidden_dims=())
    with torch.no_grad():
        model.network[-1].weight.zero_()
        # Local velocity increment, angular increment, joint increment, contact, force.
        model.network[-1].bias.copy_(torch.tensor([1, 0, 0, 0, 0, 2, 3, 0.4, 4, 0, 5]))
    yaw = math.pi / 2
    state = torch.tensor([0.0, 0, 1, 0, 0, math.sin(yaw / 2), math.cos(yaw / 2), 1, 2, 0, 0, 0, 0, 0, 2])
    action = torch.tensor([1.0])
    sim_ctx = torch.tensor([0.75, 0, 0, 0, 0.25])
    torch.testing.assert_close(model.process_action(action), torch.tensor([2.5]))
    model.update_normalization(state, action)
    torch.testing.assert_close(model.action_normalizer.mean, torch.tensor([2.5]))
    result = model(state, action, sim_ctx)
    next_yaw = yaw + 0.625 * 2 * 0.02
    expected_state = torch.tensor(
        [0.04, 0.0125, 1, 0, 0, math.sin(next_yaw / 2), math.cos(next_yaw / 2), 1.0775, 2, 1, 0, 0, 0, 2, 5]
    )
    torch.testing.assert_close(result.next_state, expected_state)
    torch.testing.assert_close(result.foot_contact_logits, torch.tensor([0.4]))
    torch.testing.assert_close(result.foot_contact_force, torch.tensor([[0.0, 4, 5]]))


def test_dynamics_rollout_gradients_through_earlier_actions():
    model = Dynamics(torch.ones(2), torch.zeros(2), 0.02, 4, terrain_feature_dim=3, hidden_dims=())
    with torch.no_grad():
        model.network[-1].weight.fill_(0.05)
        model.network[-1].bias.zero_()
    state = torch.zeros(2, 3, 17)
    state[..., 6] = 1
    action = torch.zeros(2, 3, 2, requires_grad=True)
    sim_ctx = torch.zeros(2, 3, 6)
    terrain = torch.zeros(2, 3, 3)
    model.update_normalization(state, action)
    first = model(state, action, sim_ctx, terrain)
    second = model(first.next_state, torch.zeros_like(action), sim_ctx, terrain)
    second.next_state[..., 0].sum().backward()

    assert model.action_normalizer.count.item() == 6
    assert action.grad.isfinite().all()
    assert action.grad.abs().sum() > 0


def test_terrain_contact_corrects_velocity_from_the_sole_wrench():
    zero = torch.zeros(3, dtype=torch.float64)
    foot = Link(
        "root",
        torch.tensor([0.2, 0.0, -1.0], dtype=torch.float64),
        torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float64),
        Hinge("ankle", torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64), zero, (-1.0, 1.0)),
    )
    fk = ForwardKinematics(RobotModel("root", {"foot": foot}, ("ankle",), ("foot",)))

    def flat_terrain(xy):
        height = torch.zeros_like(xy[..., 0])
        return height, torch.ones_like(height, dtype=torch.bool)

    sole = torch.tensor([[0.0, -0.05, 0.0], [0.2, 0.05, 0.0]])
    contact = TerrainContact(fk, ("foot",), flat_terrain, sole)
    model = Dynamics(torch.ones(1), torch.zeros(1), 0.02, 4, num_feet=1, terrain_contact=contact, hidden_dims=())
    with torch.no_grad():
        model.network[-1].bias[-49:].copy_(torch.eye(7).flatten())
        model.network[-1].bias[7] = 1.0

    state = torch.zeros(3, 15)
    state[:, 6] = 1.0
    state[:, 2] = torch.tensor([1.0, 2.0, 1.08])
    state[2, 10] = -4.0  # The foot reaches the surface during this control step.
    action = torch.zeros(3, 1)
    context = torch.zeros(3, 5)
    context[:, 0] = 0.75
    result = model(state, action, context)
    force = result.foot_contact_force[0, 0, 2]
    load_probability = result.foot_contact_logits.sigmoid()
    expected_load = torch.tensor(4.0).sigmoid() * torch.tensor(1.0).sigmoid()
    torch.testing.assert_close(load_probability[[0, 2], 0], expected_load.expand(2))
    torch.testing.assert_close(load_probability[1, 0], torch.tensor(1e-5))
    torch.testing.assert_close(force, 100.0 * expected_load * math.log(2.0))
    assert result.foot_contact_force[1].abs().amax() < 1e-5
    torch.testing.assert_close(result.foot_contact_force[2, 0, 2], force)
    torch.testing.assert_close(result.next_state[0, 10], force / 350.0)
    torch.testing.assert_close(result.next_state[0, 12], -0.3 * force / 100.0)
    torch.testing.assert_close(result.next_state[0, 14], -0.1 * force / 50.0)
    contact_loss = nn.functional.binary_cross_entropy_with_logits(
        result.foot_contact_logits[0], torch.ones_like(result.foot_contact_logits[0])
    )
    assert torch.autograd.grad(contact_loss, model.network[-1].bias, retain_graph=True)[0][7] < 0
    assert torch.autograd.grad(force, model.network[-1].bias, retain_graph=True)[0][7] > 0

    successor = model(result.next_state, action, context)
    learner = WorldModelLearner(model)
    loss = learner._state_losses(successor.next_state, state)["joint_velocity_loss"]
    loss.backward()
    force_magnitude_grad = model.network[-1].bias.grad[8]
    assert force_magnitude_grad.isfinite() and force_magnitude_grad.abs() > 0


def test_imagined_gap_termination_uses_nearby_terrain_above_the_gap_floor():
    heights = torch.zeros(101, 101)
    heights[42:59] = -0.5
    height_map = TerrainHeightMap(
        heights,
        torch.ones_like(heights, dtype=torch.bool),
        (-2.0, -2.0),
        0.04,
        gap_tiles=((-2.0, 2.0, -2.0, 2.0, 0.0),),
    )
    edge = torch.tensor([[0.33, 0.0]])
    assert -0.5 < height_map.query(edge)[0].item() < 0.0
    assert height_map.query_nearest(edge)[0].item() == -0.5

    fk = ForwardKinematics(RobotModel("root", {}, ("joint",), ("root",)))
    sole = torch.tensor([[-0.05, 0.0, 0.0], [0.05, 0.0, 0.0]])
    terrain = TerrainContact(
        fk,
        ("root",),
        height_map.query,
        sole,
        nearest_height_query=height_map.query_nearest,
        hole_clearance=height_map.hole_clearance,
    )
    dynamics = VisionDynamics(
        torch.ones(1), torch.zeros(1), 0.02, 4, num_feet=1, terrain_contact=terrain, latent_dim=4, hidden_dims=()
    )
    imagination = ParkourImaginationEnv(
        dynamics,
        DepthAutoencoder(1, (4, 4), 4),
        fk,
        None,
        ParkourGoalCommandCfg(),
        torch.zeros(1),
        torch.zeros(1),
        orientation_limit=1.0,
        terrain_half_extent=(10.0, 10.0),
        candidate_goals_w=torch.zeros(1, 1, 1, 3),
        include_critic=True,
    )
    state = torch.zeros(2, 15)
    state[:, 2] = torch.tensor([0.75, 0.25])
    state[:, 6] = 1.0
    state.requires_grad_()
    root, nearby = terrain.root_clearances(state)
    torch.testing.assert_close(root, torch.tensor([1.25, 0.75]))
    torch.testing.assert_close(nearby, torch.tensor([0.75, 0.25]))
    termination = imagination._termination(state, torch.full((2,), -1.0))
    assert termination[0] < 1e-4 and termination[1] > 0.9
    gradient = torch.autograd.grad(termination[1], state)[0]
    assert gradient.isfinite().all() and gradient[1, 2] < 0
    assert terrain.critic_features(state).shape == (2, terrain.critic_feature_dim)


def test_world_model_state_loss_weights_six_groups_by_channel_count():
    model = Dynamics(torch.ones(2), torch.zeros(2), 0.02, 4, hidden_dims=())
    learner = WorldModelLearner(model)
    target = torch.zeros(1, 1, 17)
    target[..., 6] = 1.0
    state = target.clone()
    state[..., :3] = 0.01
    state[..., 5] = 1.0
    state[..., 6] = 0.0
    state[..., 7:9] = 0.1
    state[..., 9:12] = 1.0
    state[..., 12:15] = math.pi
    state[..., 15:] = 3.14
    contacts = torch.zeros(1, 1, 2)
    forces = torch.full((1, 1, 2, 3), 100.0)
    labels = TensorDict(
        state=target, foot_contact=contacts, foot_contact_force=torch.zeros_like(forces), batch_size=[1, 1]
    )
    losses = learner._compute_losses(DynamicsOutput(state, contacts, forces), labels)
    # A 180-degree rotation contributes 0.5 * (4 + 4) / 0.02**2.
    expected = (3 + 4 / 0.02**2 + 2 + 3 + 3 + 2) / 22
    torch.testing.assert_close(losses["state_loss"], torch.tensor(expected))
    torch.testing.assert_close(losses["root_velocity_loss"], torch.tensor(1.0))
    torch.testing.assert_close(losses["root_angular_velocity_loss"], torch.tensor(1.0))
    torch.testing.assert_close(losses["force_loss"], torch.tensor(1.5))
    torch.testing.assert_close(losses["loss"], torch.tensor(expected + 0.5 * (math.log(2) + 1.5)))


def test_depth_autoencoder_reconstructs_stacks_with_batch_and_time_axes():
    codec = DepthAutoencoder()
    depth = torch.linspace(0, 1, 2 * 3 * 8 * 18 * 36).reshape(2, 3, 8, 18, 36)
    latent = codec.encode(depth)
    reconstructed = codec.decode(latent)

    assert latent.shape == (2, 3, 128)
    assert reconstructed.shape == depth.shape
    assert ((reconstructed >= 0) & (reconstructed <= 1)).all()
    torch.testing.assert_close(latent[0, 0], codec.encode(depth[0, 0]))
    torch.testing.assert_close(reconstructed, codec(depth))
    reconstructed.mean().backward()
    assert codec.encoder[-1].weight.grad.abs().sum() > 0


def test_visual_actor_rollout_backpropagates_through_predicted_latent():
    codec = DepthAutoencoder(depth_frames=2, image_shape=(15, 17), latent_dim=4)
    actor = VisionVelocityActor(10, 2, 3, latent_dim=4, hidden_dims=(8,))
    model = VisionDynamics(torch.ones(2), torch.zeros(2), 0.02, 4, latent_dim=4, terrain_feature_dim=1, hidden_dims=())
    depth = torch.rand(2, 2, 15, 17)
    state = torch.zeros(2, 17)
    state[:, 6] = 1
    sim_ctx = torch.zeros(2, 6)
    terrain = torch.ones(2, 1)
    actor_obs = torch.zeros(2, 3, 10)
    pre_action = torch.zeros(2, 3, 2)
    command = torch.zeros(2, 3)
    latent = codec.encode(depth)
    actor.update_normalization(actor_obs, pre_action, command)
    model.update_latent_stats(latent, latent[:, None] + 0.25)

    assert len(actor.network.experts) == 3
    with torch.no_grad():
        actor.network.gate.weight.zero_()
        actor.network.gate.bias.zero_()
        for index, expert in enumerate(actor.network.experts):
            expert[0].weight.zero_()
            expert[0].weight[:, -4:].fill_(0.25)
            expert[0].bias.fill_(1.0)
            expert[-1].weight.fill_(0.125)
            expert[-1].bias.fill_(index - 1.0)
    action = actor(actor_obs, pre_action, command, latent)
    assert action.shape == (2, 2)
    output_biases = (actor.network.gate.bias, *(expert[-1].bias for expert in actor.network.experts))
    gradients = torch.autograd.grad(action.sum(), output_biases, retain_graph=True)
    assert all(grad.isfinite().all() and grad.abs().sum() > 0 for grad in gradients)
    first = model(state, action, sim_ctx, latent, terrain)

    assert codec.decode(latent).shape == depth.shape
    assert model.latent_delta_normalizer.count.item() == 2
    torch.testing.assert_close(first.next_latent, latent)
    assert first.next_state.shape == state.shape
    assert first.foot_contact_logits.shape == (2, 2)
    assert first.foot_contact_force.shape == (2, 2, 3)

    with torch.no_grad():
        # Give the residual a known dependence on the first processed action.
        model.network[-1].weight[-4:, 10 + 2 * model.num_joints].fill_(1.0)
    first = model(state, action, sim_ctx, latent, terrain)
    following_action = actor(actor_obs, pre_action, command, first.next_latent)
    gradient = torch.autograd.grad(following_action.sum(), action)[0]
    assert gradient.isfinite().all() and gradient.abs().sum() > 0
