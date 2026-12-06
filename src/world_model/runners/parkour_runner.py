"""Collect Parkour replay and train the visual world model and policy."""

from __future__ import annotations

import math
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from world_model.envs import ParkourImaginationEnv
from world_model.envs.task_reader import ParkourTaskReader
from world_model.kinematics import ForwardKinematics
from world_model.learners import DepthLearner, DiscriminatorLearner, PolicyLearner, WorldModelLearner
from world_model.models import MLP
from world_model.modules import Discriminator, VisionDynamics
from world_model.storage import AMPReplayBuffer, ExpertTransitions, NoValidSequenceError, ReplayBuffer, Transition
from world_model.utils.amp_features import AMPFeatures
from world_model.utils.logger import TrainingLogger
from world_model.utils.proprio_noise import add_proprio_noise, proprio_noise_bounds
from z_parkour.tasks.parkour.rl_cfg import ParkourRunnerCfg

from .vision_policy import advance_history, build_vision_policy


class ParkourRunner:
    """Own live policy histories, replay collection and training updates."""

    def __init__(self, env, cfg: ParkourRunnerCfg | None = None) -> None:
        cfg = ParkourRunnerCfg() if cfg is None else cfg
        model, policy, depth, amp = cfg.world_model, cfg.policy, cfg.depth, cfg.discriminator
        if min(cfg.history_length, depth.history_length, depth.history_stride, model.horizon, model.batch_size) < 1:
            raise ValueError("History, stride, horizon and batch settings must be positive.")
        if cfg.replay_capacity <= model.horizon:
            raise ValueError("Replay must hold at least world_model.horizon + 1 control steps.")
        training_counts = (
            cfg.max_iterations,
            cfg.num_steps_per_env,
            cfg.log_interval,
            cfg.save_interval,
            policy.batch_size,
            amp.batch_size,
            amp.num_batches,
        )
        if min(training_counts) < 1 or cfg.world_model_only_updates < 0:
            raise ValueError("Training counts must be positive and the model-only update count nonnegative.")
        if cfg.warmup_steps < 0:
            raise ValueError("Replay warmup steps must be nonnegative.")
        if not math.isfinite(cfg.replay_ratio) or cfg.replay_ratio <= 0:
            raise ValueError("The replay ratio must be finite and positive.")
        if not math.isfinite(cfg.action_noise) or cfg.action_noise < 0:
            raise ValueError("Action noise must be finite and nonnegative.")
        if not 0 <= policy.touchdown_cutoff < 1:
            raise ValueError("The touchdown threshold must be in [0, 1).")

        self.env = env
        self.cfg = cfg
        self.reader = ParkourTaskReader(env)
        self.iteration = 0
        self.total_steps = 0
        self.model_updates = 0
        self._update_credit = 0.0
        self.replay_buffer: ReplayBuffer | None = None
        self._observations = None
        self._previous_dones: tuple[torch.Tensor, torch.Tensor] | None = None
        self._actor_history: torch.Tensor | None = None
        self._action_history: torch.Tensor | None = None
        self._depth_history: torch.Tensor | None = None
        self._depth_span = 1 + (depth.history_length - 1) * depth.history_stride

        task = env.unwrapped
        task_cfg = task.cfg
        dynamics = self.reader.build_dynamics(latent_dim=depth.latent_dim, hidden_dims=model.hidden_dims)
        assert isinstance(dynamics, VisionDynamics)
        reference = dynamics.action_scale
        replay_device = torch.device(cfg.replay_device)
        if replay_device.type == "cuda" and replay_device.index is None and reference.is_cuda:
            replay_device = reference.device
        self.replay_device = replay_device
        self._proprio_noise_bounds = proprio_noise_bounds(cfg.proprio_noise, reference)
        self.actor, self.depth_model = build_vision_policy(cfg, task)
        self.depth_learner = DepthLearner(
            self.depth_model, learning_rate=depth.learning_rate, consistency_weight=depth.consistency_weight
        )
        self.world_model_learner = WorldModelLearner(
            dynamics,
            depth_model=self.depth_model,
            learning_rate=model.learning_rate,
            max_grad_norm=model.max_grad_norm,
            contact_weight=model.contact_weight,
            force_weight=model.force_weight,
            latent_weight=model.latent_weight,
            force_scale=model.force_scale,
            impact_threshold=model.impact_threshold,
            nominal_root_position_error=model.nominal_root_position_error,
            nominal_root_orientation_error=model.nominal_root_orientation_error,
            nominal_joint_position_error=model.nominal_joint_position_error,
            nominal_root_velocity_error=model.nominal_root_velocity_error,
            nominal_root_angular_velocity_error=model.nominal_root_angular_velocity_error,
            nominal_joint_velocity_error=model.nominal_joint_velocity_error,
        )

        reward_bodies = tuple(dict.fromkeys((task_cfg.root_link_name, task_cfg.anchor_link_name, *task_cfg.foot_links)))
        if amp.enabled:
            reward_bodies = tuple(dict.fromkeys((*reward_bodies, *task_cfg.amp_body_names)))
        fk = ForwardKinematics(
            self.reader.load_robot_model(reward_bodies), dtype=reference.dtype, device=reference.device
        )
        self.amp_features = None
        self.amp_replay = None
        self.expert = None
        self.discriminator_learner = None
        if amp.enabled:
            self._build_amp(fk, reference)

        generator = task.scene.terrain.cfg.terrain_generator
        border = generator.border_width - task_cfg.terminations.terrain_out_bound.params["distance_buffer"]
        width, length = generator.size
        critic_dims = policy.critic_hidden_dims
        use_critic = critic_dims is not None
        goal_command = task.command_manager.get_term("base_velocity")
        self.imagination = ParkourImaginationEnv(
            dynamics,
            self.depth_model,
            fk,
            self.reader.build_rewards(fk),
            goal_command.cfg,
            self.reader.default_joint_pos(),
            self.reader.default_joint_vel(),
            orientation_limit=task_cfg.terminations.bad_orientation.params["limit_angle"],
            terrain_half_extent=(generator.num_rows * width / 2 + border, generator.num_cols * length / 2 + border),
            candidate_goals_w=goal_command.candidate_goals_w,
            termination_softness=policy.termination_softness,
            min_root_clearance=policy.min_root_clearance,
            min_hole_clearance=policy.min_hole_clearance,
            proprio_noise_bounds=self._proprio_noise_bounds,
            include_critic=use_critic,
            touchdown_cutoff=policy.touchdown_cutoff if use_critic and policy.touchdown_cutoff > 0 else None,
            amp_features=self.amp_features,
            discriminator=self.discriminator_learner,
            amp_frame_stride=amp.frame_stride,
            task_reward_weight=amp.task_reward_weight,
        )
        critic = (
            MLP(self.imagination.critic_input_dim, 1, critic_dims).to(reference) if critic_dims is not None else None
        )
        self.policy_learner = PolicyLearner(
            self.actor,
            self.imagination,
            policy.horizon,
            critic=critic,
            learning_rate=policy.learning_rate,
            critic_learning_rate=policy.critic_learning_rate,
            gamma=policy.gamma,
            gae_lambda=policy.gae_lambda,
            max_grad_norm=policy.max_grad_norm,
        )

    def _build_amp(self, fk: ForwardKinematics, reference: torch.Tensor) -> None:
        task = self.env.unwrapped
        cfg = self.cfg
        amp = cfg.discriminator
        self.amp_features = AMPFeatures(fk, task.cfg.anchor_link_name, task.cfg.amp_body_names)
        self.amp_replay = AMPReplayBuffer(
            self.amp_features.observation_dim,
            amp.replay_capacity,
            self.replay_device,
            num_frames=amp.num_frames,
            frame_stride=amp.frame_stride,
        )
        if self.amp_replay.window_length - 1 > cfg.replay_capacity:
            raise ValueError("Replay must hold the AMP history required for imagined rollout starts.")
        motion = task.event_manager.get_term_cfg("reset_from_expert").params
        self.expert = ExpertTransitions(
            motion["motion_file"],
            self.amp_features.body_names,
            self.amp_features.anchor_name,
            control_dt=task.step_dt,
            num_frames=amp.num_frames,
            frame_stride=amp.frame_stride,
            device=reference.device,
            exclude_motion_names=motion["exclude_motion_names"],
        )
        discriminator = Discriminator(self.amp_features.observation_dim, amp.num_frames, amp.hidden_dims).to(reference)
        self.discriminator_learner = DiscriminatorLearner(
            discriminator,
            learning_rate=amp.learning_rate,
            gradient_penalty=amp.gradient_penalty,
            trunk_weight_decay=amp.trunk_weight_decay,
            head_weight_decay=amp.head_weight_decay,
            reward_coef=amp.reward_coef,
        )

    @torch.no_grad()
    def step(self):
        """Run the visual policy for one simulator step and append its replay row."""
        if self._observations is None:
            self._observations, _ = self.env.reset()
        fields = self.reader.replay_observations(self._observations)
        command = self._observations["goal"]["velocity"].clone()
        done = None if self._previous_dones is None else self._previous_dones[0] | self._previous_dones[1]
        actor_frame = add_proprio_noise(fields["actor_obs"], self._proprio_noise_bounds)
        actor_obs = advance_history(self._actor_history, actor_frame, self.cfg.history_length, done)
        pre_action = advance_history(self._action_history, fields["pre_action"], self.cfg.history_length, done)
        depth = advance_history(self._depth_history, fields["depth"][:, 0], self._depth_span, done)

        self.actor.train()
        self.depth_model.eval()
        self.actor.update_normalization(actor_obs, pre_action, command)
        latent = self.depth_model.encode(depth[:, :: self.cfg.depth.history_stride])
        action = self.actor(actor_obs, pre_action, command, latent)
        if self.cfg.action_noise:
            action = action + self.cfg.action_noise * torch.randn_like(action)

        result = self._step_and_store(fields, action)
        self._actor_history, self._action_history, self._depth_history = actor_obs, pre_action, depth
        return result

    def _step_and_store(self, fields: dict[str, torch.Tensor], action: torch.Tensor):
        sim_ctx = self.reader.sim_context()
        saved_action = action.clone()
        result = self.env.step(action)
        self._observations, _, terminated, truncated, _ = result
        previous = self._previous_dones
        # The following row carries the reset boundary. Isaac Lab reuses these buffers.
        self._previous_dones = terminated.clone(), truncated.clone()
        if previous is None:
            previous = torch.zeros_like(terminated), torch.zeros_like(truncated)
        transition = Transition(
            **fields,
            action=saved_action,
            sim_ctx=sim_ctx,
            terminated=previous[0],
            truncated=previous[1],
        )
        if self.replay_buffer is None:
            self.replay_buffer = ReplayBuffer(
                transition.schema(), self.cfg.replay_capacity, action.shape[0], self.replay_device
            )
        self.replay_buffer.insert(transition)
        if self.amp_replay is not None:
            assert self.amp_features is not None
            self.amp_replay.insert(
                self.amp_features(transition.state), self._previous_dones[0] | self._previous_dones[1]
            )
        self.world_model_learner.update_normalization(transition.state, transition.action)
        self.total_steps += action.shape[0]
        return result

    def update_models(self) -> dict[str, torch.Tensor]:
        """Train depth reconstruction and multi-step visual dynamics from replay."""
        replay = self._require_replay()
        model, depth = self.cfg.world_model, self.cfg.depth
        batch = replay.sample(
            model.horizon + 1,
            model.batch_size,
            keys=("state", "action", "sim_ctx", "foot_contact", "foot_contact_force", "depth", "clean_depth"),
            v_frame=depth.history_length,
            v_stride=depth.history_stride,
        )
        depth_metrics = self.depth_learner.update(batch)
        model_metrics = self.world_model_learner.update(batch)
        return depth_metrics | model_metrics

    def update_discriminator(
        self, batch_size: int | None = None, num_batches: int | None = None
    ) -> dict[str, torch.Tensor]:
        """Fit AMP on expert windows and windows collected from the live policy."""
        if self.discriminator_learner is None:
            raise RuntimeError("Enable AMP to update the discriminator.")
        assert self.expert is not None and self.amp_replay is not None
        amp = self.cfg.discriminator
        batch_size = amp.batch_size if batch_size is None else batch_size
        num_batches = amp.num_batches if num_batches is None else num_batches
        metrics = self.discriminator_learner.update(self.expert, self.amp_replay, batch_size, num_batches)
        return {f"amp_{name}": value for name, value in metrics.items()}

    def update_policy(self) -> dict[str, torch.Tensor]:
        """Run BPTT with frozen depth, dynamics, and AMP parameters."""
        starts = self._require_replay().sample_causal(
            self.cfg.history_length,
            self.cfg.depth.history_length,
            self.cfg.depth.history_stride,
            state_history_length=self.imagination.amp_history_length,
            batch_size=self.cfg.policy.batch_size,
        )
        modules = (self.imagination.dynamics, self.depth_model)
        training = tuple(module.training for module in modules)
        parameters = tuple(parameter for module in modules for parameter in module.parameters())
        trainable = tuple(parameter.requires_grad for parameter in parameters)
        for module in modules:
            module.eval().requires_grad_(False)
        try:
            amp_frozen = (
                self.discriminator_learner.frozen() if self.discriminator_learner is not None else nullcontext()
            )
            with amp_frozen:
                return self.policy_learner.update(starts)
        finally:
            for module, mode in zip(modules, training, strict=True):
                module.train(mode)
            for parameter, requires_grad in zip(parameters, trainable, strict=True):
                parameter.requires_grad_(requires_grad)

    def _require_replay(self) -> ReplayBuffer:
        if self.replay_buffer is None:
            raise RuntimeError("Collect simulator steps before training.")
        return self.replay_buffer

    def run(self, log_dir: Path | str) -> Path:
        """Warm up replay, then train for max_iterations collection blocks."""
        from torch.utils.tensorboard import SummaryWriter

        cfg = self.cfg
        log_dir = Path(log_dir)
        device = self.imagination.dynamics.action_scale.device
        num_envs = self.env.unwrapped.action_manager.action.shape[0]
        model = cfg.world_model
        warmup = min(max(cfg.warmup_steps, model.horizon + 1), cfg.replay_capacity)
        filled = 0 if self.replay_buffer is None else self.replay_buffer.num_transitions
        end_iteration = self.iteration + cfg.max_iterations
        updates_per_iteration = cfg.replay_ratio * num_envs * cfg.num_steps_per_env / (model.batch_size * model.horizon)
        with SummaryWriter(str(log_dir), flush_secs=10) as writer:
            logger = TrainingLogger(writer, log_dir.name, num_envs, device)
            if filled < warmup:
                print(f"[Parkour] Filling replay with {warmup - filled} simulator steps", flush=True)
                self._collect(warmup - filled, logger)
            while self.iteration < end_iteration:
                self._collect(cfg.num_steps_per_env, logger)
                self._update_credit += updates_per_iteration
                updates = int(self._update_credit)
                self._update_credit -= updates
                for _ in range(updates):
                    if not self._train_update(logger):
                        break
                self.iteration += 1
                final = self.iteration == end_iteration
                if self.iteration % cfg.log_interval == 0 or final:
                    phase = (
                        "World model warmup"
                        if cfg.world_model_only_updates and self.model_updates <= cfg.world_model_only_updates
                        else "Joint training"
                    )
                    logger.log(self.iteration, end_iteration, self.total_steps, self.model_updates, phase)
                if self.iteration % cfg.save_interval == 0 or final:
                    checkpoint_path = log_dir / f"model_{self.iteration}.pt"
                    self.save(checkpoint_path)
        return checkpoint_path

    def _collect(self, steps: int, logger: TrainingLogger) -> None:
        start = perf_counter()
        for _ in range(steps):
            _, reward, terminated, truncated, extras = self.step()
            logger.process_env_step(reward, terminated | truncated, extras)
        logger.times["collection"] += self._elapsed(start)

    def _train_update(self, logger: TrainingLogger) -> bool:
        start = perf_counter()
        try:
            logger.process_update("world_model", self.update_models())
        except NoValidSequenceError:
            logger.times["world_model"] += self._elapsed(start)
            logger.metrics["Replay/no_valid_sequence"].append(1.0)
            return False
        logger.times["world_model"] += self._elapsed(start)
        self.model_updates += 1
        if self.amp_replay is not None and self.amp_replay.size:
            start = perf_counter()
            metrics = self.update_discriminator()
            logger.process_update("amp", {name.removeprefix("amp_"): value for name, value in metrics.items()})
            logger.times["discriminator"] += self._elapsed(start)
        if self.model_updates > self.cfg.world_model_only_updates:
            start = perf_counter()
            logger.process_update("policy", self.update_policy())
            logger.times["policy"] += self._elapsed(start)
        return True

    def _elapsed(self, start: float) -> float:
        device = self.imagination.dynamics.action_scale.device
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return perf_counter() - start

    def _checkpoint_components(self) -> tuple[dict[str, torch.nn.Module], dict[str, list[torch.optim.Optimizer]]]:
        models = {"actor": self.actor, "depth": self.depth_model, "dynamics": self.imagination.dynamics}
        optimizers = {
            "actor": self.policy_learner.actor_optimizers,
            "depth": self.depth_learner.optimizers,
            "dynamics": self.world_model_learner.optimizers,
        }
        if self.policy_learner.critic is not None:
            models["critic"] = self.policy_learner.critic
            optimizers["critic"] = self.policy_learner.critic_optimizers
        if self.discriminator_learner is not None:
            learner = self.discriminator_learner
            models.update(discriminator=learner.discriminator, discriminator_normalizer=learner.normalizer)
            optimizers["discriminator"] = [learner.optimizer]
        return models, optimizers

    def save(self, path: Path | str) -> None:
        """Save the networks, optimizer states, and training counters atomically."""
        models, optimizers = self._checkpoint_components()
        task = self.env.unwrapped
        spec = getattr(task, "spec", None)
        checkpoint = {
            "format_version": 2,
            "task": spec.id if spec is not None else None,
            "iteration": self.iteration,
            "total_steps": self.total_steps,
            "model_updates": self.model_updates,
            "update_credit": self._update_credit,
            "joint_names": list(self.reader.joint_names),
            "depth_shape": list(self.depth_model.depth_shape),
            "history_length": self.cfg.history_length,
            "depth_history_stride": self.cfg.depth.history_stride,
            "amp_frame_stride": self.cfg.discriminator.frame_stride,
            "control_dt": task.step_dt,
            "decimation": task.cfg.decimation,
            "models": {name: model.state_dict() for name, model in models.items()},
            "optimizers": {name: [opt.state_dict() for opt in group] for name, group in optimizers.items()},
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as staging:
            temporary = Path(staging) / path.name
            torch.save(checkpoint, temporary)
            temporary.replace(path)

    def load(self, checkpoint: dict) -> None:
        """Restore a checkpoint before collecting fresh replay from the simulator."""
        if self.replay_buffer is not None:
            raise RuntimeError("Load a checkpoint before collecting simulator steps.")
        if checkpoint["format_version"] != 2 or tuple(checkpoint["joint_names"]) != self.reader.joint_names:
            raise ValueError("The checkpoint format and policy joint order must match the runner.")
        if tuple(checkpoint["depth_shape"]) != self.depth_model.depth_shape:
            raise ValueError("The checkpoint depth stack shape must match the runner.")
        task = self.env.unwrapped
        if not math.isclose(checkpoint["control_dt"], task.step_dt) or checkpoint["decimation"] != task.cfg.decimation:
            raise ValueError("The checkpoint control step and decimation must match the training task.")
        models, optimizers = self._checkpoint_components()
        if models.keys() != checkpoint["models"].keys() or optimizers.keys() != checkpoint["optimizers"].keys():
            raise ValueError("The checkpoint's critic and AMP settings must match the runner.")
        if (
            self.cfg.history_length != checkpoint["history_length"]
            or self.cfg.depth.history_stride != checkpoint["depth_history_stride"]
            or self.cfg.discriminator.frame_stride != checkpoint["amp_frame_stride"]
        ):
            raise ValueError("The checkpoint's history length, depth stride, and AMP frame stride must match.")
        dynamics = self.imagination.dynamics
        for name in ("action_scale", "action_offset", "sim_context_scale", "sim_context_midpoint"):
            current = getattr(dynamics, name)
            if not torch.equal(current, checkpoint["models"]["dynamics"][name].to(current)):
                raise ValueError(f"The checkpoint's {name} must match the training task.")
        for name, model in models.items():
            model.load_state_dict(checkpoint["models"][name])
        for name, group in optimizers.items():
            for optimizer, state in zip(group, checkpoint["optimizers"][name], strict=True):
                group_settings = [
                    {key: params[key] for key in ("lr", "weight_decay") if key in params}
                    for params in optimizer.param_groups
                ]
                optimizer.load_state_dict(state)
                for params, settings in zip(optimizer.param_groups, group_settings, strict=True):
                    params.update(settings)
        self.iteration = checkpoint["iteration"]
        self.total_steps = checkpoint["total_steps"]
        self.model_updates = checkpoint["model_updates"]
        self._update_credit = checkpoint["update_credit"]
