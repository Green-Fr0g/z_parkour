"""Per-environment replay storage and episode-aware transition sampling."""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch
from tensordict import TensorDict


class NoValidSequenceError(RuntimeError):
    """The replay contains no complete sequence of the requested length."""


@dataclass(frozen=True)
class FieldSpec:
    """Shape of one environment's value and its storage dtype."""

    shape: tuple[int, ...] = ()
    dtype: torch.dtype = torch.float32


@dataclass(kw_only=True, slots=True)
class Transition:
    """One control step for all environments, with the environment axis first.

    Within an episode, row t+1 supplies the successor to state[t].

    Termination flags come from the preceding step and mark the boundary into
    this row. After autoreset, state and contact observations describe the
    new episode's initial state.
    """

    # At decision step t.
    # [env, 13 + 2 * joints], world root position, xyzw rotation, joint angles, world root twist, joint rates.
    state: torch.Tensor
    # [env, 6 + 2 * joints], proprioception before adding per-step observation noise.
    actor_obs: torch.Tensor
    pre_action: torch.Tensor  # Raw action from t-1, [env, joints], zero at episode start.
    action: torch.Tensor  # Raw action for t, [env, joints].
    # [env, 7], world waypoint XY, speed limits, elapsed and allotted seconds, dwell steps.
    goal_record: torch.Tensor
    terrain_cell: torch.Tensor | None = None  # [env, 2], tile row and column, long.
    # [env, 4 + joints], raw foot friction, torso-local CoM offset xyz (m), encoder bias (rad) in action order.
    sim_ctx: torch.Tensor
    depth: torch.Tensor | None = None  # Noisy depth, [env, 1, height, width], normalized to [0, 1].
    clean_depth: torch.Tensor | None = None  # Aligned clean depth of the same shape and range.

    # At t, following pre_action or an episode reset.
    foot_contact: torch.Tensor  # [env, feet], instantaneous 0/1 contact.
    foot_contact_force: torch.Tensor  # [env, feet, 3], mean world-frame force over the preceding step (N).
    terminated: torch.Tensor  # [env], preceding step ended in a task termination.
    truncated: torch.Tensor  # [env], preceding step ended at a time limit or terrain boundary.

    def schema(self) -> dict[str, FieldSpec]:
        """Describe the supplied fields with the environment axis removed."""
        schema = {}
        for field in fields(self):
            value = getattr(self, field.name)
            if value is not None:
                schema[field.name] = FieldSpec(tuple(value.shape[1:]), value.dtype)
        return schema


class ReplayBuffer:
    """Store synchronized per-environment transitions in a circular buffer."""

    def __init__(
        self,
        schema: dict[str, FieldSpec],
        buffer_size: int,
        num_envs: int,
        device: str | torch.device = "cpu",
    ) -> None:
        if buffer_size <= 0 or num_envs <= 0:
            raise ValueError("buffer_size and num_envs must be positive")
        unknown_fields = schema.keys() - {field.name for field in fields(Transition)}
        if unknown_fields:
            raise ValueError(f"Unknown transition fields: {sorted(unknown_fields)}")
        for name in ("terminated", "truncated"):
            if schema.get(name) != FieldSpec(dtype=torch.bool):
                raise ValueError(f"Schema requires a scalar bool field {name!r}")

        depth = schema.get("depth")
        clean_depth = schema.get("clean_depth")
        if depth is not None or clean_depth is not None:
            if depth is None or clean_depth is None or depth.shape != clean_depth.shape:
                raise ValueError("Visual replay requires depth and clean_depth with matching shapes")
            if len(depth.shape) != 3 or depth.shape[0] != 1 or min(depth.shape) <= 0:
                raise ValueError("Depth fields must have shape (1, height, width) with positive dimensions")

        self.buffer_size = buffer_size
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.num_transitions = 0
        self._step = 0  # Absolute control step of the next insert.
        self._schema = dict(schema)
        self._storage = TensorDict(
            {
                name: torch.empty((num_envs, buffer_size, *spec.shape), dtype=spec.dtype, device=self.device)
                for name, spec in self._schema.items()
            },
            batch_size=[num_envs, buffer_size],
            device=self.device,
        )

    @torch.no_grad()
    def insert(self, transition: Transition) -> None:
        if "depth" not in self._schema and (transition.depth is not None or transition.clean_depth is not None):
            raise ValueError("depth fields require a visual replay buffer")
        data = {}
        for name, spec in self._schema.items():
            value = getattr(transition, name)
            expected_shape = (self.num_envs, *spec.shape)
            if not isinstance(value, torch.Tensor) or value.shape != expected_shape or value.dtype != spec.dtype:
                raise ValueError(f"Transition.{name} must have shape {expected_shape} and dtype {spec.dtype}")
            data[name] = value
        row = TensorDict(data, batch_size=[self.num_envs]).to(self.device)
        self._storage[:, self._step % self.buffer_size] = row
        self._step += 1
        self.num_transitions = min(self.num_transitions + 1, self.buffer_size)

    def sample(
        self,
        sequence_length: int,
        batch_size: int,
        *,
        keys=None,
        v_frame: int = 1,
        v_stride: int = 1,
    ) -> TensorDict:
        """Sample contiguous world-model rows from one episode per sequence.

        Request K+1 rows for K state transitions. Use keys to select fields.
        Selected depth fields have shape [batch, sequence_length, v_frame, H, W].
        For v_frame > 1, each stack ends at its row and takes every v_stride
        control steps. vision_padding marks frames repeated from the earliest
        retained row in the episode.
        """
        if sequence_length <= 0 or sequence_length > self.buffer_size:
            raise ValueError("sequence_length must be in [1, buffer_size]")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if v_frame < 1 or v_stride < 1:
            raise ValueError("v_frame and v_stride must be positive")
        filled = self.num_transitions
        if filled < sequence_length:
            raise RuntimeError("replay buffer does not contain a full sequence")
        storage = self._storage
        if keys is not None:
            keys = tuple(keys)
            if not keys or not set(keys) <= self._schema.keys():
                raise ValueError("keys must select stored transition fields")
            storage = storage.select(*keys)

        base = self._step - filled
        ages = torch.arange(filled, device=self.device)
        slots = (base + ages) % self.buffer_size
        ended = self._storage["terminated"][:, slots] | self._storage["truncated"][:, slots]
        cumulative = torch.cat((ended.new_zeros(self.num_envs, 1), ended), dim=1).long().cumsum(1)
        num_starts = filled - sequence_length + 1
        # A reset at the start is valid. Every successor must stay in that episode.
        valid = cumulative[:, sequence_length:] == cumulative[:, 1 : num_starts + 1]
        valid_counts = valid.sum(dim=1)
        if not (valid_counts > 0).any():
            raise NoValidSequenceError(f"no episode contains a sequence of length {sequence_length}")
        env_indices = torch.multinomial((valid_counts > 0).float(), batch_size, replacement=True)
        choice = (torch.rand(batch_size, device=self.device) * valid_counts[env_indices]).long()
        selected_valid = valid[env_indices]
        start_ages = torch.searchsorted(selected_valid.long().cumsum(1), choice[:, None], right=True).squeeze(-1)
        row_ages = start_ages[:, None] + torch.arange(sequence_length, device=self.device)
        row_slots = (base + row_ages) % self.buffer_size
        selected_keys = self._schema if keys is None else keys
        depth_keys = tuple(name for name in ("depth", "clean_depth") if name in selected_keys)
        if v_frame == 1 or not depth_keys:
            return storage[env_indices[:, None], row_slots]

        # The window check already guarantees there are no resets after its first row.
        first_age = self._first_history_age(base, env_indices, start_ages, (v_frame - 1) * v_stride)
        vision_slots, padding = self._history_slots(base, row_ages, first_age[:, None], v_frame, v_stride)
        batch = storage.exclude(*depth_keys)[env_indices[:, None], row_slots]
        for name in depth_keys:
            batch[name] = storage[name][env_indices[:, None, None], vision_slots, 0]
        batch["vision_padding"] = padding
        return batch

    def sample_causal(
        self,
        history_frame: int,
        v_frame: int,
        v_stride: int,
        *,
        state_history_length: int = 0,
        batch_size: int | None = None,
    ) -> TensorDict:
        """Sample policy start rows and histories ending at their decision step.

        Actor observations and previous actions use consecutive steps. Depth uses
        v_stride control steps between frames, with shape [batch, v_frame, H, W].
        Set v_frame to zero to skip vision. Padding repeats the earliest retained
        frame in the episode, with True entries in history_padding and vision_padding.
        Optional state histories contain consecutive rows ending at the start.
        Environment IDs are sampled with replacement. Batch size defaults to num_envs.
        """
        if history_frame < 1 or v_frame < 0 or v_stride < 1 or state_history_length < 0:
            raise ValueError("Expected positive history_frame and v_stride, and nonnegative vision and state lengths")
        if self.num_transitions == 0:
            raise RuntimeError("cannot sample causal history from an empty replay buffer")
        if not {"actor_obs", "pre_action"} <= self._schema.keys():
            raise ValueError("Policy sampling requires actor_obs and pre_action")
        if v_frame and "depth" not in self._schema:
            raise ValueError("Visual policy sampling requires stored depth frames")
        batch_size = self.num_envs if batch_size is None else batch_size
        if batch_size < 1:
            raise ValueError("batch_size must be positive")

        base = self._step - self.num_transitions
        env = torch.randint(self.num_envs, (batch_size,), device=self.device)
        age = torch.randint(self.num_transitions, (batch_size, 1), device=self.device).squeeze(-1)
        start_slots = (base + age) % self.buffer_size
        batch = self._storage.exclude("actor_obs", "pre_action", "depth", "clean_depth")[env, start_slots]

        lookback = max(history_frame - 1, (v_frame - 1) * v_stride, state_history_length - 1)
        first_age = self._first_history_age(base, env, age, lookback)
        actor_slots, padding = self._history_slots(base, age, first_age, history_frame)
        batch["actor_obs"] = self._storage["actor_obs"][env[:, None], actor_slots]
        batch["pre_action"] = self._storage["pre_action"][env[:, None], actor_slots]
        batch["history_padding"] = padding
        if state_history_length:
            state_slots, _ = self._history_slots(base, age, first_age, state_history_length)
            batch["state_history"] = self._storage["state"][env[:, None], state_slots]

        if v_frame:
            vision_slots, padding = self._history_slots(base, age, first_age, v_frame, v_stride)
            batch["depth"] = self._storage["depth"][env[:, None], vision_slots, 0]
            batch["clean_depth"] = self._storage["clean_depth"][env[:, None], vision_slots, 0]
            batch["vision_padding"] = padding
        return batch

    def _first_history_age(self, base: int, env: torch.Tensor, age: torch.Tensor, lookback: int) -> torch.Tensor:
        """Find the latest episode start within reach, including between strided frames."""
        max_offset = min(lookback, self.num_transitions - 1)
        offsets = torch.arange(max_offset + 1, device=self.device)
        ages = age[:, None] - offsets
        slots = (base + ages.clamp_min(0)) % self.buffer_size
        ended = self._storage["terminated"][env[:, None], slots] | self._storage["truncated"][env[:, None], slots]
        return torch.where(ended & (ages >= 0), ages, 0).amax(dim=-1)

    def _history_slots(
        self, base: int, age: torch.Tensor, first_age: torch.Tensor, frames: int, stride: int = 1
    ) -> tuple[torch.Tensor, torch.Tensor]:
        offsets = torch.arange(frames - 1, -1, -1, device=self.device) * stride
        ages = age.unsqueeze(-1) - offsets
        first_age = first_age.unsqueeze(-1)
        return (base + torch.maximum(ages, first_age)) % self.buffer_size, ages < first_age
