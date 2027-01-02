"""Success-guided sampling adapted from the previous Parkour task."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import numpy as np
import torch

from isaaclab.managers import ManagerTermBase

from .commands import ParkourGoalCommand

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import CurriculumTermCfg


class SuccessGuidedTerrain(ManagerTermBase):
    """Sample terrain cells near a target success rate and unlock harder rows per terrain family."""

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        terrain = env.scene.terrain
        self.rows, self.cols = terrain.terrain_origins.shape[:2]
        types = terrain.cfg.terrain_generator.sub_terrains
        proportions = np.array([term.proportion for term in types.values()])
        # Match TerrainGenerator._generate_curriculum_terrains, including repeated columns.
        columns = np.searchsorted(
            np.cumsum(proportions / proportions.sum()), np.arange(self.cols) / self.cols + 0.001, side="right"
        )
        active, group = np.unique(columns, return_inverse=True)
        self.names = [list(types)[i] for i in active]
        self.column_group = torch.as_tensor(group, device=env.device)
        self.group = self.column_group.repeat(self.rows)
        self.prior = torch.as_tensor(proportions[active], device=env.device, dtype=torch.float32)
        self.group_size = self.group.bincount(minlength=len(active))
        cells = self.rows * self.cols
        self.count = torch.zeros(cells, dtype=torch.long, device=env.device)
        self.history = torch.zeros(cells, cfg.params["window"], device=env.device)
        self.unlocked = torch.zeros((self.rows, len(active)), dtype=torch.bool, device=env.device)
        self.unlocked[0] = True

    def record(self, cells: torch.Tensor, success: torch.Tensor) -> None:
        """Keep the latest window, including when a reset batch wraps multiple times."""
        window = self.history.shape[1]
        cells, order = cells.sort(stable=True)
        positions = torch.arange(cells.numel(), device=cells.device)
        counts = torch.zeros_like(self.count).scatter_add_(0, cells, torch.ones_like(cells))
        starts = counts.cumsum(0) - counts
        offsets = positions - starts[cells]
        keep = offsets >= counts[cells] - window
        slots = (self.count[cells] + offsets) % window
        self.history[cells[keep], slots[keep]] = success[order[keep]].float()
        self.count += counts

    def probabilities(self, target: float, neighbor: float, group_adapt: float) -> torch.Tensor:
        """Weight eligible cells by recent success and adapt the share of each terrain family."""
        window = self.history.shape[1]
        successes = self.history.sum(1).view(self.rows, self.cols)
        filled = self.count.clamp(max=window).view(self.rows, self.cols)
        groups = self.column_group.expand(self.rows, -1)
        by_family = successes.new_zeros(self.unlocked.shape).scatter_add_(1, groups, successes)
        trials_by_family = filled.new_zeros(self.unlocked.shape).scatter_add_(1, groups, filled)
        ready = (trials_by_family >= window) & (by_family >= target * trials_by_family)
        self.unlocked[1:] |= self.unlocked[:-1] & ready[:-1]

        effective = successes / filled.clamp_min(1)
        for row in range(1, self.rows):
            effective[row] = torch.maximum(effective[row], neighbor * effective[row - 1])
        p = effective.flatten()
        eligible = self.unlocked.gather(1, groups).flatten()
        eps = 1e-8
        weight = (p + eps).pow(5 * target) * (1 - p + eps).pow(5 * (1 - target))
        weight = (weight.clamp_min(eps) + eps).sqrt() * eligible
        total = torch.zeros_like(self.prior).scatter_add_(0, self.group, weight)
        need = ((0.9 - p) / 0.9).clamp(0, 1) * eligible
        eligible_count = torch.zeros_like(self.prior).scatter_add_(0, self.group, eligible.float())
        mean_need = torch.zeros_like(self.prior).scatter_add_(0, self.group, need) / eligible_count
        share = self.prior * (group_adapt + mean_need) if group_adapt > 0 else self.prior
        return share[self.group] / share.sum() * weight / total[self.group]

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int] | torch.Tensor | slice,
        window: int,
        target: float,
        neighbor: float,
        group_adapt: float,
        resample_terrain: bool,
    ) -> dict[str, torch.Tensor]:
        terrain = env.scene.terrain
        command = cast("ParkourGoalCommand", env.command_manager.get_term("base_velocity"))
        termination = env.termination_manager
        timeout = termination.get_term("time_out")[env_ids]
        failed = termination.terminated[env_ids]
        valid = (env.episode_length_buf[env_ids] > 0) & command.first_goal_valid[env_ids] & (failed | timeout)
        success = command.finish_episode(env_ids) & timeout & ~failed
        cells = terrain.terrain_levels[env_ids] * self.cols + terrain.terrain_types[env_ids]
        self.record(cells[valid].long(), success[valid])

        if resample_terrain:
            probs = self.probabilities(target, neighbor, group_adapt)
            sampled = torch.multinomial(probs, cells.numel(), replacement=True)
            row, col = sampled // self.cols, sampled % self.cols
            terrain.terrain_levels[env_ids] = row.to(terrain.terrain_levels.dtype)
            terrain.terrain_types[env_ids] = col.to(terrain.terrain_types.dtype)
            terrain.env_origins[env_ids] = terrain.terrain_origins[row, col]

        logs = {}
        filled = self.count.clamp(max=window)
        env_groups = self.column_group[terrain.terrain_types.long()]
        for i, name in enumerate(self.names):
            mask = self.group == i
            instances = env_groups == i
            logs[f"success_rate/{name}"] = self.history[mask].sum() / filled[mask].sum().clamp_min(1)
            logs[f"mean_level/{name}"] = (terrain.terrain_levels * instances).sum() / instances.sum().clamp_min(1)
        return logs
