"""Success-guided sampling of parkour terrain cells."""

from __future__ import annotations

import numpy as np
import torch

from isaaclab.managers import ManagerTermBase


class SuccessGuidedTerrain(ManagerTermBase):
    """Sample cells near the target success rate, with adaptive terrain-type shares."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        terrain = env.scene.terrain
        self.rows, self.cols = terrain.terrain_origins.shape[:2]
        types = terrain.cfg.terrain_generator.sub_terrains
        proportions = np.array([t.proportion for t in types.values()])
        # Match TerrainGenerator._generate_curriculum_terrains, including repeated columns.
        columns = np.searchsorted(
            np.cumsum(proportions / proportions.sum()), np.arange(self.cols) / self.cols + 0.001, side="right"
        )
        active, group = np.unique(columns, return_inverse=True)
        self.names = [list(types)[i] for i in active]
        self.group = torch.tensor(group, device=env.device).repeat(self.rows)
        self.prior = torch.tensor(proportions[active], device=env.device, dtype=torch.float)
        self.group_size = self.group.bincount(minlength=len(active))
        cells = self.rows * self.cols
        self.count = torch.zeros(cells, dtype=torch.long, device=env.device)
        self.history = torch.zeros(cells, cfg.params["window"], device=env.device)

    def record(self, cells, success):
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

    def probabilities(self, target, neighbor, group_adapt):
        window = self.history.shape[1]
        rates = self.history.sum(1) / self.count.clamp(1, window)
        effective = rates.view(self.rows, self.cols).clone()
        for row in range(1, self.rows):
            effective[row] = torch.maximum(effective[row], neighbor * effective[row - 1])
        p = effective.flatten()
        eps = 1e-8
        weight = (p + eps).pow(5 * target) * (1 - p + eps).pow(5 * (1 - target))
        weight = (weight.clamp_min(eps) + eps).sqrt()  # TGI temperature 2
        total = torch.zeros_like(self.prior).scatter_add_(0, self.group, weight)
        share = self.prior
        if group_adapt > 0:
            need = ((0.9 - p) / 0.9).clamp(0, 1)
            mean_need = torch.zeros_like(share).scatter_add_(0, self.group, need) / self.group_size
            share = share * (group_adapt + mean_need)
        return share[self.group] / share.sum() * weight / total[self.group]

    def __call__(self, env, env_ids, window, target, neighbor, group_adapt):
        terrain = env.scene.terrain
        command = env.command_manager.get_term("base_velocity")
        termination = env.termination_manager
        timeout = termination.get_term("time_out")[env_ids]
        failed = termination.terminated[env_ids] | termination.get_term("terrain_out_bound")[env_ids]
        valid = (env.episode_length_buf[env_ids] > 0) & command.first_goal_valid[env_ids] & (failed | timeout)
        success = command.finish_episode(env_ids) & timeout & ~failed
        cells = terrain.terrain_levels[env_ids] * self.cols + terrain.terrain_types[env_ids]
        self.record(cells[valid].long(), success[valid])

        probs = self.probabilities(target, neighbor, group_adapt)
        sampled = torch.multinomial(probs, cells.numel(), replacement=True)
        row, col = sampled // self.cols, sampled % self.cols
        terrain.terrain_levels[env_ids] = row.to(terrain.terrain_levels.dtype)
        terrain.terrain_types[env_ids] = col.to(terrain.terrain_types.dtype)
        terrain.env_origins[env_ids] = terrain.terrain_origins[row, col]

        logs = {}
        filled = self.count.clamp(max=window)
        env_groups = self.group[terrain.terrain_types.long()]
        for i, name in enumerate(self.names):
            mask = self.group == i
            instances = env_groups == i
            logs[f"success_rate/{name}"] = self.history[mask].sum() / filled[mask].sum().clamp_min(1)
            logs[f"samples/{name}"] = self.count[mask].sum()
            logs[f"sampling_share/{name}"] = probs[mask].sum()
            logs[f"mean_level/{name}"] = (terrain.terrain_levels * instances).sum() / instances.sum().clamp_min(1)
        return logs
