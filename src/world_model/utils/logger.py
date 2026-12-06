"""TensorBoard metrics and an RSL-RL-style training summary."""

from collections import defaultdict, deque
from statistics import mean
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch.utils.tensorboard import SummaryWriter


class TrainingLogger:
    def __init__(self, writer: "SummaryWriter", run_name: str, num_envs: int, device: torch.device) -> None:
        self.writer = writer
        self.run_name = run_name
        self.returns = torch.zeros(num_envs, device=device)
        self.lengths = torch.zeros(num_envs, device=device)
        self.episode_returns: deque[float] = deque(maxlen=100)
        self.episode_lengths: deque[float] = deque(maxlen=100)
        self.metrics: dict[str, list[torch.Tensor | float]] = defaultdict(list)
        self.times: dict[str, float] = defaultdict(float)
        self.steps = 0

    def process_env_step(self, reward: torch.Tensor, done: torch.Tensor, extras: dict) -> None:
        self.steps += done.numel()
        self.returns += reward.reshape_as(self.returns)
        self.lengths += 1
        ids = done.nonzero(as_tuple=True)[0]
        if ids.numel() == 0:
            return
        self.episode_returns.extend(self.returns[ids].tolist())
        self.episode_lengths.extend(self.lengths[ids].tolist())
        self.returns[ids] = 0
        self.lengths[ids] = 0
        for name, value in (extras.get("episode") or extras.get("log", {})).items():
            tag = name if "/" in name else f"Episode/{name}"
            if isinstance(value, torch.Tensor) and value.numel():
                self.metrics[tag].append(value.detach().float().mean())
            elif isinstance(value, (int, float)):
                self.metrics[tag].append(value)

    def process_update(self, group: str, metrics: dict[str, torch.Tensor]) -> None:
        for name, value in metrics.items():
            tag = "Loss" if name == "loss" or name.endswith("_loss") else "Metrics"
            self.metrics[f"{tag}/{group}/{name}"].append(value.detach().float())

    def log(self, iteration: int, end_iteration: int, total_steps: int, model_updates: int, phase: str) -> None:
        scalars = {
            tag: torch.stack([torch.as_tensor(value, device=self.returns.device) for value in values]).mean().item()
            for tag, values in self.metrics.items()
        }
        elapsed = sum(self.times.values())
        collection_time = self.times.get("collection", 0.0)
        fps = self.steps / max(elapsed, 1e-9)
        scalars.update(
            {
                "Perf/total_fps": fps,
                "Perf/collection_time": collection_time,
                "Perf/learning_time": elapsed - collection_time,
                "Train/total_steps": total_steps,
                "Train/model_updates": model_updates,
            }
        )
        for name, duration in self.times.items():
            if name != "collection":
                scalars[f"Perf/{name}_time"] = duration
        if self.episode_returns:
            scalars["Train/mean_reward"] = mean(self.episode_returns)
            scalars["Train/mean_episode_length"] = mean(self.episode_lengths)
        for name, value in scalars.items():
            self.writer.add_scalar(name, value, iteration)

        lines = [
            "#" * 80,
            f" Learning iteration {iteration}/{end_iteration} ".center(80),
            f"{'Run name':>36}  {self.run_name}",
            f"{'Training phase':>36}  {phase}",
            f"{'Total steps':>36}  {total_steps:,}",
            f"{'Steps per second':>36}  {fps:,.0f}",
            f"{'Collection time':>36}  {collection_time:.3f}s",
            f"{'Learning time':>36}  {elapsed - collection_time:.3f}s",
        ]
        for name, value in scalars.items():
            if name.startswith("Loss/") or name.startswith("Train/mean_"):
                lines.append(f"{name:>36}  {value:.4f}")
        print("\n".join(lines), flush=True)
        self.metrics.clear()
        self.times.clear()
        self.steps = 0
