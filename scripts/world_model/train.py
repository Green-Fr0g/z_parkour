"""Train the visual Parkour world model and policy in Isaac Lab."""

from __future__ import annotations

import argparse
from datetime import datetime

import gymnasium as gym
import torch
from cli_args import LIBRARY, add_common_args, parse_task_configs, validate_checkpoint

from isaaclab.app import launch_simulation

from isaaclab_rl.entrypoints.common import dump_train_configs, write_run_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument(
        "--max_iterations", "--max-iterations", type=int, help="Number of collection iterations to run."
    )
    parser.add_argument("--run_name", "--run-name", help="Suffix for the training run directory.")
    parser.add_argument("--replay-ratio", type=float)
    parser.add_argument("--resume", action="store_true", help="Resume from the specified or latest checkpoint.")
    parser.add_argument(
        "--export", action=argparse.BooleanOptionalAction, default=True, help="Export the final policy."
    )
    args, env_cfg, cfg, resume_path = parse_task_configs(parser)

    from world_model.runners import ParkourRunner
    from world_model.runners.exporter import export_policy

    checkpoint = None
    if resume_path is not None:
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=True)
        validate_checkpoint(checkpoint, args.task)
        print(f"[Parkour] Resuming from {resume_path}", flush=True)
    if args.run_name is not None:
        cfg.run_name = args.run_name
    if args.max_iterations is not None:
        cfg.max_iterations = args.max_iterations
    if args.replay_ratio is not None:
        cfg.replay_ratio = args.replay_ratio
    if args.seed is not None:
        cfg.seed = args.seed
    env_cfg.seed = cfg.seed

    run_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    if cfg.run_name:
        run_name += f"_{cfg.run_name}"
    log_dir = (args.log_dir / cfg.experiment_name / run_name).resolve()
    log_dir.mkdir(parents=True, exist_ok=False)
    env_cfg.log_dir = str(log_dir)

    with launch_simulation(env_cfg, args):
        env = gym.make(args.task, cfg=env_cfg)
        try:
            runner = ParkourRunner(env, cfg)
            if checkpoint is not None:
                runner.load(checkpoint)
                del checkpoint
            cfg.policy.gamma = runner.policy_learner.gamma
            dump_train_configs(str(log_dir), env.unwrapped.cfg, cfg)
            write_run_manifest(str(log_dir), library=LIBRARY, task=args.task)
            print(f"[Parkour] Training logs at {log_dir}", flush=True)
            path = runner.run(log_dir)
            print(f"[Parkour] Saved {path}", flush=True)
            if args.export:
                files = export_policy(
                    runner.actor,
                    runner.depth_model,
                    runner.reader,
                    log_dir / "exported",
                    depth_stride=cfg.depth.history_stride,
                    step_dt=env.unwrapped.step_dt,
                    run_name=run_name,
                )
                print("[Parkour] Exported " + ", ".join(map(str, files)), flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
