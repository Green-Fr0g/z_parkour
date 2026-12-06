"""Play a visual Parkour policy checkpoint in Isaac Lab."""

from __future__ import annotations

import argparse
import math

import gymnasium as gym
import torch
from cli_args import add_common_args, parse_task_configs, validate_checkpoint

from isaaclab.app import launch_simulation


@torch.inference_mode()
def play(env, policy, reader, cfg, num_steps: int | None) -> None:
    from world_model.runners.vision_policy import advance_history

    actor_history = action_history = depth_history = done = None
    stride = cfg.depth.history_stride
    depth_span = 1 + (cfg.depth.history_length - 1) * stride
    observations, _ = env.reset()
    step = 0
    while (num_steps is None or step < num_steps) and env.unwrapped.sim.is_running():
        actor_obs, pre_action, command, depth = reader.policy_observations(observations)
        actor_history = advance_history(actor_history, actor_obs, cfg.history_length, done)
        action_history = advance_history(action_history, pre_action, cfg.history_length, done)
        depth_history = advance_history(depth_history, depth[:, 0], depth_span, done)
        action = policy(actor_history, action_history, command, depth_history[:, ::stride])
        observations, _, terminated, truncated, _ = env.step(action)
        done = terminated | truncated
        step += 1
    print(f"[Parkour] Played {step} steps", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.add_argument("--num_steps", "--num-steps", type=int, help="Stop after this many simulator steps.")
    parser.add_argument("--export", action="store_true", help="Export the checkpoint before playback.")
    parser.add_argument("--export-only", action="store_true", help="Export the checkpoint and exit.")
    args, env_cfg, cfg, path = parse_task_configs(parser, play=True)
    if args.num_steps is not None and args.num_steps < 0:
        parser.error("--num-steps must be nonnegative")

    from world_model.envs.task_reader import ParkourTaskReader
    from world_model.runners.exporter import export_policy
    from world_model.runners.vision_policy import VisionPolicy, build_vision_policy

    assert path is not None
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    validate_checkpoint(checkpoint, args.task)
    env_cfg.seed = cfg.seed if args.seed is None else args.seed
    env_cfg.log_dir = str(path.parent)
    with launch_simulation(env_cfg, args):
        env = gym.make(args.task, cfg=env_cfg)
        try:
            reader = ParkourTaskReader(env)
            actor, depth_model = build_vision_policy(cfg, env.unwrapped)
            if tuple(checkpoint["joint_names"]) != reader.joint_names:
                raise ValueError("The checkpoint joint order must match the playback task.")
            if tuple(checkpoint["depth_shape"]) != depth_model.depth_shape:
                raise ValueError("The checkpoint depth stack shape must match the playback task.")
            if cfg.history_length != checkpoint["history_length"] or (
                cfg.depth.history_stride != checkpoint["depth_history_stride"]
            ):
                raise ValueError("The checkpoint's history length and depth stride must match the agent configuration.")
            if not math.isclose(checkpoint["control_dt"], env.unwrapped.step_dt):
                raise ValueError("The checkpoint control step must match the playback task.")
            scale, offset = reader.action_scale_offset()
            dynamics = checkpoint["models"]["dynamics"]
            if not torch.equal(scale, dynamics["action_scale"].to(scale)) or not torch.equal(
                offset, dynamics["action_offset"].to(offset)
            ):
                raise ValueError("The checkpoint action scale and offset must match the playback task.")
            actor.load_state_dict(checkpoint["models"]["actor"])
            depth_model.load_state_dict(checkpoint["models"]["depth"])
            del checkpoint
            if args.export or args.export_only:
                files = export_policy(
                    actor,
                    depth_model,
                    reader,
                    path.parent / "exported",
                    depth_stride=cfg.depth.history_stride,
                    step_dt=env.unwrapped.step_dt,
                    run_name=path.parent.name,
                )
                print("[Parkour] Exported " + ", ".join(map(str, files)), flush=True)
            if not args.export_only:
                play(env, VisionPolicy(actor, depth_model).eval(), reader, cfg, args.num_steps)
        finally:
            env.close()


if __name__ == "__main__":
    main()
