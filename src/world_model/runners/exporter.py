"""Export the Parkour depth encoder and MoE actor as one deployment policy."""

from __future__ import annotations

import copy
import json
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from world_model.envs.task_reader import ParkourTaskReader
from world_model.modules import DepthAutoencoder, VisionVelocityActor

from .vision_policy import VisionPolicy


@torch.no_grad()
def export_policy(
    actor: VisionVelocityActor,
    depth_model: DepthAutoencoder,
    reader: ParkourTaskReader,
    path: Path | str,
    *,
    depth_stride: int,
    step_dt: float,
    run_name: str,
) -> tuple[Path, Path]:
    """Write ONNX and TorchScript policies with deployment metadata in both files."""
    import onnx

    module = copy.deepcopy(VisionPolicy(actor, depth_model)).cpu().eval()
    dtype = next(module.parameters()).dtype
    input_shapes = {
        "actor_obs": (actor.history_length, actor.obs_dim),
        "pre_action": (actor.history_length, actor.action_dim),
        "command": (actor.command_dim,),
        "depth": depth_model.depth_shape,
    }
    inputs = tuple(torch.zeros((1, *shape), dtype=dtype) for shape in input_shapes.values())
    scale, offset = reader.action_scale_offset()
    metadata = {
        "format_version": 1,
        "run_name": run_name,
        "joint_names": list(reader.joint_names),
        "quaternion_order": "xyzw",
        "action_scale": scale.tolist(),
        "action_offset": offset.tolist(),
        "action_layout": "Raw joint-position action in joint_names order",
        "control_dt": step_dt,
        "history_length": actor.history_length,
        "history_order": "oldest to newest",
        "input_shapes": input_shapes,
        "actor_obs_names": ["projected_gravity", "base_ang_vel", "joint_pos_rel", "joint_vel_rel"],
        "actor_obs_widths": [3, 3, actor.action_dim, actor.action_dim],
        "command_names": ["lin_vel_x", "lin_vel_y", "ang_vel_z"],
        "depth_frames": depth_model.depth_shape[0],
        "depth_stride": depth_stride,
        "depth_layout": "Oldest to newest normalized depth frames in [0, 1]",
    }
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path) as temporary:
        staging = Path(temporary)
        onnx_path = staging / "policy.onnx"
        jit_path = staging / "policy.pt"
        with warnings.catch_warnings():
            # The actor's eager shape checks specialize trailing dimensions during tracing.
            warnings.filterwarnings(
                "ignore", category=torch.jit.TracerWarning, module=r"world_model\.modules\.vision_actor"
            )
            torch.onnx.export(
                module,
                inputs,
                str(onnx_path),
                input_names=list(input_shapes),
                output_names=["actions"],
                dynamic_axes={name: {0: "batch"} for name in (*input_shapes, "actions")},
                opset_version=18,
                dynamo=False,
            )
            traced = torch.jit.trace(module, inputs)
        model = onnx.load(onnx_path)
        for key, value in metadata.items():
            entry = model.metadata_props.add()
            entry.key = key
            entry.value = value if isinstance(value, str) else json.dumps(value)
        onnx.checker.check_model(model)
        onnx.save(model, onnx_path)
        torch.jit.save(traced, str(jit_path), _extra_files={"metadata.json": json.dumps(metadata)})
        return onnx_path.replace(path / onnx_path.name), jit_path.replace(path / jit_path.name)
