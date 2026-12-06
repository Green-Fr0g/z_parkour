"""Shared Isaac Lab task and checkpoint arguments for Parkour."""

from __future__ import annotations

import argparse
from ast import literal_eval
from collections.abc import Mapping
from dataclasses import asdict, fields, is_dataclass
from pathlib import Path

import yaml

from isaaclab.app import add_launcher_args
from isaaclab.utils import to_dict
from isaaclab.utils.string import ResolvableString, callable_to_string
from isaaclab.visualizers import VisualizerCfg

from isaaclab_rl.entrypoints.common import normalize_task_name, resolve_checkpoint_selector

from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli
from isaaclab_tasks.utils.hydra import collect_presets
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

import z_parkour.tasks  # noqa: F401

LIBRARY = "world_model"
AGENT_ENTRY_POINT = "world_model_cfg_entry_point"


class _RunConfigLoader(yaml.SafeLoader):
    """Read the tuple and slice tags written by Isaac Lab."""


_RunConfigLoader.add_constructor(
    "tag:yaml.org,2002:python/tuple", lambda loader, node: tuple(loader.construct_sequence(node))
)
_RunConfigLoader.add_constructor(
    "tag:yaml.org,2002:python/object/apply:builtins.slice",
    lambda loader, node: slice(*loader.construct_sequence(node)),
)


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--task", required=True, help="Registered Isaac Lab task ID.")
    parser.add_argument("--num_envs", "--num-envs", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--physics", help="Isaac Lab physics preset.")
    parser.add_argument("--checkpoint", help="Checkpoint file or 'latest' in the task's log directory.")
    parser.add_argument("--log-dir", type=Path, default=Path("logs/world_model"))
    parser.add_argument("--experiment_name", "--experiment-name", help="Directory name under the log directory.")
    add_launcher_args(parser)
    parser.add_argument("--headless", action="store_true", help="Run without a visualizer.")


def parse_task_configs(parser: argparse.ArgumentParser, *, play: bool = False):
    args, overrides = setup_preset_cli(parser)
    if args.headless:
        if args.visualizer not in (None, "none", []) or args.livestream in (1, 2):
            parser.error("--headless cannot be combined with a visualizer or livestream")
        args.visualizer = []
        args.livestream = 0
    if args.physics is not None:
        overrides = [value for value in overrides if not value.startswith("physics=")]
        overrides.append(f"physics={args.physics}")
        args.physics = None
    args.task = normalize_task_name(args.task)
    selection = args.checkpoint or ("latest" if play or getattr(args, "resume", False) else None)
    checkpoint = None
    if selection is None:
        env_cfg, agent_cfg = resolve_task_config(args.task, AGENT_ENTRY_POINT, play_mode=play, overrides=overrides)
        agent_fields = asdict(agent_cfg)
        for token in overrides:
            path = token.split("=", 1)[0]
            if path.startswith("agent."):
                value = agent_fields
                for key in path.removeprefix("agent.").split("."):
                    if not isinstance(value, dict) or key not in value:
                        parser.error(f"Unknown agent configuration field '{path}'")
                    value = value[key]
    else:
        experiment_cfg = load_cfg_from_registry(args.task, AGENT_ENTRY_POINT)
        for token in overrides:
            if token.startswith("agent.experiment_name="):
                experiment_cfg.experiment_name = _override_value(token.split("=", 1)[1])
        experiment_name = args.experiment_name or experiment_cfg.experiment_name or args.task
        checkpoint = checkpoint_path(args, selection, experiment_name)
        env_cfg, agent_cfg = _restore_run_configs(args.task, checkpoint.parent / "params", overrides, play=play)

    if args.num_envs is not None:
        env_cfg.scene.num_envs = args.num_envs
    if env_cfg.scene.num_envs <= 0:
        parser.error("--num_envs must be positive")
    if getattr(args, "device_explicit", False):
        env_cfg.sim.device = args.device
    else:
        args.device = env_cfg.sim.device
    agent_cfg.experiment_name = args.experiment_name or agent_cfg.experiment_name or args.task
    return args, env_cfg, agent_cfg, checkpoint


def _load_run_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        values = yaml.load(stream, Loader=_RunConfigLoader)
    if not isinstance(values, dict):
        raise ValueError(f"Expected a configuration mapping in {path}")
    return values


def _restore_run_configs(task: str, directory: Path, overrides: list[str], *, play: bool):
    env_values = _load_run_yaml(directory / "env.yaml")
    agent_values = _load_run_yaml(directory / "agent.yaml")
    env_template = load_cfg_from_registry(task, "env_cfg_entry_point")
    physics_presets = collect_presets(env_template)["sim.physics"]
    saved_physics = env_values["sim"]["physics"]
    saved_backend = saved_physics["class_type"]
    saved_preset = next(
        (name for name, preset in physics_presets.items() if to_dict(preset)["class_type"] == saved_backend), None
    )
    preset_keys = {"physics", "renderer", "presets", "env.sim.physics"}
    presets = [value for value in overrides if value.split("=", 1)[0] in preset_keys]
    selects_physics = any(
        key in {"physics", "env.sim.physics"}
        or (key == "presets" and any(name.strip() in physics_presets for name in value.split(",")))
        for key, _, value in (token.partition("=") for token in presets)
    )
    if not selects_physics:
        if saved_preset is None:
            raise ValueError(f"Saved physics backend {saved_backend!r} has no preset registered for {task}.")
        presets.append(f"env.sim.physics={saved_preset}")
    env_cfg, agent_cfg = resolve_task_config(task, AGENT_ENTRY_POINT, overrides=presets)
    if to_dict(env_cfg.sim.physics)["class_type"] != saved_backend:
        env_values["sim"].pop("physics")

    viewer = env_values["sim"].get("default_visualizer_cfg")
    if env_cfg.sim.default_visualizer_cfg is None and isinstance(viewer, dict):
        if viewer["visualizer_type"] == "kit":
            from isaaclab_visualizers.kit import KitVisualizerCfg

            env_cfg.sim.default_visualizer_cfg = KitVisualizerCfg()
        else:
            env_cfg.sim.default_visualizer_cfg = VisualizerCfg()
    _restore_config(env_cfg, env_values, "env")
    _restore_config(agent_cfg, agent_values, "agent")
    if play:
        env_cfg.play_mode()
    for token in overrides:
        path, separator, value = token.partition("=")
        if path in preset_keys:
            continue
        root, _, field = path.partition(".")
        if not separator or root not in {"env", "agent"} or not field:
            raise ValueError(f"Expected an Isaac Lab configuration override, received {token!r}.")
        _set_override(env_cfg if root == "env" else agent_cfg, field, _override_value(value))
    return env_cfg, agent_cfg


def _restore_config(template, values, path: str):
    """Restore fields using the types provided by the registered configuration."""
    if isinstance(values, dict) and is_dataclass(template):
        names = {field.name for field in fields(template)}
        for name, value in values.items():
            child_path = f"{path}.{name}"
            if name not in names and not hasattr(template, name):
                raise ValueError(f"Unknown configuration field '{child_path}'")
            setattr(template, name, _restore_config(getattr(template, name), value, child_path))
        return template
    if isinstance(values, dict) and isinstance(template, Mapping):
        return {key: _restore_config(template.get(key), value, f"{path}.{key}") for key, value in values.items()}
    if isinstance(values, (list, tuple)) and isinstance(template, (list, tuple)):
        return type(template)(
            _restore_config(template[index] if index < len(template) else None, value, f"{path}[{index}]")
            for index, value in enumerate(values)
        )
    if isinstance(values, str) and callable(template):
        reference = str(template) if isinstance(template, ResolvableString) else callable_to_string(template)
        return template if values == reference else ResolvableString(values)
    if isinstance(values, dict) and "class_type" in values:
        raise ValueError(f"No registered configuration type for '{path}'")
    return values


def _override_value(value: str):
    literals = {"true": True, "false": False, "none": None, "null": None}
    if value.lower() in literals:
        return literals[value.lower()]
    try:
        return literal_eval(value)
    except (ValueError, SyntaxError):
        return value


def _set_override(config, path: str, value) -> None:
    *parents, key = path.split(".")
    for parent in parents:
        config = config[parent] if isinstance(config, Mapping) else getattr(config, parent)
    current = config[key] if isinstance(config, Mapping) else getattr(config, key)
    updated = _restore_config(current, value, path)
    if isinstance(config, dict):
        config[key] = updated
    else:
        setattr(config, key, updated)


def checkpoint_path(args: argparse.Namespace, selection: str, experiment_name: str) -> Path:
    if selection == "latest":
        selection = resolve_checkpoint_selector(
            str(args.log_dir / experiment_name),
            selection,
            library=LIBRARY,
            task=args.task,
            checkpoint_pattern=r"model_\d+\.pt",
        )
    path = Path(selection).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Parkour checkpoint not found at {path}")
    return path


def validate_checkpoint(checkpoint: dict, task: str) -> None:
    if checkpoint.get("format_version") != 2 or checkpoint.get("task") != task:
        raise ValueError("The checkpoint format and registered task must match this run.")
