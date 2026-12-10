# z_parkour

An installable downstream Isaac Lab task package with a standard uv `src` layout.

The G1 23-DOF Parkour task trains a visual policy with AMP-PPO. The actor and critic receive proprioception, velocity
commands, and depth images. The AMP discriminator compares simulated body motion with expert walking transitions.

## Installation

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then create the project environment. The default
environment uses the Newton backend and does not install Isaac Sim:

```bash
./z_parkour.sh -i        # 安装 AMP-PPO 并转换专家动作
./z_parkour.sh -l        # 列出已注册任务
```

uv installs the bundled AMP-enabled RSL-RL fork from `src/rsl_rl` as an editable dependency.

The install script pulls the Git LFS assets, runs `uv sync --locked`, and converts the G1-23 walk clips to 50 FPS NPZ
files in `src/z_parkour/tasks/parkour/config/g1_23/motions/`. AMP training and episode resets use those clips.
Pass optional Isaac Lab extras to `uv sync` with commands like `./z_parkour.sh -i --extra isaacsim`.

This project depends on the published Isaac Lab 3.0.0 wheel; no local Isaac Lab checkout is required.

The project forwards every optional extra declared by the Isaac Lab package used to create it, including physics,
rendering, visualizer, RL, teleoperation, and development features. Inspect `pyproject.toml` for the complete list and
pass each required extra to `uv run`:

```bash
# Standalone OV PhysX
uv run --extra ovphysx isaaclab random_agent --task <TASK_NAME> physics=ovphysx

# Isaac Sim with PhysX and RTX rendering
uv run --extra isaacsim isaaclab random_agent --task <TASK_NAME> physics=isaacsim_physx

# Isaac Sim with the Rerun visualizer
uv run --extra isaacsim --extra rerun isaaclab random_agent --task <TASK_NAME> --viz rerun
```

The `all` extra forwards Isaac Lab's `all` selection. The `ov` extra installs both the `ovphysx` and `ovrtx` runtimes;
you can also select either independently. Commit `pyproject.toml` and `uv.lock` so collaborators use the same
environment.

## Train and play Parkour

```bash
# Smoke test with a small batch
uv run --locked isaaclab train --rl_library rsl_rl \
  --task ZParkour-Parkour-PPO-G1-23DOF --num_envs 16 --max_iterations 1 \
  env.scene.terrain.terrain_generator.num_rows=2 env.scene.terrain.terrain_generator.num_cols=10 \
  physics.collision_cfg.max_triangle_pairs=250000 agent.algorithm.amp_replay_buffer_size=4096

# Train with the configured defaults
uv run --locked isaaclab train --rl_library rsl_rl \
  --task ZParkour-Parkour-PPO-G1-23DOF

# Play the latest checkpoint with the Viser visualizer
uv run --locked isaaclab play --rl_library rsl_rl \
  --task ZParkour-Parkour-PPO-G1-23DOF --num_envs 1 --viz viser
```

Checkpoints are saved under `logs/rsl_rl/g1_23dof_parkour_amp_ppo/`.

## Project structure

Add task packages under `src/z_parkour/tasks`. Import each task package from that directory so its Gymnasium
registrations load through the project's `isaaclab.tasks` entry point.

## Project assets

Keep project-owned USD files and related data under `src/z_parkour/assets/data`. The asset module exposes a
stable path that works from an editable checkout and an installed wheel:

```python
from z_parkour.assets import Z_PARKOUR_ASSETS_DIR

robot_usd_path = Z_PARKOUR_ASSETS_DIR / "robots" / "my_robot.usd"
```

Keep asset configuration in the `z_parkour.assets` package and pass `str(robot_usd_path)` to configuration fields that
expect a string. USD files are configured for Git LFS by the project's `.gitattributes`; install Git LFS before adding
large binary assets.

## Development

Run the registration test and code-quality checks through the project environment:

```bash
uv run --locked pytest
uv run pre-commit run --all-files
```

The test helpers under `source/isaaclab_tasks/test` in the Isaac Lab repository are not part of the installed
`isaaclab_tasks` package. Keep test fixtures in this project and use public Isaac Lab APIs. If you copy
`env_test_utils.py`, it becomes vendored code whose upstream changes you must track.

To configure VS Code or Cursor, run the `setup_python_env` task or invoke its command directly:

```bash
uv run isaaclab --editor
```

The setup command selects the active interpreter and writes a git-ignored `pyrightconfig.json`. The resulting
configuration inherits the project's checked-in Pyright settings and adds the Isaac Sim extensions, project `src` root,
and any Isaac Lab packages discovered in the active Python environment. This supports both Pylance in VS Code and
basedpyright in Cursor.

In VS Code, use Pylance and select the interpreter that ran the setup command. In Cursor, install the
[basedpyright extension](https://marketplace.visualstudio.com/items?itemName=detachhead.basedpyright) instead of
Pylance, select the same interpreter, and reload the window. Both language servers read `pyrightconfig.json`.

When using the `isaacsim` extra, include it while generating the editor configuration so the command can discover the
Isaac Sim installation:

```bash
uv run --extra isaacsim isaaclab --editor
```

For an Isaac Sim binaries installation that is not available in the project environment, provide its path explicitly:

```bash
# Linux
uv run isaaclab --editor --isaac_path <isaac-sim-path>

# Windows
uv run isaaclab --editor --isaac_path <isaac-sim-path>
```

## Troubleshooting

If Pylance or basedpyright cannot resolve modules, confirm that the selected interpreter matches the one used to run the
setup command, then reload the editor window. To add a missing extension or reduce indexing memory, edit the `extraPaths`
array in the root `pyrightconfig.json`; remove simulator extension directories that the project does not use.
