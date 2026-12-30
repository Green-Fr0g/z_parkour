# z_parkour

An installable downstream Isaac Lab task package with a standard uv `src` layout.

The parkour robot is the 23-DOF Unitree G1 (`g1_23`). The package registers the Task 1 locomotion and Task 2 motion-tracking
environments with Isaac Lab.


## Installation

Install [Git LFS](https://git-lfs.com/), then run the setup script:

```bash
./z_parkour.sh -i                       # Default: Newton and RSL-RL
./z_parkour.sh -i --extra isaacsim       # Optional: install Isaac Sim
./z_parkour.sh -l --show_presets        # List available Isaac Lab environments
```

The script pulls the G1-23 model and motion data, creates a Python 3.12 virtual environment, and installs
`z_parkour` in editable mode with the dependencies from `uv.lock`. If `uv` is unavailable, the script installs it first.
Isaac Lab 3.1.0 comes from the package index. Use `UV_PROJECT_ENVIRONMENT` to override the default `.venv` path.

RSL-RL is installed in editable mode from `src/rsl_rl`. It is `rsl-rl-lib-extras==6.0.0.2`, the version required by
Isaac Lab 3.1.0, from the upstream `extras` branch at
[`extras-v6.0.0.2`](https://github.com/leggedrobotics/rsl_rl/tree/extras-v6.0.0.2) (`10c49d25`). The local copy contains
the upstream runtime, its BSD license, and the metadata for editable installs. External dependencies are installed
separately and carry their own licenses.

Additional extras are listed in `pyproject.toml`; pass them to the install script with `--extra`.

## Project assets

The Unitree G1 23-DOF model comes from `../z_lab/assets/models/g1_23` and is packaged under
`src/z_parkour/assets/models/g1_23`. Keep the USD layers together: the parkour entry point
`g1_23dof_rev_1_0_mjlab_feet.usda` loads the base model and overrides the foot collisions with capsules.

Use the G1-23 articulation configuration when defining a scene:

```python
from z_parkour.assets.robots.g1_23 import G1_23DOF_CFG

robot = G1_23DOF_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
```

The model path resolves from the package in both an editable checkout and an installed wheel. The USD files use
Git LFS; run `git lfs pull` if your checkout only contains LFS pointers.

## Development

Run the asset test and code-quality checks through the project environment:

```bash
uv run pytest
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
