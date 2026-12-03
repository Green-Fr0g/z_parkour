# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Task registrations for the project."""

from isaaclab_tasks.utils import import_packages

import_packages(__name__, ["utils", ".mdp"])

# ``import_packages`` only imports packages (directories with ``__init__.py``), so the
# registrations live in the ``__init__.py`` files below.
from . import parkour  # noqa: E402,F401
