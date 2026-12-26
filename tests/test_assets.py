# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the packaged G1-23 robot asset."""

from pxr import Usd, UsdPhysics

from z_parkour.assets.robots.g1_23 import G1_23DOF_CFG, G1_23DOF_DOF_ORDER


def test_g1_23_model():
    """The packaged USD layers must compose into the expected robot."""
    stage = Usd.Stage.Open(G1_23DOF_CFG.spawn.usd_path)
    assert stage.GetDefaultPrim().IsValid()
    joints = {prim.GetName() for prim in stage.Traverse() if prim.IsA(UsdPhysics.RevoluteJoint)}
    assert len(joints) == 23
    assert joints == set(G1_23DOF_DOF_ORDER)
