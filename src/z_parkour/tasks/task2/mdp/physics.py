"""Physics presets for tracking environments on Newton/MJWarp."""

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg


def simple_physics_cfg() -> NewtonCfg:
    return NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            njmax=1000,
            nconmax=200,
            cone="pyramidal",
            integrator="implicitfast",
            impratio=1.0,
            use_mujoco_contacts=False,
        ),
        collision_cfg=NewtonCollisionPipelineCfg(
            max_triangle_pairs=None,
        ),
        num_substeps=2,
        debug_mode=False,
    )
