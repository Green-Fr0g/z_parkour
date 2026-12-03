"""Newton MJWarp contact force and moment labels for terrain contacts."""

import numpy as np
import torch
import warp as wp
from mujoco_warp._src.support import contact_force_fn
from mujoco_warp._src.types import vec5

from isaaclab_newton.physics.mjwarp_manager import NewtonMJWarpManager


@wp.kernel(enable_backward=False)
def _accumulate_wrench(
    cone: int,
    count: wp.array(dtype=int),
    geom: wp.array(dtype=wp.vec2i),
    worlds: wp.array(dtype=int),
    contact_pos: wp.array(dtype=wp.vec3),
    frame: wp.array(dtype=wp.mat33),
    friction: wp.array(dtype=vec5),
    dimensions: wp.array(dtype=int),
    addresses: wp.array2d(dtype=int),
    constraint_forces: wp.array2d(dtype=float),
    constraint_capacity: int,
    geom_to_shape: wp.array2d(dtype=int),
    geom_to_body: wp.array(dtype=int),
    body_pos: wp.array2d(dtype=wp.vec3),
    shape_body: wp.array(dtype=int),
    terrain_shape: wp.array(dtype=bool),
    body_slots: wp.array(dtype=int),
    weight: float,
    out: wp.array3d(dtype=float),
):
    contact = wp.tid()
    if contact >= count[0] or addresses[contact, 0] < 0:
        return
    world = worlds[contact]
    pair = geom[contact]
    shape_a = geom_to_shape[world, pair[0]]
    shape_b = geom_to_shape[world, pair[1]]
    if shape_a < 0 or shape_b < 0:
        return

    robot_geom = -1
    body = -1
    sign = 1.0
    if terrain_shape[shape_a]:
        robot_geom = pair[1]
        body = shape_body[shape_b]
    elif terrain_shape[shape_b]:
        robot_geom = pair[0]
        body = shape_body[shape_a]
        sign = -1.0
    if body < 0 or body_slots[body] < 0:
        return

    # The solver reports the load on the second geom about the contact point.
    wrench = sign * contact_force_fn(
        cone,
        frame,
        friction,
        dimensions,
        addresses,
        constraint_forces,
        constraint_capacity,
        count,
        world,
        contact,
        True,
    )
    force = wp.spatial_top(wrench)
    lever = contact_pos[contact] - body_pos[world, geom_to_body[robot_geom]]
    moment = wp.spatial_bottom(wrench) + wp.cross(lever, force)
    slot = body_slots[body]
    for axis in range(3):
        wp.atomic_add(out, world, slot, axis, weight * force[axis])
        wp.atomic_add(out, world, slot, axis + 3, weight * moment[axis])


class NewtonContactWrench:
    """Accumulate the mean wrench over one physics tick on the device."""

    def __init__(self, model, body_names: tuple[str, ...], terrain_path: str):
        slots = {name: i for i, name in enumerate(body_names)}
        body_slots = np.array([slots.get(label.rsplit("/", 1)[-1], -1) for label in model.body_label], dtype=np.int32)
        worlds = model.body_world.numpy()
        selected = (body_slots >= 0) & (worlds >= 0)
        counts = np.bincount(
            worlds[selected] * len(body_names) + body_slots[selected], minlength=model.world_count * len(body_names)
        )
        if not np.all(counts == 1):
            raise ValueError(f"Expected one of each monitored contact link per world: {body_names}")
        terrain = [path == terrain_path or path.startswith(terrain_path + "/") for path in model.shape_label]
        if not any(terrain):
            raise ValueError(f"No Newton collision shapes found under {terrain_path}.")
        self._terrain = wp.array(terrain, dtype=bool, device=model.device)
        self._body_slots = wp.array(body_slots, dtype=int, device=model.device)
        self.values = wp.zeros((model.world_count, len(body_names), 6), dtype=float, device=model.device)

    def accumulate(self, solver, weight: float) -> None:
        data = solver.mjw_data
        model = solver.model
        contact = data.contact
        wp.launch(
            _accumulate_wrench,
            dim=data.naconmax,
            inputs=[
                solver.mjw_model.opt.cone,
                data.nacon,
                contact.geom,
                contact.worldid,
                contact.pos,
                contact.frame,
                contact.friction,
                contact.dim,
                contact.efc_address,
                data.efc.force,
                data.njmax,
                solver.mjc_geom_to_newton_shape,
                solver.mjw_model.geom_bodyid,
                data.xpos,
                model.shape_body,
                self._terrain,
                self._body_slots,
                weight,
            ],
            outputs=[self.values],
            device=model.device,
        )

    def snapshot(self) -> torch.Tensor:
        """Copy this tick's wrench before the solver overwrites the buffer."""
        values = wp.to_torch(self.values)
        if not values.is_cuda:
            return values.clone()
        solver_stream = wp.stream_to_torch(wp.get_stream(self.values.device))
        caller_stream = torch.cuda.current_stream(values.device)
        with torch.cuda.stream(solver_stream):
            result = values.clone()
        caller_stream.wait_stream(solver_stream)
        result.record_stream(caller_stream)
        return result


class NewtonMJWarpWrenchManager(NewtonMJWarpManager):
    """Record after each solve, before the next substep overwrites contact data."""

    contact_wrench: NewtonContactWrench | None = None

    @classmethod
    def _run_solver_substeps(cls, contacts) -> None:
        if cls.contact_wrench is not None:
            cls.contact_wrench.values.zero_()
        super()._run_solver_substeps(contacts)

    @classmethod
    def _step_solver(cls, state_0, state_1, control, contacts, substep_dt) -> None:
        super()._step_solver(state_0, state_1, control, contacts, substep_dt)
        if cls.contact_wrench is not None:
            cls.contact_wrench.accumulate(cls._solver, 1.0 / cls._num_substeps)

    @classmethod
    def clear(cls) -> None:
        super().clear()
        cls.contact_wrench = None
