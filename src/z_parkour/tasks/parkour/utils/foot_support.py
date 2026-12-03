"""Warp kernels for querying terrain support under the robot's feet."""

import warp as wp


@wp.kernel
def _sole_support(
    mesh: wp.uint64,
    foot_pos: wp.array2d(dtype=wp.vec3),
    foot_rot: wp.array2d(dtype=wp.quat),
    sole_local_x_start: float,
    sole_local_x_spacing: float,
    sole_local_y_start: float,
    sole_local_y_spacing: float,
    sole_local_z: float,
    support: wp.array3d(dtype=float),
):
    env, foot, point = wp.tid()
    local = wp.vec3(
        sole_local_x_start + sole_local_x_spacing * float(point // 3),
        sole_local_y_start + sole_local_y_spacing * float(point % 3),
        sole_local_z,
    )
    pos = foot_pos[env, foot] + wp.quat_rotate(foot_rot[env, foot], local)
    query = wp.mesh_query_point_no_sign(mesh, pos, 0.20)
    score = 0.0
    if query.result:
        normal = wp.mesh_eval_face_normal(mesh, query.face)
        if normal[2] > 0.7:
            surface = wp.mesh_eval_position(mesh, query.face, query.u, query.v)
            distance = wp.length(surface - pos)
            score = 1.0 / (1.0 + wp.exp((distance - 0.03) / 0.01))
    support[env, foot, point] = score
