"""Small rotation and angle helpers that need only NumPy.

Conventions: map frame ENU (east, north, up). The native filter reports JPL
quaternions ``[x, y, z, w]`` of the global-to-IMU rotation; their numbers equal
the Hamilton quaternion of the IMU-to-global rotation, so ``quat_to_matrix``
of a JPL state quaternion gives ``R_ItoE``.
"""
import math

import numpy as np


def wrap_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def rotation_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


def quat_to_matrix(q):
    """Rotation matrix of a Hamilton quaternion ``[x, y, z, w]`` (scipy ``from_quat`` convention)."""
    x, y, z, w = (float(v) for v in q)
    n = x * x + y * y + z * z + w * w
    if not n > 0:
        raise ValueError('zero quaternion')
    s = 2. / n
    return np.array([
        [1. - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
        [s * (x * y + z * w), 1. - s * (x * x + z * z), s * (y * z - x * w)],
        [s * (x * z - y * w), s * (y * z + x * w), 1. - s * (x * x + y * y)]])


def euler_xyz_to_matrix(roll, pitch, yaw):
    """scipy ``Rotation.from_euler('xyz', [roll, pitch, yaw]).as_matrix()`` (extrinsic x, y, z)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    rx = np.array([[1., 0., 0.], [0., cr, -sr], [0., sr, cr]])
    ry = np.array([[cp, 0., sp], [0., 1., 0.], [-sp, 0., cp]])
    return rotation_z(yaw) @ ry @ rx


def jpl_global_to_imu(q):
    """OpenVINS ``quat_2_Rot`` for a JPL quaternion ``[x, y, z, w]`` (global-to-IMU)."""
    v, w = np.asarray(q[:3], dtype=float), float(q[3])
    skew = np.array([[0., -v[2], v[1]], [v[2], 0., -v[0]], [-v[1], v[0], 0.]])
    return (2. * w * w - 1.) * np.eye(3) - 2. * w * skew + 2. * np.outer(v, v)


def heading_offset(R_ItoE, yaw_enu_rad):
    """Angle about up that turns the IMU forward axis of ``R_ItoE`` to ``yaw_enu_rad``."""
    return wrap_angle(float(yaw_enu_rad) - math.atan2(R_ItoE[1, 0], R_ItoE[0, 0]))


def camera_pose(position_enu, quaternion_jpl, T_cam_imu):
    """Camera centre (ENU) and ``R_CtoE`` of an IMU state."""
    R = quat_to_matrix(quaternion_jpl)
    ext = np.asarray(T_cam_imu, dtype=float)
    R_CtoE = R @ ext[:3, :3].T
    return np.asarray(position_enu, dtype=float) - R_CtoE @ ext[:3, 3], R_CtoE


def heading_axes(R_CtoE):
    """Ground axes: ``ux`` is image x projected on the ground, ``uy`` the image-down side."""
    ux = np.array([1., 0.])
    uy = np.array([0., -1.])
    ax = np.asarray(R_CtoE)[:2, 0]
    if np.linalg.norm(ax) > 1e-6:
        ux = ax / np.linalg.norm(ax)
        uy = np.array([ux[1], -ux[0]])
        if np.asarray(R_CtoE)[:2, 1] @ uy < 0:
            uy = -uy
    return ux, uy
