"""Pre-initialization filter start and the per-session native configuration files."""
import json
import math
from pathlib import Path

import numpy as np

from ..geometry import euler_xyz_to_matrix


def stationary_initial_state(imu, position, yaw, window_s=2., accel_threshold=.1, gravity=9.8066):
    """Roll/pitch from the mean accelerometer of the older half window, given position and yaw, zero velocity."""
    x = np.asarray(imu, dtype=float)
    p = np.asarray(position, dtype=float)
    if x.ndim != 2 or x.shape[1] != 7 or len(x) < 4 or not np.isfinite(x).all() or p.shape != (3,) or not np.isfinite(p).all():
        raise ValueError('invalid stationary window')
    if not all(math.isfinite(v) for v in (yaw, window_s, accel_threshold, gravity)) or min(window_s, accel_threshold, gravity) <= 0:
        raise ValueError('invalid stationary settings')
    if np.any(np.diff(x[:, 0]) <= 0) or x[-1, 0] - x[0, 0] < window_s - 1e-9:
        raise ValueError('insufficient ordered IMU window')
    end = x[-1, 0]
    old = x[(x[:, 0] > end - window_s) & (x[:, 0] <= end - window_s / 2)]
    new = x[x[:, 0] > end - window_s / 2]
    for half in (old, new):
        if len(half) < 2:
            raise ValueError('insufficient window')
        if np.sqrt(np.sum((half[:, 4:] - half[:, 4:].mean(axis=0)) ** 2) / (len(half) - 1)) > accel_threshold:
            raise ValueError('IMU is not stationary')
    a = old[:, 4:].mean(axis=0)
    if np.linalg.norm(a) < 1e-8:
        raise ValueError('invalid stationary gravity')
    roll = math.atan2(a[1], a[2])
    pitch = math.atan2(-a[0], math.hypot(a[1], a[2]))
    R = euler_xyz_to_matrix(roll, pitch, yaw).T
    return dict(timestamp_s=float(old[-1, 0]), R_GtoI=R, position=p.copy(), velocity=np.zeros(3),
                bias=np.r_[old[:, 1:4].mean(axis=0), a - R @ np.array([0., 0., gravity])],
                covariance=np.diag([.0004] * 3 + [.0025] * 3 + [.0001] * 3 + [.0004] * 6))


def write_native_config(directory, cal):
    """Camera, extrinsics, IMU noise, gravity and map prior for one native session directory."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    ext = np.asarray(cal['T_cam_imu'])
    noise = cal['imu_noise']
    values = ([cal['width'], cal['height']] + list(ext[:3, :3].ravel()) + list(ext[:3, 3])
              + [noise[n] for n in ('gyroscope_noise_density', 'accelerometer_noise_density',
                                    'gyroscope_random_walk', 'accelerometer_random_walk')]
              + [cal['gravity_m_s2']] + list(cal['map_prior_sigma_m']))
    (directory / 'native_config.txt').write_text(' '.join(map(str, values)))
    (directory / 'calibration.json').write_text(json.dumps(cal))
    (directory / 'native_config.json').write_text(json.dumps(dict(
        max_depth_m=float(cal['fi_max_dist']), depth_config_key='fi_max_dist',
        openvins_config=cal.get('openvins_config'), calibration=cal), indent=2))


def write_bootstrap(directory, cal, state):
    """Write ``directory/init`` for a session that starts from ``stationary_initial_state``."""
    directory = Path(directory)
    write_native_config(directory, cal)
    (directory / 'init').mkdir()
    np.savetxt(str(directory / 'init/init.txt'),
               np.r_[state['timestamp_s'], [cal[k] for k in ('fx', 'fy', 'cx', 'cy')], state['R_GtoI'].ravel(),
                     state['position'], state['velocity']][None])
    np.savetxt(str(directory / 'init/initial_covariance.txt'), state['covariance'])
    np.savetxt(str(directory / 'init/bias.txt'), state['bias'][None])
