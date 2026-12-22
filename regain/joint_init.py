"""Joint geographic initialization: write one attempt's inputs and run the ``joint_init`` solver.

The solver (``native/joint_init``) estimates the keyframe poses, velocities,
one shared IMU bias and the map landmarks of 3 to 5 accepted map keyframes from
IMU preintegration, map-landmark reprojection and map-landmark positions, and
writes the state and covariance a new filter session starts from
(``init/init.txt``, ``initial_covariance.txt``, ``bias.txt``, ``summary.json``).
"""
import json
import subprocess
from pathlib import Path

import numpy as np

from . import paths
from .filter.bootstrap import write_native_config


class JointFailed(RuntimeError):
    """The solver rejected the window (``init/failure.json`` holds the reason)."""


def _number(x):
    return repr(float(x))


def write_input(path, cal, window, pixel_sigma, bias_prior=None, velocity_prior=None):
    bias = [float(v) for v in bias_prior] if bias_prior else [0., 0.]
    velocity = float(velocity_prior) if velocity_prior else 0.
    if len(bias) != 2 or (bias_prior and min(bias) <= 0) or (velocity_prior and velocity <= 0):
        raise ValueError('joint-initialization priors must be positive')
    lines = ['GEOVINS_JOINT_INPUT 1', ' '.join(_number(cal[x]) for x in ('fx', 'fy', 'cx', 'cy', 'width')),
             ' '.join(_number(v) for row in cal['T_cam_imu'] for v in row),
             ' '.join(_number(v) for v in (cal['imu_noise']['gyroscope_noise_density'],
                                           cal['imu_noise']['accelerometer_noise_density'],
                                           cal.get('gravity_m_s2', 9.8066))),
             ' '.join(_number(v) for v in cal.get('map_prior_sigma_m', [1, 1, 2])), _number(pixel_sigma),
             '%s %s %s' % (_number(bias[0]), _number(bias[1]), _number(velocity)), str(len(window))]
    for keyframe in window:
        obs = keyframe['observations']
        lines.append('%d %s %s %s %d' % (int(keyframe['frame']), _number(keyframe['time']),
                                         ' '.join(_number(v) for row in keyframe['R_IE'] for v in row),
                                         ' '.join(_number(v) for v in keyframe['pI']), len(obs)))
        lines.extend('%d %s' % (int(o[0]), ' '.join(_number(v) for v in o[1:6])) for o in obs)
    Path(path).write_text('\n'.join(lines) + '\n')


def solve(directory, cal, window, imu, velocity_prior=None, bias_prior=None, binary=None):
    """Solve one window in a new ``directory``; returns ``init/summary.json``.

    ``window``: keyframes with frame, time, R_IE, pI and map observations
    ``[id, u, v, e, n, u]``. ``imu``: rows ``[t, wx, wy, wz, ax, ay, az]``.
    """
    directory = Path(directory)
    write_native_config(directory, cal)
    (directory / 'window.json').write_text(json.dumps(window))
    np.savetxt(str(directory / 'imu.csv'), imu, delimiter=',', header='timestamp,wx,wy,wz,ax,ay,az', comments='')
    pixel_sigma = 1.5 * cal['width'] / 1024
    text = directory / 'joint_input_cpp.txt'
    out = directory / 'init'
    write_input(text, cal, window, pixel_sigma, bias_prior, velocity_prior)
    binary = Path(binary) if binary is not None else paths.binary('joint_init')
    with (directory / 'joint.log').open('x') as log:
        code = subprocess.call([str(binary), str(text), str(directory / 'imu.csv'), str(out)],
                               stdout=log, stderr=subprocess.STDOUT)
    if code != 0:
        if not (out / 'failure.json').exists():
            out.mkdir(parents=True, exist_ok=True)
            (out / 'failure.json').write_text(json.dumps({'error': 'joint_init exit %d' % code}))
        raise JointFailed(json.loads((out / 'failure.json').read_text()).get('error', 'joint_init failed'))
    return json.loads((out / 'summary.json').read_text())
