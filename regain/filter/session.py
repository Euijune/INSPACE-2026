"""Owner of one ``native_regain`` process and its line protocol on stdin/stdout.

Sensor commands: ``I`` (IMU), ``F`` (frame with tracked features), ``G`` (map
landmark observations), ``B`` (bearings of map tracks), ``K`` (keyframe
links). Geographic pose measurements use ``YB``/``YE`` (see
``packets.send_observations`` and ``native/regain_filter/src/PROTOCOL.md``).
The covariance inflation method is selected once per session with ``YM``.
Every reply is one line starting with ``A`` or ``S``; multi-field ``A YC``
lines that the filter prints after accepted updates are written to
``clone_relative.log`` and are not replies.
"""
import json
import math
import os
import re
import select
import subprocess
import time
from pathlib import Path

import numpy as np

from .. import paths

G_FIELDS = ('initialized', 'bearing_ok', 'position_ok', 'bearing_rejected', 'position_rejected', 'init_rejected',
            'landmarks', 'pending')
K_FIELDS = ('bearing_ok', 'bearing_rejected', 'msckf_features', 'retired_lost', 'retired_failed',
            'slam_features', 'slam_promoted', 'slam_init_failed', 'slam_updated', 'slam_rejected', 'slam_marg_lost',
            'slam_marg_failed', 'klt_msckf_total', 'klt_msckf_passed')
_ESCAPE = re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]')
# Environment switches of the native source that must stay at their defaults.
_NATIVE_ENVIRONMENT_PREFIXES = ('GAZEBO_ALIGNED_GEOVINS_', 'REGAIN_MAP_OFFSET_')
INFLATION_METHODS = ('none', 'fut', 'fut-capped', 'independent', 'shared', 'shared-no-landmarks',
                     'shared-vertical', 'shared-timeout', 'full', 'without-m5', 'without-m5-m2', 'm1-m4', 'without-m1')


def roundoff_psd(value, name):
    """Remove only floating-point negative eigenvalues; materially indefinite inputs fail."""
    p = np.asarray(value, dtype=float)
    if p.ndim != 2 or p.shape[0] != p.shape[1] or not p.size or not np.isfinite(p).all():
        raise ValueError('{}: finite square covariance required'.format(name))
    scale = float(np.max(np.abs(p)))
    if scale == 0:
        return p.copy()
    normalized = p / scale
    budget = 64 * p.shape[0] * np.finfo(float).eps
    if np.max(np.abs(normalized - normalized.T)) > budget:
        raise ValueError('{}: asymmetric beyond roundoff'.format(name))
    symmetric = normalized * .5 + normalized.T * .5
    eigenvalues, vectors = np.linalg.eigh(symmetric)
    if eigenvalues[0] < -budget:
        raise ValueError('{}: indefinite beyond roundoff'.format(name))
    if eigenvalues[0] < 0:
        symmetric = (vectors * np.maximum(eigenvalues, 0.)) @ vectors.T
    return (symmetric * .5 + symmetric.T * .5) * scale


def parse_state(line):
    """``S frame time p3 qJPL4 v3 P225`` to a state dict (IMU position/velocity in map ENU)."""
    fields = line.split()
    if len(fields) != 238 or fields[0] != 'S':
        raise ValueError('S frame time p3 qJPL4 v3 P225 required')
    frame = int(fields[1])
    stamp = float(fields[2])
    p = np.array(fields[3:6], float)
    q = np.array(fields[6:10], float)
    v = np.array(fields[10:13], float)
    if frame < 0 or not np.isfinite(stamp) or stamp < 0 or not np.isfinite(np.r_[p, q, v]).all():
        raise ValueError('invalid native state')
    if not np.isclose(q @ q, 1, atol=1e-9, rtol=0):
        raise ValueError('unit JPL quaternion required')
    P = roundoff_psd(np.array(fields[13:], float).reshape(15, 15), 'native IMU posterior')
    return dict(frame=frame, stamp_us=int(round(stamp * 1e6)), position_enu=p, quaternion_jpl=q, velocity_enu=v,
                covariance=P)


def parse_reply(reply, fields):
    parts = reply.split()
    if not parts or parts[0] != 'A':
        raise ValueError('native acknowledgement required')
    values = [int(x) for x in parts[1:]]
    return {name: (values[i] if i < len(values) else 0) for i, name in enumerate(fields)}


def method_arguments(horizontal_cap_m, method='none', position_process_noise=None):
    """Native options for a session; the comparison method is selected later with ``YM``."""
    if method not in INFLATION_METHODS:
        raise ValueError('unknown covariance inflation method: ' + str(method))
    args = ['--regain-inflation', method, '--regain-horizontal-cap-m', repr(float(horizontal_cap_m))]
    if position_process_noise is not None:
        if method != 'none' or not math.isfinite(position_process_noise) or position_process_noise < 0:
            raise ValueError('position process noise requires a finite nonnegative rate and no inflation')
        args.extend(['--regain-position-process-noise', repr(float(position_process_noise))])
    return args


class SessionSettings(object):
    """Fixed command-line settings of every filter session of one run."""

    def __init__(self, binary=None, max_depth=120., max_track=30, pixel_sigma=1.875, landmark_cap=50,
                 min_observations=3, slam_cap=25, slam_delay_s=2.0, slam_in_update=25, msckf_min_obs=2,
                 msckf_cap=100, native_args=(), quiet=False, input_log=False, environment=None):
        self.binary = Path(binary) if binary is not None else paths.binary('native_regain')
        self.max_depth = float(max_depth)
        self.max_track = int(max_track)
        self.pixel_sigma = float(pixel_sigma)
        self.landmark_cap = int(landmark_cap)
        self.min_observations = int(min_observations)
        self.slam_cap = int(slam_cap)
        self.slam_delay_s = float(slam_delay_s)
        self.slam_in_update = int(slam_in_update)
        self.msckf_min_obs = int(msckf_min_obs)
        self.msckf_cap = int(msckf_cap)
        self.native_args = list(native_args)
        self.quiet = bool(quiet)
        self.input_log = bool(input_log)
        # Variables set in the filter's environment (after the native source switches are cleared).
        self.environment = dict(environment or {})


class NativeSession(object):
    def __init__(self, directory, settings):
        """Start the filter on ``directory/init`` (written by the bootstrap or the joint solver)."""
        self.directory = Path(directory)
        self.settings = settings
        if settings.quiet:
            err_path = state_path = os.devnull
        else:
            err_path, state_path = str(self.directory / 'native.stderr'), str(self.directory / 'native_states.csv')
        self.log = open(err_path, 'w' if err_path == os.devnull else 'x')
        s = settings
        argv = [str(s.binary), str(self.directory), str(self.directory / 'init'), state_path, 'geo',
                str(s.max_depth), str(s.max_track), str(s.pixel_sigma), str(s.pixel_sigma), str(s.landmark_cap),
                'live', str(s.min_observations), str(s.slam_cap), repr(float(s.slam_delay_s)), str(s.slam_in_update),
                str(s.msckf_min_obs), str(s.msckf_cap)] + list(s.native_args)
        self.input_log = None
        if s.input_log:
            (self.directory / 'native_argv.json').write_text(json.dumps(argv))
            self.input_log = open(str(self.directory / 'native_input.log'), 'x', buffering=1)
        environment = {key: value for key, value in os.environ.items()
                       if not key.startswith(_NATIVE_ENVIRONMENT_PREFIXES)}
        environment.update(getattr(s, 'environment', None) or {})
        self.process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                                        universal_newlines=True, bufsize=1, env=environment)
        self._read_buffer = b''
        self.reply_timeout_s = 5.0
        self.last_imu = -math.inf
        self.last_frame = -math.inf
        self.last_frame_id = -1

    def _record_clone_trace(self, result):
        # The three-field "A YC 1" acknowledgement belongs to the covariance probe and is a reply.
        if not result.startswith('A YC ') or ' ' not in result[5:]:
            return False
        if not self.settings.quiet:
            with (self.directory / 'clone_relative.log').open('a') as log:
                log.write(result + '\n')
        return True

    def send(self, line):
        """Send one command and return its reply line."""
        if self.process.poll() is not None:
            raise RuntimeError('native filter exited')
        self.process.stdin.write(line + '\n')
        self.process.stdin.flush()
        if self.input_log is not None:
            self.input_log.write(line + '\n')
        deadline = time.monotonic() + self.reply_timeout_s
        while True:
            if b'\n' in self._read_buffer:
                raw, self._read_buffer = self._read_buffer.split(b'\n', 1)
                result = _ESCAPE.sub('', raw.decode('utf-8')).strip()
                if self._record_clone_trace(result):
                    continue
                if result.startswith(('S ', 'A ')):
                    return result
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([self.process.stdout], [], [], remaining)[0]:
                raise TimeoutError('native filter reply exceeded {} seconds'.format(self.reply_timeout_s))
            chunk = os.read(self.process.stdout.fileno(), 65536)
            if not chunk:
                raise RuntimeError('native filter output closed')
            self._read_buffer += chunk

    # Older hosts call the private name.
    _send = send

    def select_method(self, method):
        """Select the covariance inflation method of this session (once, after initialization)."""
        reply = self.send('YM ' + method)
        if reply != 'A YM ' + method:
            raise RuntimeError('native filter did not select {}: {}'.format(method, reply))

    def imu(self, sample):
        v = np.asarray(sample, float)
        if v.shape != (7,) or not np.isfinite(v).all() or v[0] <= self.last_imu:
            raise ValueError('ordered finite IMU sample required')
        self.send('I ' + ' '.join(map(repr, v.tolist())))
        self.last_imu = float(v[0])

    def frame(self, frame_id, time_s, tracks, keyframe=False):
        if not math.isfinite(time_s) or time_s <= self.last_frame or time_s > self.last_imu or frame_id <= self.last_frame_id:
            raise ValueError('new frame covered by IMU required')
        entries = []
        for i, u, v in tracks:
            if i < 0 or not np.isfinite([u, v]).all():
                raise ValueError('invalid feature')
            entries.extend([str(int(i)), repr(float(u)), repr(float(v))])
        result = parse_state(self.send('F {} {!r} {} {} '.format(frame_id, time_s, int(keyframe), len(tracks))
                                       + ' '.join(entries)))
        self.last_frame = time_s
        self.last_frame_id = frame_id
        return result

    def map_update(self, capture_s, observations):
        if not math.isfinite(capture_s) or capture_s > self.last_frame:
            raise ValueError('map capture must precede current state')
        rows = []
        for obs in observations:
            if len(obs) != 6 or not np.isfinite(obs).all() or obs[0] < 0:
                raise ValueError('map ID pixel2 ENU3 required')
            rows.append(str(int(obs[0])) + ' ' + ' '.join(repr(float(v)) for v in obs[1:]))
        reply = parse_reply(self.send('G {!r} {} '.format(capture_s, len(rows)) + ' '.join(rows)), G_FIELDS)
        result = dict(capture_s=capture_s, state_s=self.last_frame, updated=reply['bearing_ok'])
        result.update(reply)
        return result

    def bearing_update(self, capture_s, tracks):
        if not math.isfinite(capture_s) or capture_s > self.last_frame:
            raise ValueError('historical bearing capture required')
        rows = []
        for row in tracks:
            if len(row) != 3 or row[0] < 0 or not np.isfinite(row).all():
                raise ValueError('bearing ID pixel2 required')
            rows.append(str(int(row[0])) + ' ' + ' '.join(repr(float(x)) for x in row[1:]))
        return parse_reply(self.send('B {!r} {} '.format(capture_s, len(rows)) + ' '.join(rows)),
                           ('zero', 'bearing_ok', 'bearing_rejected'))

    def keyframe_links(self, capture_s, previous_s, features):
        if not np.isfinite([capture_s, previous_s]).all() or not previous_s < capture_s <= self.last_frame:
            raise ValueError('ordered historical keyframes required')
        rows = []
        for row in features:
            if len(row) != 7 or not np.isfinite(row).all() or row[0] < 0 or row[5] not in (0, 1) or row[6] not in (0, 1):
                raise ValueError('invalid keyframe link')
            rows.append(str(int(row[0])) + ' ' + ' '.join(repr(float(x)) for x in row[1:5]) + ' '
                        + str(int(row[5])) + ' ' + str(int(row[6])))
        return parse_reply(self.send('K {!r} {!r} {} '.format(capture_s, previous_s, len(rows)) + ' '.join(rows)),
                           K_FIELDS)

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.write('E\n')
            self.process.stdin.flush()
            tail, _ = self.process.communicate(timeout=10)
            if self.input_log is not None:
                self.input_log.write('E\n')
            for line in (self._read_buffer.decode('utf-8') + tail).splitlines():
                self._record_clone_trace(line.strip())
            self._read_buffer = b''
        self.log.close()
        if self.input_log is not None:
            self.input_log.close()
            self.input_log = None
