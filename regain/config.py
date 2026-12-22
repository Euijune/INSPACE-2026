"""Versioned settings: observation noise, comparison methods, delay schedules, routes.

All files live under ``configs/regain/`` unless a path is given explicitly.
"""
import json
import math
from pathlib import Path

import numpy as np

from . import paths

# Comparison method name (used in configs, run folders and reports) -> native inflation operator.
METHODS = {
    'none': 'none',
    'REGAIN': 'shared',
    'FUT': 'fut',
    'capped_FUT': 'fut-capped',
    'independent': 'independent',
    'no_landmarks': 'shared-no-landmarks',
    'vertical': 'shared-vertical',
}

OBSERVATION_KEYS = {
    'search_radius_m', 'match_covariance_scale', 'extra_sigma_en_m', 'extra_sigma_yaw_deg',
    'grid_process_en_m2_per_s', 'grid_process_yaw_deg2_per_s',
}
_OPTIONAL_MATRICES = {'extra_covariance_enu_yaw', 'fixed_observation_covariance_enu_yaw'}
_OPTIONAL_OTHER = {'distance_covariance_correction', 'position_process_noise_m2_per_s', 'description'}


def read_json(path):
    return json.loads(Path(path).read_text())


def method_operator(method):
    """Native operator of a comparison method; native operator names are accepted as well."""
    if method in METHODS:
        return METHODS[method]
    if method in METHODS.values():
        return method
    raise ValueError('unknown comparison method {!r}; expected one of {}'.format(method, ', '.join(METHODS)))


def validate_observation(settings):
    """Check and normalize the geographic observation settings (search radius, R)."""
    keys = set(settings)
    if not OBSERVATION_KEYS <= keys or keys - OBSERVATION_KEYS - _OPTIONAL_MATRICES - _OPTIONAL_OTHER:
        raise ValueError('Expected observation settings: {}'.format(', '.join(sorted(OBSERVATION_KEYS))))
    values = {}
    for key, value in settings.items():
        if key == 'description':
            continue
        if key == 'distance_covariance_correction':
            if type(value) is not bool:
                raise ValueError('Distance covariance correction must be boolean')
            values[key] = value
            continue
        if key in _OPTIONAL_MATRICES:
            matrix = np.asarray(value, dtype=float)
            if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                    or not np.allclose(matrix, matrix.T, rtol=1e-12, atol=0.)
                    or np.linalg.eigvalsh(matrix)[0] < 0.):
                raise ValueError('Extra covariance must be a symmetric positive semidefinite 3x3 matrix')
            matrix = (matrix + matrix.T) * .5
            if key == 'fixed_observation_covariance_enu_yaw':
                np.linalg.cholesky(matrix)
            values[key] = matrix.tolist()
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError('Expected a finite number for ' + key)
        if value < 0 or (key in ('search_radius_m', 'match_covariance_scale') and value == 0):
            raise ValueError('Invalid scale or dispersion for ' + key)
        values[key] = float(value)
    return values


def load_observation(path=None):
    return validate_observation(read_json(paths.config_path(path or 'regain/observation.json')))


def horizontal_cap_m(observation):
    """Inflation cap on the horizontal 1-sigma: one third of the search radius."""
    return observation['search_radius_m'] / 3.


class DelaySequence(object):
    """Zero-based matching-request numbers mapped to externally sampled seconds.

    A ``closed_loop_capture`` schedule also supplies the gap after each
    application before the next request may be issued, the seed-request
    timing, the camera delivery lag and the frame alignment.
    """

    def __init__(self, seed, compute_s, closed_loop=None):
        if type(seed) is not int or seed < 0 or not compute_s:
            raise ValueError('A nonnegative integer seed and at least one delay are required')
        self.seed = seed
        self.compute_s = tuple(float(s) for s in compute_s)
        if any(not math.isfinite(s) or s < 0 for s in self.compute_s):
            raise ValueError('Sampled delays must be finite nonnegative seconds')
        self.closed_loop = closed_loop
        self.frame_delivery_lag_s = 0. if closed_loop is None else closed_loop['frame_delivery_lag_s']
        if closed_loop is not None:
            groups = (closed_loop['post_apply_gap_s'], closed_loop['seed_capture_to_apply_s'],
                      closed_loop['seed_post_apply_gap_s'])
            if (any(len(group) != len(self.compute_s) for group in groups)
                    or any(not math.isfinite(x) or x < 0 for group in groups for x in group)
                    or not math.isfinite(self.frame_delivery_lag_s) or self.frame_delivery_lag_s < 0
                    or not math.isfinite(closed_loop['frame_alignment_s'])
                    or closed_loop['frame_alignment_s'] < 0):
                raise ValueError('Invalid closed-loop replay timing sequence')

    @classmethod
    def from_file(cls, path, seed=None):
        data = read_json(path)
        if seed is not None and data['seed'] != seed:
            raise ValueError('Delay file seed does not match the requested repeat')
        provenance = data.get('schedule')
        if provenance not in (None, 'closed_loop_capture'):
            raise ValueError('Unknown delay schedule')
        return cls(int(data['seed']), data['compute_s'], closed_loop=data if provenance else None)

    def at(self, index):
        try:
            return self.compute_s[index]
        except IndexError:
            raise ValueError('Delay sample missing for request {}'.format(index))

    def capture_timing(self, index, mode):
        if self.closed_loop is None:
            return None
        data = self.closed_loop
        if mode == 'seed':
            age, gap = data['seed_capture_to_apply_s'][index], data['seed_post_apply_gap_s'][index]
        else:
            age, gap = self.at(index), data['post_apply_gap_s'][index]
        return age, max(0., gap - data['frame_alignment_s'])


class DelayBranch(object):
    """Initialization requests use ``prefix``; from the filter exchange on, ``suffix`` (by absolute request number)."""

    def __init__(self, prefix, suffix):
        self.prefix = prefix
        self.suffix = suffix
        self.seed = prefix.seed
        self.closed_loop = getattr(prefix, 'closed_loop', None)
        self.frame_delivery_lag_s = prefix.frame_delivery_lag_s
        if suffix.frame_delivery_lag_s != self.frame_delivery_lag_s:
            raise ValueError('Delay samples disagree about camera delivery lag')
        self.first_suffix_index = None

    def start(self, index):
        if self.first_suffix_index is not None:
            raise ValueError('Delay sequence was already switched at the filter exchange')
        self.first_suffix_index = index

    def sequence(self, index):
        if self.first_suffix_index is not None and index >= self.first_suffix_index:
            return self.suffix
        return self.prefix

    def at(self, index):
        return self.sequence(index).at(index)

    def capture_timing(self, index, mode):
        return self.sequence(index).capture_timing(index, mode)


def delay_file(name):
    """``configs/regain/delays/<name>.json`` for a schedule name such as ``7411``, or an explicit path."""
    candidate = Path(str(name))
    if candidate.suffix == '.json' or candidate.is_file():
        return paths.config_path(candidate)
    return paths.configs() / 'regain' / 'delays' / 'delay_{}.json'.format(name)


def load_routes(path=None):
    return read_json(paths.config_path(path or 'regain/routes.json'))


def route_settings(route, path=None):
    """Settings of one simulation route (region, surface, feature depth, flight height)."""
    catalog = load_routes(path)
    if route not in catalog['routes']:
        raise ValueError('unknown route {!r}; expected one of {}'.format(route, ', '.join(catalog['routes'])))
    settings = dict(catalog['defaults'])
    settings.update(catalog['routes'][route])
    settings['name'] = route
    settings['surface'] = paths.config_path(settings['surface'])
    return settings


def joint_settings(path=None):
    return read_json(paths.config_path(path or 'regain/joint_init.json'))
