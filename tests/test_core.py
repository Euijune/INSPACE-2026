"""Unit checks of the pure parts of the core package (no GPU, no data, no native build)."""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from regain import config, geometry  # noqa: E402
from regain.filter.packets import send_observations  # noqa: E402
from regain.matching.candidates import fit_candidates  # noqa: E402
from regain.rasters import Affine  # noqa: E402


def test_quaternion_matches_scipy():
    from scipy.spatial.transform import Rotation
    rng = np.random.RandomState(3)
    for _ in range(20):
        q = rng.randn(4)
        q /= np.linalg.norm(q)
        assert np.allclose(geometry.quat_to_matrix(q), Rotation.from_quat(q).as_matrix(), atol=1e-12)
        angles = rng.uniform(-1, 1, 3)
        assert np.allclose(geometry.euler_xyz_to_matrix(*angles), Rotation.from_euler('xyz', angles).as_matrix(),
                           atol=1e-12)


def test_affine_inverse():
    transform = Affine(0.25, 0., 498976., 0., -0.25, 1001274.)
    x, y = transform * (100., 200.)
    assert np.allclose((~transform) * (x, y), (100., 200.))


def test_locked_observation_and_methods():
    observation = config.load_observation()
    assert observation['search_radius_m'] == 15.0
    assert config.horizontal_cap_m(observation) == 5.0
    assert config.method_operator('REGAIN') == 'shared' and config.method_operator('none') == 'none'


def test_delay_branch_switches_at_exchange():
    prefix = config.DelaySequence.from_file(config.delay_file('7411'))
    suffix = config.DelaySequence.from_file(config.delay_file('7412'))
    branch = config.DelayBranch(prefix, suffix)
    assert branch.at(5) == prefix.at(5)
    branch.start(3)
    assert branch.at(2) == prefix.at(2) and branch.at(5) == suffix.at(5)


def test_packet_stops_at_first_accepted():
    sent = []

    def send(line):
        sent.append(line)
        fields = line.split()
        if fields[0] == 'YB':
            index = sum(item.startswith('YB') for item in sent) - 1
            decision = 'rejected' if index == 0 else 'accepted'
            return 'A YB {} {} {} 1 0 0 0 {} 1'.format(fields[1], index, decision, ' '.join(['1'] * 9))
        return 'A YE {} accepted 2 1 0 0 0 1 0 0 0'.format(fields[1])

    class Lock(object):
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    observations = [(np.zeros(3), np.eye(3))] * 3
    decision, count, replies = send_observations(send, Lock(), 7, 1.5, observations)
    assert decision == 'accepted' and count == 2 and len(replies) == 3


def test_candidate_fit_recovers_shift():
    rng = np.random.RandomState(0)
    shape = (80, 120)
    pair = dict(query_valid=np.ones(shape, bool), map_valid=np.ones((shape[0] + 60, shape[1] + 60), bool),
                gsd_m=0.5, margin_px=30, ux=np.array([1., 0.]), uy=np.array([0., -1.]),
                camera_xy=np.zeros(2), grid_center_xy=np.zeros(2))
    query = rng.uniform([5, 5], [shape[1] - 5, shape[0] - 5], (60, 2))
    shift_px = np.array([4., -6.])
    reference = query + 30 + shift_px
    candidates = fit_candidates(pair, query, reference)
    assert candidates
    expected = np.array([shift_px[0] * .5, -shift_px[1] * .5])
    assert np.allclose(candidates[0]['delta_enu'], expected, atol=1e-6)
    assert abs(candidates[0]['yaw_deg']) < 1e-6 and candidates[0]['inliers'] == 60


def test_wrap_angle():
    assert math.isclose(geometry.wrap_angle(3 * math.pi), math.pi) or math.isclose(geometry.wrap_angle(3 * math.pi), -math.pi)


if __name__ == '__main__':
    for name, function in sorted(globals().items()):
        if name.startswith('test_'):
            function()
            print('ok', name)
    json.dumps({})


def test_external_vision_height_reference():
    """North/east stay launch-relative; down is launch-relative or minus the altitude above mean sea level."""
    from regain.filter.estimator import external_vision
    state = dict(stamp_us=1000, covariance=np.eye(15) * 0.01, quaternion_jpl=np.array([0., 0., 0., 1.]),
                 position_enu=np.array([12., 5., 101.5]), velocity_enu=np.array([1., 2., 0.5]))
    launch = [2., 1., 1.5]
    local = external_vision(state, launch, 1000)
    amsl = external_vision(state, launch, 1000, map_origin_altitude_m=64.5)
    assert np.allclose(local['position'], [4., 10., -100.])
    assert np.allclose(amsl['position'][:2], local['position'][:2])
    assert math.isclose(amsl['position'][2], -(101.5 + 64.5))
    assert amsl['position_variance'] == local['position_variance']
