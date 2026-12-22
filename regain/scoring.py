"""Score one replay against reference poses that the replay never saw.

``score_run`` returns, for the scoring interval (ROUTE by default):

- trajectory error: 2D and 3D RMSE of the IMU position over the filter states;
- consistency: weighted 90th percentile of the horizontal camera-position NEES
  and the share of time inside the 3-sigma ellipse;
- update gaps: intervals between accepted geographic packets (count and total
  of those of at least 10 s, the longest one);
- packet outcomes: accepted / rejected (all candidates gated out, so the
  inflation may apply) / missing / expired;
- one row per tested candidate with its truth NIS (``inlier`` when it is within
  the 99 % gate under its own R) and its effect on the horizontal error.

``rate_metrics`` turns candidate rows into false rejection and false
acceptance rates. Scoring is for evaluation only and is never fed back.
"""
from collections import Counter
import csv
import json
import math
from pathlib import Path

import numpy as np

GATE = 11.34
STEP_US = 100000
PROTOCOL = {'accepted': 'accepted', 'all_rejected': 'rejected', 'empty': 'missing'}
OUTCOMES = ('accepted', 'rejected', 'missing', 'expired')


def json_rows(path):
    with Path(path).open() as stream:
        for line in stream:
            yield json.loads(line)


def csv_rows(path, allow_incomplete_tail=False):
    with Path(path).open() as stream:
        rows = list(csv.DictReader(stream))
    if allow_incomplete_tail and rows and None in rows[-1].values():
        rows.pop()
    if any(None in row.values() for row in rows):
        raise ValueError('Incomplete CSV record in {}'.format(path))
    return rows


class PoseSeries(object):
    def __init__(self, time, position, quat, gap_s=None):
        from scipy.spatial.transform import Rotation, Slerp
        self.t, idx = np.unique(np.asarray(time, float), return_index=True)
        self.p = np.asarray(position, float)[idx]
        self.r = Rotation.from_quat(np.asarray(quat, float)[idx])
        self.slerp = Slerp(self.t, self.r)
        self.gap_s = gap_s

    def valid(self, t):
        t = np.asarray(t)
        i = np.searchsorted(self.t, t).clip(1, len(self.t) - 1)
        bounded = (self.t[0] <= t) & (t <= self.t[-1])
        if self.gap_s is None:
            return bounded
        bracket_gap = self.t[i] - self.t[i - 1]
        return bounded & ((bracket_gap <= self.gap_s) | (t == self.t[i]) | (t == self.t[i - 1]))

    def positions(self, time):
        return np.column_stack([np.interp(time, self.t, dim) for dim in self.p.T])

    def poses(self, time):
        return self.positions(time), self.slerp(time)


def truth_series(path):
    """Ground truth CSV (timestamp_sample_us, east_m, north_m, up_m, qx, qy, qz, qw)."""
    data = csv_rows(path)
    time = [int(r['timestamp_sample_us']) * 1e-6 for r in data]
    position = [[r[k] for k in ('east_m', 'north_m', 'up_m')] for r in data]
    quat = [[r[k] for k in ('qx', 'qy', 'qz', 'qw')] for r in data]
    return PoseSeries(time, position, quat, gap_s=.1)


def replay_series(data):
    return PoseSeries([r['time'] for r in data], [[r[k] for k in 'xyz'] for r in data],
                      [[r['q' + k] for k in 'xyzw'] for r in data], gap_s=.5)


def camera_lever(calibration):
    """Camera centre in the IMU frame."""
    ext = np.array(calibration['T_cam_imu'], dtype=float)
    return -ext[:3, :3].T @ ext[:3, 3]


def angle_delta(first, second):
    angle = first - second
    return np.arctan2(np.sin(angle), np.cos(angle))


def yaw(rotation):
    forward = rotation.apply([1.0, 0.0, 0.0])
    return np.arctan2(forward[..., 1], forward[..., 0])


def window_components(query_us, width_s, begin, end, estimate, reference):
    """Mean horizontal offset of a trailing window of matched samples (the shared translation error)."""
    grid = query_us[:, None] + STEP_US * np.arange(-10 * width_s, 1)
    time = grid / 1e6
    valid = ((grid[:, 0] >= begin) & (grid[:, -1] < end)
             & (estimate.valid(time) & reference.valid(time)).all(axis=1))
    time = time[valid]
    p = estimate.positions(time.ravel()).reshape(time.shape + (3,))
    g = reference.positions(time.ravel()).reshape(time.shape + (3,))
    error = p - g
    mean = error.mean(axis=1)
    return valid, dict(common_en=mean[:, :2], translation_m=np.linalg.norm(mean[:, :2], axis=1))


def q_to_pass(residual, innovation_covariance, gate=GATE):
    """Minimum added isotropic horizontal variance that would pass the gate; None when yaw alone fails it."""
    from scipy.optimize import brentq
    S = (innovation_covariance + innovation_covariance.T) / 2
    if residual @ np.linalg.solve(S, residual) <= gate:
        return 0.0
    cross = S[:2, 2]
    yaw_variance = S[2, 2]
    allowance = gate - residual[2] ** 2 / yaw_variance
    if allowance <= 0:
        return None
    reduced = S[:2, :2] - np.outer(cross, cross) / yaw_variance
    eig, vec = np.linalg.eigh(reduced)
    if eig[0] <= 0:
        raise ValueError('The logged innovation covariance is not positive definite')
    v2 = (vec.T @ (residual[:2] - cross * residual[2] / yaw_variance)) ** 2

    def constraint(q):
        return np.sum(v2 / (eig + q)) - allowance

    return float(brentq(constraint, 0, float(v2.sum() / allowance), xtol=1e-12))


def native_innovation(reply, observation):
    """Residual, predicted covariance, R, NIS and decision of one ``A YB`` reply (None when untested)."""
    fields = reply.split()
    if len(fields) != 19 or fields[:2] != ['A', 'YB']:
        raise ValueError('Unexpected candidate reply: {}'.format(reply))
    if fields[4] not in ('accepted', 'rejected'):
        return None
    nis = float(fields[5])
    residual = np.array(fields[6:9], float)
    innovation_covariance = np.array(fields[9:18], float).reshape(3, 3)
    r = np.array(observation['R'])
    predicted = innovation_covariance - r
    predicted = (predicted + predicted.T) / 2
    if not np.isclose(nis, residual @ np.linalg.solve(innovation_covariance, residual), rtol=1e-8, atol=1e-10):
        raise ValueError('Native innovation and NIS do not agree: {}'.format(reply))
    return dict(residual=residual, predicted=predicted, R=r, nis=nis, decision=fields[4])


def read_responses(path):
    """Tracking packets of a run with their outcome and whether the filter inflated after them."""
    for row in json_rows(path):
        if row['type'] != 'map_response' or 'native_replies' not in row:
            continue
        endings = row['native_replies'][-1].split()
        if endings[:4] != ['A', 'YE', str(row['packet']), row['decision']]:
            raise ValueError('Native response trailer does not match the host decision')
        replies = [reply.split()[4] for reply in row['native_replies'][:-1]]
        decision = row['decision']
        if replies and set(replies) == {'missing_clone'}:
            outcome = 'expired'
        elif decision == 'empty' and row['candidates']:
            outcome = None
        else:
            outcome = PROTOCOL.get(decision)
        row.update(outcome=outcome, expanded=endings[6] == '1')
        yield row


def intervals(begin, end, responses):
    """Intervals between accepted packets inside [begin, end]; the last one is censored."""
    bounds = [begin] + [row['apply_event_s'] for row in responses if row['outcome'] == 'accepted'] + [end]
    for i, (start, stop) in enumerate(zip(bounds, bounds[1:])):
        if stop < start:
            raise ValueError('Decreasing measurement update times')
        inside = [row for row in responses if start < row['apply_event_s'] < stop]
        counts = Counter(row['outcome'] for row in inside)
        item = dict(start_s=start, end_s=stop, duration_s=stop - start, censored=i == len(bounds) - 2)
        item.update({key: counts[key] for key in OUTCOMES})
        item['unclassified'] = counts[None]
        yield item


def covariance_metrics(states, error, lever, truth_rot, mask, end):
    from scipy.spatial.transform import Rotation
    work = [states[i] for i in np.flatnonzero(mask)]
    quaternions = np.array([[float(row['q' + x]) for x in 'xyzw'] for row in work])
    camera_error = error + Rotation.from_quat(quaternions).apply(lever) - truth_rot.apply(lever)
    a, b, d = np.array([[float(row['cam_cov_' + k]) for k in ('xx', 'xy', 'yy')] for row in work]).T
    e, n = camera_error[:, :2].T
    det = a * d - b * b
    nees = np.divide(d * e * e - 2 * b * e * n + a * n * n, det, out=np.full(len(a), np.nan), where=(a > 0) & (det > 0))
    time = np.array([float(row['time']) for row in states])
    weight = np.clip(np.minimum(np.r_[time[1:], time[-1]], end) - time, 0., .1)[mask]
    usable = np.isfinite(nees) & (weight > 0)
    if not usable.any():
        return {}, nees
    v, w = nees[usable], weight[usable]
    order = np.argsort(v)
    p90 = np.interp(.9, np.cumsum(w[order]) / w.sum(), v[order])
    imu_limit = 3. * np.sqrt(np.max([[float(row['var_x']), float(row['var_y'])] for row in work], axis=1))
    imu_inside = np.linalg.norm(error[usable, :2], axis=1) <= imu_limit[usable]
    return dict(nees_p90=float(p90), covered_3sigma_pct=float(100 * np.average(v <= 9, weights=w)),
                imu_covered_3sigma_pct=float(100 * np.average(imu_inside, weights=w)),
                nees_samples=int(len(v)), nees_covered_s=float(w.sum())), nees


def candidate_rows(responses, truth, lever, estimate, begin, end):
    """One row per tested candidate, with truth NIS and the horizontal error change of the update."""
    captures = np.array([int(round(row['capture_s'] * 1e6)) for row in responses], dtype=np.int64)
    matching, components = window_components(captures, 1, int(round(begin * 1e6)), int(round(end * 1e6)),
                                             estimate, truth) if len(captures) else (np.zeros(0, bool), dict(common_en=[]))
    common = dict(zip(captures[matching], components['common_en']))
    for capture, row in zip(captures, responses):
        seconds = capture / 1e6
        has_truth = bool(truth.valid([seconds])[0])
        if has_truth:
            p, rot = truth.poses([seconds])
            camera = (p + rot.apply(lever))[0, :2]
            heading = yaw(rot)[0]
        for reply in row['native_replies'][:-1]:
            index = int(reply.split()[3])
            obs = row['observations'][index]
            item = native_innovation(reply, obs)
            if item is None:
                continue
            S = item['predicted'] + item['R']
            r = item['residual']
            target = common.get(capture)
            out = dict(packet=row['packet'], request_index=row['request_index'], capture_s=row['capture_s'],
                       apply_s=row['apply_event_s'], rank=index + 1, outcome=row['outcome'],
                       decision=item['decision'], nis=item['nis'], truth_covered=has_truth,
                       innovation_e_m=float(r[0]), innovation_n_m=float(r[1]), innovation_yaw_rad=float(r[2]),
                       predicted_variance_m2=float(np.trace(item['predicted'][:2, :2])),
                       translation_e_m=float(target[0]) if target is not None else None,
                       translation_n_m=float(target[1]) if target is not None else None)
            if has_truth:
                z = np.array(obs['enu_yaw'])
                e = np.r_[z[:2] - camera, angle_delta(z[2], heading)]
                distance = float(e @ np.linalg.solve(item['R'], e))
                before = (e - r)[:2]
                after = before + (item['predicted'] @ np.linalg.solve(S, r))[:2]
                qstar = q_to_pass(r, S) if item['decision'] == 'rejected' else 0.0
                out.update(inlier=distance <= GATE, truth_nis=distance, observed_error_m=float(np.linalg.norm(e[:2])),
                           delta_m=float(np.linalg.norm(after) - np.linalg.norm(before)),
                           required_sigma_m=math.sqrt(qstar) if qstar is not None else None)
            yield out


def _ratio(num, den):
    return num / den if den else None


def _percentile(values, probability):
    return float(np.quantile(values, probability)) if len(values) else None


def rate_metrics(items):
    """False rejection (true inliers gated out) and false acceptance (outliers accepted) rates."""
    covered = [row for row in items if row['truth_covered']]
    normal = [row for row in covered if row['inlier']]
    abnormal = [row for row in covered if not row['inlier']]
    accepted = [row for row in covered if row['decision'] == 'accepted']
    false_rejection = sum(row['decision'] == 'rejected' for row in normal)
    false_acceptance = sum(row['decision'] == 'accepted' for row in abnormal)
    changes = [row['delta_m'] for row in accepted]
    return dict(checked=len(items), checked_with_truth=len(covered), inliers=len(normal), outliers=len(abnormal),
                false_rejections=false_rejection, false_acceptances=false_acceptance,
                false_rejection_rate=_ratio(false_rejection, len(normal)),
                false_acceptance_rate=_ratio(false_acceptance, len(abnormal)),
                accepted_outlier_fraction=_ratio(false_acceptance, len(accepted)), accepted_with_truth=len(accepted),
                accepted_increase_share=_ratio(sum(x > 0 for x in changes), len(changes)),
                delta_p10_m=_percentile(changes, .10), delta_p50_m=_percentile(changes, .50),
                delta_p90_m=_percentile(changes, .90))


def filter_states(run):
    """Native states of the initialized session (the largest ``joint_*/native_states.csv``)."""
    sessions = sorted((Path(run) / 'filter').glob('joint_*/native_states.csv'))
    selected = [path for path in sessions if path.stat().st_size > 1024]
    return selected[-1] if selected else None


def score_run(run, truth_csv, calibration, begin_s, end_s, status='complete'):
    """Score one run directory. Returns ``(summary, interval_rows, candidate_rows)``."""
    run = Path(run)
    truth = truth_series(truth_csv)
    lever = camera_lever(calibration)
    base = dict(status=status, begin_s=begin_s, recorded_end_s=end_s)
    path = filter_states(run)
    if path is None:
        return dict(base, scored=False), [], []
    states = csv_rows(path, allow_incomplete_tail=status != 'complete')
    if not states:
        return dict(base, scored=False), [], []
    exchange = json.loads((run / 'exchange.json').read_text()) if (run / 'exchange.json').is_file() else {}
    end = end_s
    if status != 'complete' and (run / 'core_status.json').is_file():
        end = min(end_s, json.loads((run / 'core_status.json').read_text())['last_event_us'] / 1e6)
    t = np.array([float(row['time']) for row in states])
    mask = (t >= begin_s) & (t < end) & truth.valid(t)
    if not mask.any():
        return dict(base, scored=False, end_s=end), [], []
    estimate = replay_series(states)
    truth_p, truth_rot = truth.poses(t[mask])
    error = estimate.positions(t[mask]) - truth_p
    mse = (error ** 2).mean(axis=0)
    consistency, _ = covariance_metrics(states, error, lever, truth_rot, mask, end)
    responses = list(read_responses(run / 'timing.jsonl'))
    route = [row for row in responses if begin_s <= row['apply_event_s'] < end]
    interval_rows = list(intervals(begin_s, end, route))
    long = [item for item in interval_rows if item['duration_s'] >= 10]
    candidates = list(candidate_rows(route, truth, lever, estimate, begin_s, end))
    accepted_rows = [row for row in candidates if row['decision'] == 'accepted' and row['truth_covered']]
    changes = np.array([row['delta_m'] for row in accepted_rows])
    counts = Counter(row['outcome'] for row in route)
    requests = [event for event in json_rows(run / 'timing.jsonl')
                if event['type'] == 'map_request' and begin_s <= event['request_event_s'] < end]
    initialization_error = None
    previous = exchange.get('previous_frame_s')
    if previous is not None:
        index = np.searchsorted(t, previous)
        if index < len(t) and t[index] == previous and truth.valid([t[index]])[0]:
            initialization_error = float(np.linalg.norm(estimate.positions([t[index]])[0, :2]
                                                        - truth.positions([t[index]])[0, :2]))
    summary = dict(base, scored=True, end_s=end, rmse_2d_m=float(np.sqrt(mse[:2].sum())),
                   rmse_3d_m=float(np.sqrt(mse.sum())), trajectory_samples=int(mask.sum()),
                   matches_requested=len(requests), interval_count=len(long),
                   interval_total_s=float(sum(i['duration_s'] for i in long)),
                   interval_longest_s=float(max((i['duration_s'] for i in long), default=0)),
                   inflations=sum(row['expanded'] for row in route),
                   accepted_scored=int(len(changes)), error_increasing=int((changes > 0).sum()),
                   improvement_m=float(-changes[changes < 0].sum()), increase_m=float(changes[changes > 0].sum()),
                   initialization_error_m=initialization_error)
    summary.update(consistency)
    summary.update({name: counts[name] for name in OUTCOMES})
    summary['unclassified'] = counts[None]
    summary.update(rate_metrics(candidates))
    return summary, interval_rows, candidates


def reference_positions(path, stamp='timestamp', columns=('east_m', 'north_m', 'up_m'), divisor=1.):
    """Ordered (time_s, xyz) of a reference position CSV (e.g. a real flight's GNSS solution)."""
    data = csv_rows(path)
    xyz = np.asarray([[float(row[col]) for col in columns] for row in data], dtype=float).reshape(-1, 3)
    times = np.asarray([float(row[stamp]) / divisor for row in data], dtype=float)
    if not np.isfinite(xyz).all() or not np.isfinite(times).all() or np.any(np.diff(times) <= 0.):
        raise ValueError('Scoring requires ordered, finite coordinates')
    return times, xyz


def _interpolate(times, stamps, xyz):
    return np.column_stack([np.interp(times, stamps, axis) for axis in xyz.T])


def packet_decisions(run, origin_s=0.):
    """(apply_s, capture_s, decision) of every tracking packet of a run."""
    events = []
    for row in json_rows(Path(run) / 'timing.jsonl'):
        if row['type'] != 'map_response' or row['mode'] == 'seed' or 'native_replies' not in row:
            continue
        tested = [ack.split()[4] for ack in row['native_replies'] if ack.startswith('A YB ')]
        result = row['decision']
        if result == 'all_rejected' and 'rejected' in tested:
            decision = 'rejected'
        elif result == 'accepted':
            decision = 'accepted'
        elif not row['candidates']:
            decision = 'missing'
        elif tested and all(item == 'missing_clone' for item in tested):
            decision = 'expired'
        else:
            decision = 'untested'
        events.append((row['apply_event_s'] - origin_s, row['capture_s'], decision))
    return events


def score_against_positions(run, reference_csv, start_s, stop_s, origin_s=0.):
    """Real-flight score: estimates per processed frame against reference positions after initialization.

    ``start_s``: initialization time (recording clock); ``stop_s``: last frame; ``origin_s``: wall-clock
    origin of the replay, subtracted from packet application times.
    """
    run = Path(run)
    stamps, reference = reference_positions(reference_csv)
    frames = csv_rows(run / 'frames.csv')
    estimates = [r for r in frames if r['processed'] == r['geographic_initialized'] == '1']
    t = np.array([int(r['capture_us']) / 1e6 for r in estimates])
    xyz = np.array([[float(r[k]) for k in ('e', 'n', 'u')] for r in estimates]).reshape(-1, 3)
    valid = (t >= stamps[0]) & (t <= stamps[-1]) & (t >= start_s) & (t <= stop_s)
    if valid.sum() < 2:
        raise ValueError('Replay and reference positions lack overlapping estimates')
    error = xyz[valid] - _interpolate(t[valid], stamps, reference)
    square = error ** 2
    events = [row for row in packet_decisions(run, origin_s) if start_s <= row[0] <= stop_s]
    counts = Counter(row[2] for row in events)
    applied = sorted(a for a, _, decision in events if decision == 'accepted')
    gaps = np.diff([start_s] + applied + [stop_s])
    long = gaps[gaps >= 10.]
    summary = dict(rmse_2d_m=float(np.sqrt(square[:, :2].sum(axis=1).mean())),
                   rmse_3d_m=float(np.sqrt(square.sum(axis=1).mean())), position_samples=int(valid.sum()),
                   interval_count_10s=int(len(long)), interval_total_10s=float(long.sum()),
                   interval_longest_s=float(gaps.max()), scored_span_s=float(t[valid][-1] - t[valid][0]))
    summary.update({name: counts[name] for name in ('accepted', 'rejected', 'missing', 'expired', 'untested')})
    return summary, events
