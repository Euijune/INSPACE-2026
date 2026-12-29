"""Scoring of GeoVINS† flights and filter replays (evaluation only; never fed back to an estimator).

- ``position_error``: 2D/3D RMSE of filter IMU positions against the simulator truth, interpolated in time between
  truth samples at most 0.1 s apart, inside a scoring window (ROUTE by default).
- ``packet_summary``: map-packet decisions from ``regain_map_packets.csv`` (registration and absolute-position tests,
  packets whose tests were all rejected, inflations) and the longest run of all-rejected packets (cascade).

Python 3.6 compatible.
"""
import csv
import json
from pathlib import Path

import numpy as np

TRUTH_BRACKET_S = 0.1


def read_csv(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def truth_positions(path):
    """(time_s, xyz) of ``ground_truth.csv`` (map ENU body position)."""
    rows = read_csv(path)
    t = np.array([int(r['timestamp_sample_us']) / 1e6 for r in rows], float)
    xyz = np.array([[float(r[k]) for k in ('east_m', 'north_m', 'up_m')] for r in rows], float).reshape(-1, 3)
    if not len(t):
        return t, xyz
    order = np.argsort(t, kind='stable')
    t, xyz = t[order], xyz[order]
    keep = np.r_[True, np.diff(t) > 0]
    return t[keep], xyz[keep]


def position_error(times, xyz, truth_csv, begin_s=None, end_s=None):
    """RMSE of positions ``xyz`` at ``times`` (s) against the truth; samples without a close truth bracket are skipped."""
    times = np.asarray(times, float)
    xyz = np.asarray(xyz, float).reshape(-1, 3)
    tt, txyz = truth_positions(truth_csv)
    if len(tt) < 2:   # the simulation never ran (no truth recorded)
        return dict(samples=0, rmse_2d_m=None, rmse_3d_m=None)
    inside = np.ones(len(times), bool)
    if begin_s is not None:
        inside &= times >= begin_s
    if end_s is not None:
        inside &= times <= end_s
    i = np.searchsorted(tt, times).clip(1, len(tt) - 1)
    bracket = (tt[i] - tt[i - 1] <= TRUTH_BRACKET_S + 1e-9) & (times >= tt[0]) & (times <= tt[-1])
    valid = inside & bracket & np.isfinite(xyz).all(1)
    if valid.sum() < 2:
        return dict(samples=int(valid.sum()), rmse_2d_m=None, rmse_3d_m=None)
    reference = np.column_stack([np.interp(times[valid], tt, axis) for axis in txyz.T])
    error = xyz[valid] - reference
    horizontal = np.linalg.norm(error[:, :2], axis=1)
    return dict(samples=int(valid.sum()), rmse_2d_m=float(np.sqrt(np.mean(horizontal ** 2))),
                rmse_3d_m=float(np.sqrt(np.mean(np.sum(error ** 2, axis=1)))),
                max_2d_m=float(horizontal.max()), final_2d_m=float(horizontal[-1]),
                mean_up_error_m=float(np.mean(error[:, 2])), rmse_up_m=float(np.sqrt(np.mean(error[:, 2] ** 2))),
                first_s=float(times[valid][0]), last_s=float(times[valid][-1]))


def native_states(path):
    """(time_s, xyz) of a filter's ``native_states.csv``."""
    rows = read_csv(path)
    return (np.array([float(r['time']) for r in rows]),
            np.array([[float(r[k]) for k in ('x', 'y', 'z')] for r in rows]).reshape(-1, 3))


def packet_summary(path, begin_s=None, end_s=None):
    """Counts of the map-packet trace written by the native filter (``regain_map_packets.csv``)."""
    rows = read_csv(path) if Path(path).is_file() else []
    if begin_s is not None or end_s is not None:
        lo = -np.inf if begin_s is None else begin_s
        hi = np.inf if end_s is None else end_s
        rows = [r for r in rows if lo <= float(r['capture_s']) <= hi]
    total = dict(packets=len(rows))
    for key in ('registration_accepted', 'registration_rejected', 'position_accepted', 'position_rejected'):
        total[key] = int(sum(int(r[key]) for r in rows))
    tested = [r for r in rows if sum(int(r[k]) for k in ('registration_accepted', 'registration_rejected',
                                                          'position_accepted', 'position_rejected')) > 0]
    total['tested_packets'] = len(tested)
    total['all_rejected_packets'] = int(sum(int(r['eligible']) for r in rows))
    total['inflations'] = int(sum(int(r['expanded']) for r in rows))
    total['inflation_q_m2'] = float(sum(float(r['q_m2']) for r in rows))
    longest = run = 0
    for r in tested:   # a packet with an accepted test ends the run; packets without tests do not count
        run = run + 1 if int(r['eligible']) else 0
        longest = max(longest, run)
    total['longest_all_rejected_run'] = longest
    total['relative_cov_max_delta_m2'] = max([float(r['relative_cov_max_delta_m2']) for r in rows] or [0.])
    return total


FUSION_FLAGS = ('cs_gnss_pos', 'cs_gps_hgt', 'cs_ev_pos', 'cs_ev_vel', 'cs_ev_yaw', 'cs_baro_hgt',
                'cs_inertial_dead_reckoning')


def px4_log(runtime):
    """PX4's flight log of a SITL flight (``px4-rootfs/log/<date>/<time>.ulg``), or None."""
    logs = sorted(Path(runtime).glob('px4-rootfs/log/*/*.ulg'))
    return logs[-1] if logs else None


def px4_log_estimator(ulg):
    """EKF2 position and height resets (vehicle_local_position reset counters and deltas) and the source flag changes
    (estimator_status_flags) from PX4's flight log; PX4 time in seconds (the simulation time in SITL). MAVLink
    carries neither, so they are read after the flight. Needs pyulog (build/sim/python)."""
    from pyulog import ULog
    log = ULog(str(ulg), ['vehicle_local_position', 'estimator_status_flags'])
    out = dict(log=str(ulg), resets=[], fusion=[])
    for data in log.data_list:
        d = data.data
        if data.name == 'vehicle_local_position' and data.multi_id == 0:
            t = d['timestamp'] / 1e6
            for i in range(1, len(t)):
                xy = d['xy_reset_counter'][i] != d['xy_reset_counter'][i - 1]
                z = d['z_reset_counter'][i] != d['z_reset_counter'][i - 1]
                if xy or z:
                    out['resets'].append(dict(sim_time_s=float(t[i]), changed=[k for k, v in (('xy', xy), ('z', z))
                                                                                 if v],
                                              delta_xy_m=[float(d['delta_xy[0]'][i]), float(d['delta_xy[1]'][i])],
                                              delta_z_m=float(d['delta_z'][i])))
            out['local_z'] = (t, -d['z'])
        elif data.name == 'estimator_status_flags' and data.multi_id == 0:
            t = d['timestamp'] / 1e6
            for name in FUSION_FLAGS:
                values = d[name]
                for i in range(len(t)):
                    if i == 0 or values[i] != values[i - 1]:
                        out['fusion'].append(dict(sim_time_s=float(t[i]), flag=name, value=bool(values[i])))
    out['fusion'].sort(key=lambda r: r['sim_time_s'])
    return out


def altitude_continuity(local_z, start_s, end_s):
    """Largest step of PX4's local height between consecutive samples in [start, end] (resets included)."""
    if local_z is None:
        return None
    t, up = local_z
    window = (t >= start_s) & (t <= end_s)
    if window.sum() < 2:
        return None
    steps = np.abs(np.diff(up[window]))
    return dict(max_step_m=float(steps.max()), up_change_m=float(up[window][-1] - up[window][0]))


def imu_check(board_imu_csv, gazebo_imu_csv, begin_s=None, end_s=None):
    """The IMU the board received from PX4 (HIGHRES_IMU turned to body FLU) against the Gazebo IMU at the same sample
    times: per-axis mean and RMS difference (gyro rad/s, accel m/s^2). A wrong axis would differ by twice the signal."""
    board = np.genfromtxt(str(board_imu_csv), delimiter=',', names=True)
    gz = np.genfromtxt(str(gazebo_imu_csv), delimiter=',', names=True)
    if board.size < 2 or gz.size < 2:
        return None
    tb, tg = board['fc_time_us'].astype(np.int64), gz['timestamp_sample_us'].astype(np.int64)
    keep = np.ones(len(tb), bool)
    if begin_s is not None:
        keep &= tb >= begin_s * 1e6
    if end_s is not None:
        keep &= tb <= end_s * 1e6
    order = np.argsort(tg)
    tg = tg[order]
    i = np.searchsorted(tg, tb).clip(0, len(tg) - 1)
    matched = keep & (tg[i] == tb)
    axes = ('gx', 'gy', 'gz', 'ax', 'ay', 'az')
    out = dict(board_samples=int(keep.sum()), matched=int(matched.sum()))
    if matched.sum() < 10:
        return out
    previous = (i - 1).clip(0)
    for axis in axes:
        # PX4 integrates trapezoidally (Integrator.hpp): one 4 ms interval = mean of the newest and the previous sample
        signal = (gz[axis][order][i[matched]] + gz[axis][order][previous[matched]]) / 2.
        diff = board[axis][matched] - signal
        out[axis] = dict(mean_diff=float(diff.mean()), rms_diff=float(np.sqrt(np.mean(diff ** 2))),
                         rms_signal=float(np.sqrt(np.mean(signal ** 2))))
    return out


def ev_latency(ev_csv, begin_s=None, end_s=None):
    """Age of every external-vision output when the board sent it to PX4: PX4's newest IMU time minus the capture time
    of the camera frame behind it (both PX4 clock), in ms."""
    rows = read_csv(ev_csv)
    age = np.array([(int(r['px4_now_us']) - int(r['timestamp_sample_us'])) / 1e3 for r in rows
                    if (begin_s is None or int(r['timestamp_sample_us']) >= begin_s * 1e6)
                    and (end_s is None or int(r['timestamp_sample_us']) <= end_s * 1e6)])
    if not len(age):
        return dict(sent=0)
    return dict(sent=int(len(age)), median_ms=float(np.median(age)), p95_ms=float(np.percentile(age, 95)),
                max_ms=float(age.max()))


def phase_times(events_csv):
    """First simulation time (s) of every mission phase of a flight."""
    from regain.recording import read_event_records
    times = {}
    for event in read_event_records(events_csv):
        if event.get('event') == 'state' and event.get('state') not in times:
            times[event['state']] = float(event['receipt_sim_us']) / 1e6
    return times


def fallback_summary(mission, fallback, phases, estimates_csv, truth_csv, estimator_log=None):
    """GNSS fallback: time until the supervisor confirmed GNSS (MAVLink) and until EKF2 fused it (PX4's flight log),
    PX4's position and height resets and its height continuity until the landing command, the estimate error when it
    started, and the vehicle's movement (truth) until the landing command. Evaluation only."""
    switches = mission.get('ekf2_source_switches') or {}
    start = float(fallback['sim_s'])
    fused = switches.get('landing_gnss_fused_sim_s')
    log = estimator_log or {}
    resets = [r for r in log.get('resets', []) if r['sim_time_s'] >= start]
    gnss_on = [r['sim_time_s'] for r in log.get('fusion', []) if r['flag'] == 'cs_gnss_pos' and r['value']
               and r['sim_time_s'] >= start]
    out = dict(trigger=fallback.get('trigger'), started_sim_s=start, route_elapsed_s=fallback.get('route_elapsed_s'),
               gnss_confirmed_after_s=(float(fused) - start) if fused is not None else None,
               ekf2_gnss_fused_after_s=(gnss_on[0] - start) if gnss_on else None,
               resets=[dict(sim_time_s=r['sim_time_s'], changed=r['changed'],
                            delta_xy_m=float(np.hypot(*r['delta_xy_m'])), delta_z_m=r['delta_z_m']) for r in resets])
    out['px4_height'] = altitude_continuity(log.get('local_z'), start, phases.get('LAND', start + 120.))
    if not Path(truth_csv).is_file():
        return out
    tt, txyz = truth_positions(truth_csv)
    if Path(estimates_csv).is_file():
        rows = [r for r in read_csv(estimates_csv) if int(r['stamp_us']) / 1e6 <= start]
        if rows:
            r = rows[-1]
            t = int(r['stamp_us']) / 1e6
            est = np.array([float(r[k]) for k in ('east_m', 'north_m', 'up_m')])
            ref = np.array([np.interp(t, tt, axis) for axis in txyz.T])
            out['estimate_error_at_fallback'] = dict(horizontal_m=float(np.hypot(*(est[:2] - ref[:2]))),
                                                     up_m=float(est[2] - ref[2]), age_s=start - t)
    end = phases.get('LAND', tt[-1])
    window = (tt >= start) & (tt <= end)
    if window.any():
        at = np.array([np.interp(start, tt, axis) for axis in txyz.T])
        moved = txyz[window] - at
        out['truth_until_land_command'] = dict(seconds=float(end - start),
                                               max_horizontal_m=float(np.hypot(moved[:, 0], moved[:, 1]).max()),
                                               max_up_change_m=float(np.abs(moved[:, 2]).max()),
                                               up_change_at_end_m=float(moved[-1, 2]))
    return out


def score_flight(out):
    """Summary of one closed-loop flight folder written by ``geovins/fly.py`` (runtime/, scoring/)."""
    out = Path(out)
    runtime, scoring = out / 'runtime', out / 'scoring'
    result = runtime / 'mission/mission_result.json'
    mission = json.loads(result.read_text()) if result.is_file() else dict(final_state=None, failure='no mission result')
    launch = json.loads((runtime / 'launch_result.json').read_text()) if (runtime / 'launch_result.json').is_file() else {}
    relay = json.loads((runtime / 'geovins/link.json').read_text()) if (runtime / 'geovins/link.json').is_file() else {}
    board = runtime / 'board/run'
    events_csv = runtime / 'mission/native_mission_events.csv'
    phases = phase_times(events_csv) if events_csv.is_file() else {}
    begin, end = mission.get('route_started_sim_s'), mission.get('route_finished_sim_s')
    summary = dict(passed=mission.get('passed'), final_state=mission.get('final_state'), failure=mission.get('failure'),
                   waypoints=[mission.get('waypoints_completed'), mission.get('waypoints_total')],
                   phases_sim_s=phases, route_window_s=[begin, end],
                   route_duration_s=(end - begin) if begin is not None and end is not None else None)
    events = read_csv(board / 'events.csv') if (board / 'events.csv').is_file() else []
    init = [e for e in events if e['kind'] == 'geographic_initialization']
    hold = phases.get('ROUTE_AUX_WARMUP')
    if init and hold is not None:
        summary['initialization_time_s'] = int(init[0]['sim_us']) / 1e6 - hold
    if begin is not None and hold is not None:
        summary['hold_to_route_s'] = begin - hold
    results = read_csv(board / 'results.csv') if (board / 'results.csv').is_file() else []
    track = [r for r in results if r['mode'] == 'track' and begin is not None
             and begin <= int(r['capture_us']) / 1e6 <= (end if end is not None else np.inf)]
    summary['route_tracking'] = dict(requests=len(track), pnp_accepted=sum(int(r['accepted']) for r in track),
                                     pnp_rejected=sum(1 - int(r['accepted']) for r in track))
    sessions = sorted(board.glob('filter/joint_*/regain_map_packets.csv'))
    if sessions:
        summary['route_map_packets'] = packet_summary(sessions[-1], begin, end)
        summary['flight_map_packets'] = packet_summary(sessions[-1])
    if (board / 'estimates.csv').is_file() and (scoring / 'ground_truth.csv').is_file():
        rows = read_csv(board / 'estimates.csv')
        times = np.array([int(r['stamp_us']) / 1e6 for r in rows])
        xyz = np.array([[float(r[k]) for k in ('east_m', 'north_m', 'up_m')] for r in rows]).reshape(-1, 3)
        summary['route_position'] = position_error(times, xyz, scoring / 'ground_truth.csv', begin, end)
        summary['estimates_sent'] = len(rows)
    ulg = px4_log(runtime)
    estimator_log = None
    if ulg is not None:
        try:
            estimator_log = px4_log_estimator(ulg)
        except ImportError:
            summary['px4_log'] = 'pyulog missing (scripts/build_sim.sh)'
    if estimator_log is not None:
        flights = [r for r in estimator_log['resets'] if begin is not None and r['sim_time_s'] >= begin
                   and (end is None or r['sim_time_s'] <= end)]
        summary['px4_route_resets'] = flights
        summary['px4_fusion_changes'] = [r for r in estimator_log['fusion'] if r['flag'] != 'cs_inertial_dead_reckoning'
                                         or r['value']]
        if begin is not None:
            summary['px4_route_height'] = altitude_continuity(estimator_log.get('local_z'), begin,
                                                              end if end is not None else begin + 1e4)
    fallback = (mission.get('ekf2_source_switches') or {}).get('gnss_fallback')
    if fallback is not None:
        summary['gnss_fallback'] = fallback_summary(mission, fallback, phases, board / 'estimates.csv',
                                                    scoring / 'ground_truth.csv', estimator_log)
    if (board / 'ev.csv').is_file():
        summary['ev_latency_route'] = ev_latency(board / 'ev.csv', begin, end)
    if (board / 'imu.csv').is_file() and (scoring / 'gazebo_imu.csv').is_file():
        summary['imu_vs_gazebo'] = imu_check(board / 'imu.csv', scoring / 'gazebo_imu.csv')
    if (board / 'summary.json').is_file():
        host = json.loads((board / 'summary.json').read_text())
        summary['px4_link'] = host.get('px4_link')
        summary['board'] = {k: host.get(k) for k in ('failed', 'error', 'host', 'link', 'real_time_factor',
                                                     'init_attempts', 'core_errors', 'link_errors', 'wall_s')}
    summary['processes'] = dict(launcher=launch.get('processes'), launcher_returncode=launch.get('returncode'),
                                board_exit=relay.get('board_exit'), board_left=relay.get('board_processes_after'),
                                relay_failed=relay.get('failed'))
    return summary
