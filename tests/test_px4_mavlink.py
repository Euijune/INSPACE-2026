"""Pure parts of the PX4 MAVLink link: ODOMETRY field mapping, clock synchronisation, IMU stream statistics."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from regain.px4_mavlink import (MAV_ESTIMATOR_TYPE_VIO, MAV_FRAME_LOCAL_NED, StreamStats,  # noqa: E402
                                TimesyncEstimator, odometry_fields, pressure_pa)


def test_odometry_fields_follow_px4_receiver_indices():
    ev = dict(position=[1., 2., -80.], q=[0.9, 0., 0., 0.435889894], velocity=[3., -1., 0.5],
              position_variance=[0.1, 0.2, 0.3], orientation_variance=[0.01, 0.02, 0.03],
              velocity_variance=[0.4, 0.5, 0.6], reset_counter=258)
    f = odometry_fields(ev, 123456789)
    assert f['time_usec'] == 123456789
    assert f['frame_id'] == MAV_FRAME_LOCAL_NED and f['child_frame_id'] == MAV_FRAME_LOCAL_NED
    assert f['estimator_type'] == MAV_ESTIMATOR_TYPE_VIO and f['quality'] == 100
    assert (f['x'], f['y'], f['z']) == (1., 2., -80.) and (f['vx'], f['vy'], f['vz']) == (3., -1., 0.5)
    pose, vel = f['pose_covariance'], f['velocity_covariance']
    assert len(pose) == 21 and len(vel) == 21
    # mavlink_receiver.cpp: position 0, 6, 11; orientation 15, 18, 20; velocity 0, 6, 11
    assert [pose[i] for i in (0, 6, 11)] == [0.1, 0.2, 0.3]
    assert [pose[i] for i in (15, 18, 20)] == [0.01, 0.02, 0.03]
    assert [vel[i] for i in (0, 6, 11)] == [0.4, 0.5, 0.6]
    assert sum(abs(v) for i, v in enumerate(pose) if i not in (0, 6, 11, 15, 18, 20)) == 0
    assert all(math.isnan(vel[i]) for i in (15, 18, 20))
    assert f['reset_counter'] == 2   # uint8
    assert math.isnan(f['rollspeed'])


def test_timesync_recovers_offset_and_clock_rate():
    est = TimesyncEstimator(window=50)
    offset0, rate = 5.0e9, 2e-3            # FC clock = companion + 5000 s, runs 0.2 % fast
    for k in range(80):
        sent_us = 1.0e6 + k * 1.0e5
        rtt_us = 300. + (k % 7) * 40.
        fc_us = sent_us + rtt_us / 2 + offset0 + rate * (sent_us + rtt_us / 2)
        est.add(sent_us * 1000, fc_us * 1000, (sent_us + rtt_us) * 1000)
    local = 1.0e6 + 79 * 1.0e5
    true_fc = local + offset0 + rate * local
    assert abs(est.local_to_fc_us(local) - true_fc) < 1.
    assert abs(est.fc_to_local_us(true_fc) - local) < 1.
    assert abs(est.summary()['clock_rate_ppm'] - 2000.) < 1.


def test_timesync_rejects_slow_round_trips():
    est = TimesyncEstimator(max_rtt_us=10000)
    assert est.add(0, 5e12, 20e6) is None           # 20 ms round trip
    assert est.offset_us is None and est.rejected == 1
    est.add(0, 5e12 + 1e5, 2e5)                      # 200 us round trip
    assert abs(est.offset_us - 5e9) < 1e-6


def test_pressure_units_of_px4_116_and_117():
    assert pressure_pa(1013.25) == 101325.       # 1.17: hPa
    assert pressure_pa(101325.) == 101325.       # 1.16: Pa


def test_stream_stats_counts_gaps():
    stats = StreamStats(250.)
    t = 0
    for k in range(1000):
        t += 4000 if k != 500 else 16000          # one 16 ms gap = 3 missing samples
        stats.add(t)
    stats.add(t)                                  # duplicate
    s = stats.summary()
    assert s['gaps_over_1_5x'] == 1 and s['missing_estimate'] == 3 and s['duplicates'] == 1
    assert abs(s['rate_hz'] - 999 / (s['span_s'])) < 1e-9


def test_imu_bias_restorer_adds_back_ekf2_biases():
    from regain.px4_mavlink import ImuBiasRestorer, ONE_G
    import random

    class Scaled(object):
        def __init__(self, ms, acc, gyro):
            self.time_boot_ms = ms
            # PX4 casts to int16 (cut toward zero), SCALED_IMU.hpp
            self.xacc, self.yacc, self.zacc = (int(a * 1000. / ONE_G) for a in acc)
            self.xgyro, self.ygyro, self.zgyro = (int(g * 1000.) for g in gyro)

    rng = random.Random(1)
    r = ImuBiasRestorer(tau_accel_s=0.5, tau_gyro_s=0.1)
    true_acc, true_gyro = (0.2, -0.1, -9.81), (0.01, -0.02, 0.003)
    acc_bias, gyro_bias = (0.3, -0.2, 0.0), (0.0004, -0.0003, 0.0018)   # EKF2's estimates, subtracted in HIGHRES_IMU
    out = None
    for k in range(2500):
        t_us = 1000000 + 4000 * k
        noise = [rng.gauss(0., 0.00087) for _ in range(3)]               # dithers the whole-mrad/s quantization
        gyro = tuple(g + n for g, n in zip(true_gyro, noise))
        out = r.restore(t_us, tuple(a - b for a, b in zip(true_acc, acc_bias)),
                        tuple(g - b for g, b in zip(gyro, gyro_bias)))
        r.on_scaled(Scaled(t_us // 1000 + 1, true_acc, gyro))     # sent right after, stamped at publication
    assert r.paired == 2500 and r.unpaired == 0
    assert all(abs(o - a) < 0.01 for o, a in zip(out[0], true_acc))
    assert all(abs(b - e) < 0.0003 for b, e in zip(r.gyro_bias, gyro_bias))


def test_imu_bias_restorer_has_no_quantization_mean():
    """PX4 cuts SCALED_IMU toward zero; the restored vertical acceleration (about -1 g in FRD) keeps no 0.5 mG offset."""
    from regain.px4_mavlink import ImuBiasRestorer, ONE_G, dequantize
    import random

    assert (dequantize(3), dequantize(-3), dequantize(0)) == (3.5, -3.5, 0.)

    class Scaled(object):
        def __init__(self, ms, acc, gyro):
            self.time_boot_ms = ms
            self.xacc, self.yacc, self.zacc = (int(a * 1000. / ONE_G) for a in acc)
            self.xgyro, self.ygyro, self.zgyro = (int(g * 1000.) for g in gyro)

    rng = random.Random(2)
    r = ImuBiasRestorer(tau_accel_s=0.5, tau_gyro_s=0.1)
    errors = []
    for k in range(5000):
        t_us = 1000000 + 4000 * k
        acc = (0.05 + rng.gauss(0., 0.02), -0.03 + rng.gauss(0., 0.02), -ONE_G + rng.gauss(0., 0.02))
        out = r.restore(t_us, acc, (0., 0., 0.))           # EKF2 biases zero: the restored value should be the input
        r.on_scaled(Scaled(t_us // 1000 + 1, acc, (0., 0., 0.)))
        if k > 1000:
            errors.append(out[0][2] - acc[2])
    assert abs(sum(errors) / len(errors)) < 0.0008       # cut toward zero without dequantize: +0.0049 m/s^2
