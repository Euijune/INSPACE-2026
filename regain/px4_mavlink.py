"""MAVLink link to PX4: clock synchronisation, FC IMU stream and external-vision odometry.

The companion computer (desktop in SITL, Jetson Xavier NX on the vehicle) talks to PX4 over one MAVLink link
(serial or UDP); no uXRCE-DDS. Python 3.6 compatible (the board runs Python 3.6).

Clocks. The companion clock is ``time.monotonic()`` in microseconds (``local_us``). PX4 timestamps HIGHRES_IMU with
its own clock (``hrt``). Two TIMESYNC exchanges run on the same link:

- the companion asks (``tc1 = 0``, ``ts1`` = companion ns) and PX4 answers with its time in ``tc1``; the round trip
  gives ``offset_us`` = FC clock - companion clock, which converts FC sample times to the companion clock;
- PX4 asks (``tc1 = 0``, ``ts1`` = FC ns, streamed at 10 Hz in the onboard, external-vision and USB modes) and the
  companion answers with its own time. PX4 needs 500 answers with a round trip under 10 ms
  (``src/lib/timesync``) before it converts the ``time_usec`` of ODOMETRY into its clock; until then it stamps an
  odometry message with its arrival time.

HIGHRES_IMU (PX4 ``streams/HIGHRES_IMU.hpp``): one message per ``vehicle_imu`` sample of the selected accelerometer,
i.e. at ``IMU_INTEG_RATE``; acceleration and angular rate are the integration-interval means in the FRD body frame
with the EKF2 sensor-bias estimates subtracted. ``time_usec`` is the sample time in the FC clock. Barometer fields are
marked in ``fields_updated`` (bits 9, 11, 12) when ``vehicle_air_data`` was updated; ``abs_pressure`` is hPa in PX4
1.17 and Pa in PX4 1.16 (the unit was fixed in 1.17), so ``pressure_pa`` takes either.

ODOMETRY (PX4 ``mavlink_receiver.cpp handle_message_odometry``, same in 1.16.2 and 1.17): pose in
MAV_FRAME_LOCAL_NED, velocity in MAV_FRAME_LOCAL_NED (``child_frame_id``), ``q`` body FRD to NED (w, x, y, z), the
variances on the diagonal of the 6x6 upper-triangle covariances (indices 0, 6, 11 position / velocity, 15, 18, 20
orientation), estimator type VIO so that it reaches ``vehicle_visual_odometry``.
"""
import math
import os
import time

os.environ.setdefault('MAVLINK20', '1')   # ODOMETRY's estimator_type and quality are MAVLink 2 extensions

MSG_HIGHRES_IMU = 105
MSG_TIMESYNC = 111
MSG_ODOMETRY = 331
MAV_CMD_SET_MESSAGE_INTERVAL = 511
MAV_FRAME_LOCAL_NED = 1
MAV_ESTIMATOR_TYPE_VIO = 3
POSE_DIAGONAL = (0, 6, 11, 15, 18, 20)     # upper-triangle indices of the 6x6 diagonal
BARO_FIELDS = (1 << 9) | (1 << 11) | (1 << 12)
ONE_G = 9.80665                              # PX4 CONSTANTS_ONE_G (SCALED_IMU accel in mG)
PX4_TIMESYNC_MAX_RTT_US = 10000              # PX4 ignores timesync samples with a longer round trip


def local_us():
    """Companion clock (monotonic) in microseconds."""
    return int(time.monotonic() * 1e6)


# ---- pure parts ---------------------------------------------------------------------------------------------------
class TimesyncEstimator(object):
    """Offset FC clock - companion clock from TIMESYNC round trips.

    The offset is a straight line in companion time fitted to the recent low-RTT samples (offset and clock-rate
    difference, like PX4's own filter): a flight controller's crystal drifts by tens of ppm, PX4 SITL's lockstep
    clock by percent. ``fc_to_local_us`` and ``local_to_fc_us`` evaluate the line at the requested time."""

    def __init__(self, window=50, max_rtt_us=PX4_TIMESYNC_MAX_RTT_US):
        self.window = int(window)
        self.max_rtt_us = float(max_rtt_us)
        self.samples = []          # (companion time of the sample in us, offset_us, rtt_us), accepted only
        self.rejected = 0
        self.rtts = []
        self._fit = None

    def add(self, request_local_ns, fc_ns, reply_local_ns):
        """One answered request: companion time when sent, FC time in the answer, companion time when received."""
        rtt_us = (reply_local_ns - request_local_ns) / 1000.
        if rtt_us < 0:
            return None
        self.rtts.append(rtt_us)
        if rtt_us > self.max_rtt_us:
            self.rejected += 1
            return None
        middle_us = (request_local_ns + reply_local_ns) / 2000.
        offset_us = fc_ns / 1000. - middle_us
        self.samples.append((middle_us, offset_us, rtt_us))
        del self.samples[:-self.window]
        self._fit = None
        return offset_us

    def fit(self):
        """(t0, offset at t0, rate) of the least-squares line; rate is 0 with fewer than 5 samples."""
        if self._fit is None and self.samples:
            t = [s[0] for s in self.samples]
            y = [s[1] for s in self.samples]
            t0 = t[-1]
            n = len(t)
            if n < 5:
                ordered = sorted(y)
                self._fit = (t0, ordered[n // 2], 0.)
            else:
                tm = sum(t) / n
                ym = sum(y) / n
                sxx = sum((a - tm) ** 2 for a in t)
                rate = sum((a - tm) * (b - ym) for a, b in zip(t, y)) / sxx if sxx > 0 else 0.
                self._fit = (t0, ym + rate * (t0 - tm), rate)
        return self._fit

    def offset_at(self, local):
        fit = self.fit()
        if fit is None:
            return None
        t0, offset0, rate = fit
        return offset0 + rate * (local - t0)

    @property
    def offset_us(self):
        fit = self.fit()
        return None if fit is None else fit[1]

    def fc_to_local_us(self, fc_us):
        fit = self.fit()
        if fit is None:
            return None
        guess = fc_us - fit[1]
        return fc_us - self.offset_at(guess)

    def local_to_fc_us(self, local):
        offset = self.offset_at(local)
        return None if offset is None else local + offset

    def summary(self):
        rtts = sorted(self.rtts)
        fit = self.fit()
        residuals = [s[1] - self.offset_at(s[0]) for s in self.samples] if fit else []
        rms = (sum(r * r for r in residuals) / len(residuals)) ** 0.5 if residuals else None
        return dict(answered=len(rtts), accepted=len(self.rtts) - self.rejected, rejected_high_rtt=self.rejected,
                    offset_us=fit[1] if fit else None, clock_rate_ppm=fit[2] * 1e6 if fit else None,
                    fit_residual_rms_us=rms, rtt_us_median=rtts[len(rtts) // 2] if rtts else None,
                    rtt_us_max=rtts[-1] if rtts else None)


def pressure_pa(abs_pressure):
    """HIGHRES_IMU abs_pressure in Pa: PX4 1.17 sends hPa, PX4 1.16 Pa."""
    value = float(abs_pressure)
    return value * 100. if value < 2000. else value


def imu_flu(sample):
    """[t_s, gx, gy, gz, ax, ay, az] in the body FLU frame (the frame of the Gazebo IMU and of T_cam_imu) from an
    ``imu_sample`` dict (FRD, PX4's HIGHRES_IMU: bias-corrected, integrated over IMU_INTEG_RATE)."""
    g, a = sample['gyro_frd'], sample['accel_frd']
    return [sample['time_us'] / 1e6, g[0], -g[1], -g[2], a[0], -a[1], -a[2]]


def imu_sample(msg, local_time_us):
    """One HIGHRES_IMU message as a sample dict; ``local_time_us`` is its FC sample time in the companion clock."""
    sample = dict(fc_time_us=int(msg.time_usec), time_us=local_time_us,
                  accel_frd=(msg.xacc, msg.yacc, msg.zacc), gyro_frd=(msg.xgyro, msg.ygyro, msg.zgyro),
                  fields_updated=int(msg.fields_updated))
    if (int(msg.fields_updated) & BARO_FIELDS) == BARO_FIELDS:
        sample.update(pressure_pa=pressure_pa(msg.abs_pressure), pressure_alt_m=float(msg.pressure_alt),
                      temperature_c=float(msg.temperature))
    return sample


def dequantize(value):
    """Middle of the step of an integer that PX4 cut toward zero from a float (``(int16_t)x``): n + 0.5 sign(n); 0 for 0
    (whose step, -1 to 1, is centred on 0)."""
    value = int(value)
    return value + .5 if value > 0 else (value - .5 if value < 0 else 0.)


class ImuBiasRestorer(object):
    """EKF2's accelerometer and gyro bias estimates, put back onto HIGHRES_IMU.

    PX4's HIGHRES_IMU subtracts EKF2's current bias estimates (``estimator_sensor_bias``). Both move in flight: the
    accelerometer bias by tenths of m/s^2 within seconds, the gyro bias (yaw axis above all) by 1-2 mrad/s over tens of
    seconds, more after an EKF2 source switch. A visual-inertial filter takes either for motion; a yaw-rate error of
    2 mrad/s alone turns the heading by several degrees in a minute. SCALED_IMU carries the same ``vehicle_imu``
    sample without the subtraction, but in whole mG, mrad/s and ms, cut toward zero by PX4's integer cast
    (``SCALED_IMU.hpp``); ``dequantize`` takes the middle of each step, so the quantization has no mean (left as cut, the
    vertical axis, which always holds about 1 g, was 0.5 mG = 0.0049 m/s^2 short in every flight). The difference for
    the same sample is then EKF2's bias plus a zero-mean quantization; its exponential mean (PX4 time; time constant ``tau_accel_s`` for the accelerometer,
    ``tau_gyro_s`` for the gyro) is added back to every HIGHRES_IMU sample. A shorter time constant follows a moving
    bias with less delay and averages fewer quantization steps.
    MAVLink has no message with the biases themselves."""

    def __init__(self, tau_accel_s=0.5, tau_gyro_s=0.5, window_ms=10):
        self.tau_s = (float(tau_accel_s),) * 3 + (float(tau_gyro_s),) * 3
        self.window_ms = int(window_ms)
        self.pending = None         # newest HIGHRES_IMU not yet paired: (sample time us, accel FRD, gyro FRD as sent)
        self.bias = None            # FRD: accel m/s^2 (3), gyro rad/s (3)
        self.last_us = None
        self.paired = self.unpaired = 0
        self.lag_ms = {}            # SCALED_IMU stamp minus HIGHRES_IMU sample time, ms -> count

    @property
    def accel_bias(self):
        return tuple(self.bias[:3]) if self.bias is not None else None

    @property
    def gyro_bias(self):
        return tuple(self.bias[3:]) if self.bias is not None else None

    def restore(self, fc_time_us, accel_frd, gyro_frd):
        """HIGHRES_IMU acceleration and angular rate (FRD) with the newest bias estimates added back (unchanged
        before the first pair). PX4 sends the SCALED_IMU of the same ``vehicle_imu`` sample right after it, in the same
        stream pass; ``on_scaled`` pairs them then."""
        if self.pending is not None:
            self.unpaired += 1
        self.pending = (int(fc_time_us), tuple(accel_frd), tuple(gyro_frd))
        if self.bias is None:
            return tuple(accel_frd), tuple(gyro_frd)
        return (tuple(a + b for a, b in zip(accel_frd, self.bias[:3])),
                tuple(g + b for g, b in zip(gyro_frd, self.bias[3:])))

    def on_scaled(self, msg):
        if self.pending is None:
            return
        time_us, accel, gyro = self.pending
        lag_ms = int(msg.time_boot_ms) - time_us // 1000   # SCALED_IMU: publication time, HIGHRES_IMU: sample time
        if not 0 <= lag_ms <= self.window_ms:
            return
        self.pending = None
        self.paired += 1
        self.lag_ms[lag_ms] = self.lag_ms.get(lag_ms, 0) + 1
        scaled = tuple(dequantize(v) * k for v, k in zip(
            (msg.xacc, msg.yacc, msg.zacc, msg.xgyro, msg.ygyro, msg.zgyro), (ONE_G / 1000.,) * 3 + (1e-3,) * 3))
        diff = [a - b for a, b in zip(scaled, accel + gyro)]
        if self.bias is None:
            self.bias = diff
        else:
            # pairs come in sample order; a lost or repeated sample must not stop the mean (step 1-100 ms)
            dt = (time_us - self.last_us) / 1e6 if self.last_us is not None else 0.004
            dt = min(max(dt, 0.001), 0.1)
            self.bias = [b + (1. - math.exp(-dt / tau)) * (d - b) for b, d, tau in zip(self.bias, diff, self.tau_s)]
        self.last_us = time_us


class StreamStats(object):
    """Rate, gaps and jitter of a timestamped stream (FC sample times, microseconds)."""

    def __init__(self, nominal_hz):
        self.nominal_dt_us = 1e6 / float(nominal_hz)
        self.times = []
        self.duplicates = 0

    def add(self, t_us):
        if self.times and t_us <= self.times[-1]:
            self.duplicates += 1
            return
        self.times.append(t_us)

    def summary(self):
        t = self.times
        if len(t) < 3:
            return dict(samples=len(t))
        dts = [b - a for a, b in zip(t[:-1], t[1:])]
        mean = sum(dts) / len(dts)
        std = math.sqrt(sum((d - mean) ** 2 for d in dts) / len(dts))
        gaps = [d for d in dts if d > 1.5 * self.nominal_dt_us]
        span_s = (t[-1] - t[0]) / 1e6
        return dict(samples=len(t), span_s=span_s, rate_hz=(len(t) - 1) / span_s if span_s > 0 else None,
                    dt_us_mean=mean, dt_us_std=std, dt_us_max=max(dts), gaps_over_1_5x=len(gaps),
                    missing_estimate=int(round(sum(d / self.nominal_dt_us - 1 for d in gaps))),
                    duplicates=self.duplicates)


def odometry_fields(ev, time_usec):
    """MAVLink ODOMETRY fields of one external-vision dict (``regain.filter.estimator.external_vision``: NED position,
    q w,x,y,z body FRD to NED, NED velocity, variances, reset counter). ``time_usec``: capture time, companion clock."""
    pose_cov = [0.] * 21
    vel_cov = [0.] * 21
    for index, value in zip(POSE_DIAGONAL[:3], ev['position_variance']):
        pose_cov[index] = float(value)
    for index, value in zip(POSE_DIAGONAL[3:], ev['orientation_variance']):
        pose_cov[index] = float(value)
    for index, value in zip(POSE_DIAGONAL[:3], ev['velocity_variance']):
        vel_cov[index] = float(value)
    for index in POSE_DIAGONAL[3:]:
        vel_cov[index] = float('nan')   # angular rates are not sent
    x, y, z = (float(v) for v in ev['position'])
    vx, vy, vz = (float(v) for v in ev['velocity'])
    return dict(time_usec=int(time_usec), frame_id=MAV_FRAME_LOCAL_NED, child_frame_id=MAV_FRAME_LOCAL_NED,
                x=x, y=y, z=z, q=[float(v) for v in ev['q']], vx=vx, vy=vy, vz=vz,
                rollspeed=float('nan'), pitchspeed=float('nan'), yawspeed=float('nan'),
                pose_covariance=pose_cov, velocity_covariance=vel_cov,
                reset_counter=int(ev.get('reset_counter', 0)) & 0xFF, estimator_type=MAV_ESTIMATOR_TYPE_VIO,
                quality=int(ev.get('quality', 100)))


# ---- link -----------------------------------------------------------------------------------------------------------
class Px4Link(object):
    """One MAVLink connection to PX4 (``device``: serial path or a pymavlink UDP URL such as ``udpin:0.0.0.0:14540``)."""

    def __init__(self, device, baud=921600, source_system=1, source_component=191, timesync_window=50,
                 imu_time='companion', clock_us=None, imu_bias_tau_s=(0.5, 0.5)):
        """``imu_time``: 'companion' converts HIGHRES_IMU sample times to the companion clock (needs TIMESYNC);
        'fc' keeps PX4's own clock (PX4 SITL in lockstep, whose clock is the simulation time of the camera stamps).
        ``clock_us``: the companion clock answered in TIMESYNC (default: this computer's monotonic clock). PX4 SITL in
        lockstep runs at the simulation rate, which PX4's offset-only TIMESYNC filter cannot follow; there the
        companion answers with its estimate of PX4's clock, so that PX4's offset stays near zero and ODOMETRY stamped
        in PX4's clock passes unchanged."""
        if imu_time not in ('companion', 'fc'):
            raise ValueError('imu_time must be companion or fc')
        self.imu_time = imu_time
        self.clock_us = clock_us or local_us
        self.imu_bias = ImuBiasRestorer(*imu_bias_tau_s)   # (accel, gyro) s; needs SCALED_IMU at the HIGHRES_IMU rate (see set_message_interval)
        from pymavlink import mavutil
        self.mavutil = mavutil
        self.mav = mavutil.mavlink_connection(device, baud=baud, source_system=source_system,
                                              source_component=source_component, autoreconnect=True)
        port = getattr(self.mav, 'port', None)
        if hasattr(port, 'setsockopt'):   # UDP: room for seconds of 250 Hz IMU while the reader thread waits
            import socket
            try:
                port.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
            except OSError:
                pass
        self.timesync = TimesyncEstimator(window=timesync_window)
        self.pending_timesync = {}      # ts1 ns -> sent
        self.fc_timesync_answered = 0
        self.imu_handlers = []
        self.imu_without_sync = 0
        self.counts = {}

    # -- setup --
    def wait_heartbeat(self, timeout_s=10.):
        msg = self.mav.wait_heartbeat(timeout=timeout_s)
        if msg is None:
            raise TimeoutError('no PX4 heartbeat within {} s'.format(timeout_s))
        return msg

    def set_message_interval(self, message_id, rate_hz):
        """Runtime stream rate (MAV_CMD_SET_MESSAGE_INTERVAL); ``rate_hz`` 0 restores PX4's default for the link."""
        interval = 0. if not rate_hz else 1e6 / float(rate_hz)
        self.mav.mav.command_long_send(self.mav.target_system, self.mav.target_component,
                                       MAV_CMD_SET_MESSAGE_INTERVAL, 0, float(message_id), interval, 0, 0, 0, 0, 0)

    # -- timesync --
    def send_timesync_request(self):
        now = self.clock_us()
        if not now:            # the companion clock is not known yet (SITL: before the first HIGHRES_IMU)
            return
        now_ns = int(now) * 1000
        self.pending_timesync[now_ns] = True
        if len(self.pending_timesync) > 200:
            for key in sorted(self.pending_timesync)[:-100]:
                del self.pending_timesync[key]
        self.mav.mav.timesync_send(0, now_ns)

    def _on_timesync(self, msg):
        now = self.clock_us()
        if not now:
            return
        now_ns = int(now) * 1000
        if msg.tc1 == 0:                       # PX4 asks: answer with the companion time
            self.mav.mav.timesync_send(now_ns, msg.ts1)
            self.fc_timesync_answered += 1
        elif msg.ts1 in self.pending_timesync:  # answer to our request
            del self.pending_timesync[msg.ts1]
            self.timesync.add(msg.ts1, msg.tc1, now_ns)

    # -- IMU --
    def on_imu(self, handler):
        self.imu_handlers.append(handler)

    def _on_highres_imu(self, msg):
        if self.imu_time == 'fc':
            local = int(msg.time_usec)
        else:
            local = self.timesync.fc_to_local_us(int(msg.time_usec))
        if local is None:
            self.imu_without_sync += 1
            return
        sample = imu_sample(msg, local)
        sample['accel_frd_px4'], sample['gyro_frd_px4'] = sample['accel_frd'], sample['gyro_frd']
        sample['accel_frd'], sample['gyro_frd'] = self.imu_bias.restore(int(msg.time_usec), sample['accel_frd'],
                                                                         sample['gyro_frd'])
        sample['accel_bias_frd'] = self.imu_bias.accel_bias
        sample['gyro_bias_frd'] = self.imu_bias.gyro_bias
        for handler in self.imu_handlers:
            handler(sample)

    # -- external vision --
    def send_odometry(self, ev, capture_local_us):
        f = odometry_fields(ev, capture_local_us)
        self.mav.mav.odometry_send(f['time_usec'], f['frame_id'], f['child_frame_id'], f['x'], f['y'], f['z'], f['q'],
                                   f['vx'], f['vy'], f['vz'], f['rollspeed'], f['pitchspeed'], f['yawspeed'],
                                   f['pose_covariance'], f['velocity_covariance'], f['reset_counter'],
                                   f['estimator_type'], f['quality'])

    # -- receive loop --
    def service(self, timeout_s=0.01, handler=None):
        """Read every waiting message; TIMESYNC and HIGHRES_IMU are handled here, the rest goes to ``handler``."""
        msg = self.mav.recv_match(blocking=True, timeout=timeout_s)
        while msg is not None:
            kind = msg.get_type()
            self.counts[kind] = self.counts.get(kind, 0) + 1
            if kind == 'TIMESYNC':
                self._on_timesync(msg)
            elif kind == 'HIGHRES_IMU':
                self._on_highres_imu(msg)
            elif kind == 'SCALED_IMU':
                self.imu_bias.on_scaled(msg)
            elif handler is not None:
                handler(msg)
            msg = self.mav.recv_match(blocking=False)

    # -- NSH shell over SERIAL_CONTROL --
    def shell(self, command, wait_s=1.5):
        """Run one NSH command and return its output (read-only use: listeners, status)."""
        mavutil = self.mavutil
        flags = mavutil.mavlink.SERIAL_CONTROL_FLAG_EXCLUSIVE | mavutil.mavlink.SERIAL_CONTROL_FLAG_RESPOND \
            | mavutil.mavlink.SERIAL_CONTROL_FLAG_MULTI
        device = mavutil.mavlink.SERIAL_CONTROL_DEV_SHELL
        text = (command + '\n').encode()
        for start in range(0, len(text), 70):
            chunk = text[start:start + 70]
            self.mav.mav.serial_control_send(device, flags, 0, 0, len(chunk), list(chunk) + [0] * (70 - len(chunk)))
        output = []
        end = time.monotonic() + wait_s
        while time.monotonic() < end:
            msg = self.mav.recv_match(blocking=True, timeout=0.05)
            if msg is None:
                continue
            kind = msg.get_type()
            if kind == 'SERIAL_CONTROL':
                output.append(bytes(msg.data[:msg.count]).decode(errors='replace'))
                end = max(end, time.monotonic() + 0.3)
            elif kind == 'TIMESYNC':
                self._on_timesync(msg)
        self.mav.mav.serial_control_send(device, 0, 0, 0, 0, [0] * 70)   # release the shell
        return ''.join(output)
