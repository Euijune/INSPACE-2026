# MAVLink link to PX4

INSPACE-2026 talks to PX4 over MAVLink only (no uXRCE-DDS). `regain/px4_mavlink.py` is the link layer, used on the
desktop (Python 3.10) and on the Jetson Xavier NX (Python 3.6): one connection (serial, or UDP to PX4 SITL), clock
synchronisation, the flight controller's IMU stream and the external-vision output. `scripts/fc/bench_link.py`
checks a link on the bench.

## What the link does

| Part | MAVLink | Notes |
|---|---|---|
| Clock offset | `TIMESYNC` both ways | The companion asks every 0.1 s and fits offset and clock rate to the answers with a round trip under 10 ms (`TimesyncEstimator`). It also answers PX4's requests: PX4 converts the `time_usec` of incoming odometry into its own clock only after 500 such answers (`src/lib/timesync`, about 50 s at PX4's 10 Hz); until then it stamps odometry with its arrival time. Start the link early (before takeoff). |
| FC IMU | `HIGHRES_IMU`, rate set with `MAV_CMD_SET_MESSAGE_INTERVAL` | Runtime only; nothing is written to the FC. One message per `vehicle_imu` sample of the selected accelerometer (`IMU_INTEG_RATE`, 200 Hz by default): integration-interval mean acceleration and angular rate (one raw sample per interval when the raw IMU rate equals `IMU_INTEG_RATE`, as in SITL), FRD body frame, **EKF2's accelerometer and gyro bias estimates subtracted**. `time_usec` is the FC sample time, converted to the companion clock with the fitted offset. Barometer fields (`fields_updated` bits 9, 11, 12) arrive with each new `vehicle_air_data` sample. |
| External vision | `ODOMETRY` | `odometry_fields()` maps the estimator's external-vision dict: pose and velocity in `MAV_FRAME_LOCAL_NED`, `q` body FRD to NED (w, x, y, z), variances on the covariance diagonals PX4 reads (indices 0, 6, 11 position and velocity; 15, 18, 20 orientation), `estimator_type` VIO (MAVLink 2 extension, so the link uses MAVLink 2), `reset_counter`, `quality`. `time_usec` is the capture time in the companion clock. |
| Shell | `SERIAL_CONTROL` | `Px4Link.shell()` for read-only `listener` checks. |

PX4 1.16.2 (KOA FC) and 1.17.0 (SITL) handle `ODOMETRY` and `TIMESYNC` with the same code. One difference:
`HIGHRES_IMU.abs_pressure` is Pa in 1.16 and hPa in 1.17 (`pressure_pa()` takes both).

PX4 streams `TIMESYNC` (10 Hz) in the Onboard, External Vision and USB (Config) MAVLink modes, not in Normal.
For the Xavier on TELEM2 use `MAV_1_MODE` Onboard or External Vision (the latter streams `HIGHRES_IMU` unlimited).

## Bench check

```bash
PYTHONPATH=build/sim/python scripts/fc/bench_link.py --device udpin:0.0.0.0:14540 --seconds 70 --odometry --shell
PYTHONPATH=build/sim/python scripts/fc/bench_link.py --device /dev/serial/by-id/usb-...-if00 --baud 921600 --seconds 30
```

PX4 SITL for the check runs without Gazebo, on PX4's built-in simulator:
`PX4_SYS_AUTOSTART=10040 PX4_SIM_MODEL=sihsim_quadx build/px4/build/px4_sitl_default/bin/px4 -d build/px4/build/px4_sitl_default/etc`
(from an empty working folder); its onboard link sends to UDP 14540.

Measured on PX4 SITL 1.17.0 + SIH (2026-12-22):

| Quantity | Value |
|---|---|
| `HIGHRES_IMU` requested / received | 250 Hz / 213 Hz (SIH loop 4 ms, `IMU_INTEG_RATE` 200: intervals of 4 and 8 ms) |
| Barometer fields | 9.8 Hz |
| `TIMESYNC` round trip | median 0.08 ms, 1 of 296 over 10 ms |
| SITL clock rate against the desktop | −1.8 % (lockstep clock) |
| IMU arrival delay after the fitted offset | median 3.8 ms, p95 8.6 ms |
| `ODOMETRY` in `vehicle_visual_odometry` | position, quaternion, velocity, all variances, frames, reset counter and quality as sent |
| PX4 converts the odometry time | after about 50–60 s (500 answers); before that `timestamp_sample` = arrival time |
| After convergence | `timestamp_sample` 17–33 ms after the true capture time: PX4's filter lags the 1.8 % lockstep clock rate. A flight controller's crystal differs by ppm, so this lag should vanish there (to be measured on the FC). |

## Closed-loop flight structure (SITL, as on the drone)

| Computer | Runs | PX4 link |
|---|---|---|
| Xavier NX | `geovins/board_flight.py`: estimator host, matchers, mission supervisor (`sim/mission/px4_supervisor.py`), one MAVLink link | UDP `udpin:0.0.0.0:14591` to PX4 SITL now, TELEM2 (`MAV_1_MODE` 8, External Vision) on the FC later |
| Desktop | Gazebo, PX4 SITL, GNSS bridge (`HIL_GPS` on 14580), truth and Gazebo IMU recorder (scoring only), camera frame sender (TCP, C270 stand-in) | PX4 SITL opens `mavlink start -x -u 14590 -r 4000000 -m extvision -o 14591 -t <board>` (added to the flight's `px4-rc.mavlink` by the launcher) |

No uXRCE-DDS anywhere: the launcher comments PX4's `uxrce_dds_client start` out of the flight rootfs, and nothing in the repository uses px4_msgs. No truth reaches the board.

**Board link.** The supervisor and the estimator share the link (`NativeMissionTransport(connection=...)` with `feed()`); the link uses the transport's ids (254/190) because PX4's mission protocol answers the sender. Streams requested at runtime: `HIGHRES_IMU` and `SCALED_IMU` 250 Hz, `LOCAL_POSITION_NED` 30, `GLOBAL_POSITION_INT` and `ATTITUDE` 20, `EXTENDED_SYS_STATE`, `ESTIMATOR_STATUS`, `GPS_RAW_INT` 5, `GPS_GLOBAL_ORIGIN`, `HOME_POSITION` 1 Hz (`IMU_INTEG_RATE` 250 for these flights).

**IMU.** `HIGHRES_IMU` is `vehicle_imu` in body FRD: PX4 integrates the raw samples with the trapezoidal rule (`src/modules/sensors/Integrator.hpp`, `(val + last_val) * dt / 2`) and sends the integral divided by its interval, stamped with the newest sample's time. In SITL (Gazebo IMU 250 Hz, `sim/px4/models/s500_nav_base/model.sdf`, `IMU_INTEG_RATE` 250; flight log `delta_angle_dt` 4,000 µs) each message is therefore the mean of the newest and the previous Gazebo sample (RMS difference to that mean 0.0003 rad/s and 0.006 m/s², to the newest sample alone 0.003 rad/s and 0.13 m/s²): a two-sample smoothing that represents the motion about half a sample (2 ms) before its time stamp. On the flight controller it is the mean over the integration interval of the faster raw samples, likewise centred about half an interval before the stamp. EKF2's bias estimates are subtracted, and both move in flight: the accelerometer bias by 0.1–0.4 m/s² within seconds, the gyro bias (yaw axis above all) by 1–2 mrad/s over tens of seconds, more after a source switch. A visual-inertial filter reads either as motion. In open-loop filter replays of KHU R1 (`geovins/replay_imu.py`, 2026-12-28), leaving the gyro bias in raised the waypoint-flight error from 1.4–3 m to 9–45 m. The replays keep the map packets that the flight produced with its own IMU, so they favour the IMU that was flown: they show the size of the effect and do not rank IMU variants (the Gazebo IMU itself replayed worse than the flown one). `SCALED_IMU` carries the same sample without the subtraction (whole mG, mrad/s, ms; PX4 casts to an integer, which cuts toward zero, so `dequantize` takes the middle of each step: left as cut, the vertical axis, which always holds about 1 g, came out 0.0049 m/s² short in every flight, and with the map matches rejected for a while this pulled the filter's height down by several metres, and with it the speed it read from the image motion); `ImuBiasRestorer` pairs the two (SCALED_IMU follows its HIGHRES_IMU in the same stream pass), smooths the difference (time constants in `configs/geovins/flight.json`, `px4.imu_bias_tau_s`) and adds both biases back. MAVLink has no message with EKF2's biases. The filter gets FLU (x, −y, −z) as `T_cam_imu` expects.

**Clock.** PX4 SITL in lockstep runs at the simulation rate, which PX4's offset-only TIMESYNC filter cannot follow against a wall clock (`ODOMETRY` then arrives with wrong sample times and EKF2 drops the external vision). In SITL the board therefore answers TIMESYNC with its estimate of PX4's clock (the newest `HIGHRES_IMU` time advanced by its monotonic clock) and stamps `ODOMETRY` with the capture time in PX4's clock. On the flight controller the board's monotonic clock is used (`imu_time` `companion`).

**EKF2 source switches without `estimator_status_flags`.** MAVLink has no per-source fusion flags. The supervisor confirms each switch with the `PARAM_VALUE` echo of every changed parameter and then:

| Switch | Confirmation |
|---|---|
| WARMUP (GNSS ready) | `GPS_RAW_INT` 3D fix; `ESTIMATOR_STATUS` attitude, velocity, relative and absolute horizontal and absolute vertical position valid (`CONST_POS_MODE` is ignored: PX4 sets it whenever the vehicle is at rest); `GLOBAL_POSITION_INT` within max(5 m, 3 eph) of the fix; `GPS_GLOBAL_ORIGIN` at the launch point (requested with `MAV_CMD_REQUEST_MESSAGE`, PX4 streams it only on change) |
| ROUTE_HANDOVER (external vision) | `EKF2_GPS_CTRL` 0, `EKF2_EV_CTRL` 13, `EKF2_HGT_REF` 0 echoed; `LOCAL_POSITION_NED` within 1 m of the newest `ODOMETRY` sent (at most 0.5 s old) for 1 s without a break; estimator ready at the switch |
| LAND_EV_WARMUP (GNSS only) | `EKF2_GPS_CTRL` 3, `EKF2_EV_CTRL` 0, `EKF2_HGT_REF` 1 echoed (the board has stopped `ODOMETRY`); GNSS agreement as in WARMUP for 1 s |

EKF2's position and height resets and its source flags are read after the flight from PX4's flight log (`geovins/score.py`, pyulog in `build/sim/python`).

Landing detection uses `EXTENDED_SYS_STATE.landed_state` and the armed bit of `HEARTBEAT`; navigation states come from the PX4 custom mode in `HEARTBEAT` (`px4_nav_state`), failsafe from `MAV_STATE_CRITICAL`.

Board: `pymavlink` 2.4.43 (with `future` 1.0.0 and `lxml` 5.2.0) is installed in `/data/regain_runtime/env36`; import it with `scripts/board/env.sh` sourced (`OPENBLAS_CORETYPE=ARMV8`).
