# MAVLink link to PX4

INSPACE-2026 talks to PX4 over MAVLink only (no uXRCE-DDS). `regain/px4_mavlink.py` is the link layer, used on the
desktop (Python 3.10) and on the Jetson Xavier NX (Python 3.6): one connection (serial, or UDP to PX4 SITL), clock
synchronisation, the flight controller's IMU stream and the external-vision output. `scripts/fc/bench_link.py`
checks a link on the bench.

## What the link does

| Part | MAVLink | Notes |
|---|---|---|
| Clock offset | `TIMESYNC` both ways | The companion asks every 0.1 s and fits offset and clock rate to the answers with a round trip under 10 ms (`TimesyncEstimator`). It also answers PX4's requests: PX4 converts the `time_usec` of incoming odometry into its own clock only after 500 such answers (`src/lib/timesync`, about 50 s at PX4's 10 Hz); until then it stamps odometry with its arrival time. Start the link early (before takeoff). |
| FC IMU | `HIGHRES_IMU`, rate set with `MAV_CMD_SET_MESSAGE_INTERVAL` | Runtime only; nothing is written to the FC. One message per `vehicle_imu` sample of the selected accelerometer (`IMU_INTEG_RATE`, 200 Hz by default): integration-interval mean acceleration and angular rate, FRD body frame, **EKF2's accelerometer and gyro bias estimates subtracted**. `time_usec` is the FC sample time, converted to the companion clock with the fitted offset. Barometer fields (`fields_updated` bits 9, 11, 12) arrive with each new `vehicle_air_data` sample. |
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

## Removing uXRCE-DDS (next step)

| File | Uses today (DDS) | MAVLink replacement |
|---|---|---|
| `sim/mission/supervisor.py` | `vehicle_status_v1` (arming, nav state, failsafe) | `HEARTBEAT` (armed bit, PX4 custom mode), `CURRENT_MODE`; failsafe from the mode change and `SYS_STATUS`/`STATUSTEXT` |
| | `vehicle_local_position_v1` (validity, heading, EKF origin, reset counters and deltas) | `LOCAL_POSITION_NED`, `ATTITUDE` (yaw), `GPS_GLOBAL_ORIGIN` (request with `MAV_CMD_REQUEST_MESSAGE`), validity from `ESTIMATOR_STATUS.flags`; resets from `ODOMETRY.reset_counter` (PX4 out) and the position step |
| | `vehicle_global_position` (known start, launch altitude) | `GLOBAL_POSITION_INT` (+ `ATTITUDE` yaw); sample time from `time_boot_ms` via the link's offset |
| | `vehicle_odometry` | PX4's `ODOMETRY` out (30 Hz in Onboard mode) |
| | `vehicle_land_detected` | `EXTENDED_SYS_STATE.landed_state` |
| | `estimator_status_flags` (`cs_ev_*`, `cs_gnss_pos`: handover and landing checks) | No MAVLink equivalent: confirm the EKF2 parameters with `PARAM_VALUE` (already done), then check that PX4's position follows the sent external vision (`LOCAL_POSITION_NED` against the last `ODOMETRY`) and `ESTIMATOR_STATUS` flags/test ratios; `listener estimator_status_flags` over the shell for development only |
| `drivers/closedloop/relay.py`, `geovins/relay.py` | publish `VehicleOdometry` on `/fmu/in/vehicle_visual_odometry` | `Px4Link.send_odometry()`; the relay keeps answering `TIMESYNC` from the start of the flight |
| Board estimator input (SITL) | Gazebo IMU over the desktop link | `HIGHRES_IMU` from PX4 through the link: FRD body frame and EKF2 bias already removed; the camera–IMU extrinsics (`T_cam_imu`) must refer to the FC's body frame |
| `sim/gnss/gnss_bridge.py` | logs `vehicle_gps_position`, `estimator_status_flags` | `GPS_RAW_INT`, `ESTIMATOR_STATUS` |
| `sim/launch/record_truth.py` | `vehicle_land_detected` for touchdown | `EXTENDED_SYS_STATE` |
| `sim/launch/launch_route.py`, `configs/sim/px4.json` (`xrce_agent_port`), `scripts/build_sim.sh` (`--with-agent`, px4_msgs), `sim/launch/env.sh` (`PX4_MSGS_PREFIX`), `sim/ros2_ws/.../topics.py` (`PX4_VISUAL_ODOMETRY`), smoke and campaign scripts (`XRCE_AGENT`) | start the agent, build px4_msgs | remove; PX4's `uxrce_dds_client` can stay unused |
| One serial port on the vehicle | — | the supervisor and the estimator share the one TELEM2 link: run both in one process on the Xavier, or route the link (e.g. mavlink-router) |

Board: `pymavlink` 2.4.43 (with `future` 1.0.0 and `lxml` 5.2.0) is installed in `/data/regain_runtime/env36`; import it with `scripts/board/env.sh` sourced (`OPENBLAS_CORETYPE=ARMV8`).
