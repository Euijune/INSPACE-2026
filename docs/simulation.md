# Simulation flights (Gazebo + PX4 SITL)

A simulation flight puts a simulated S500 quadrotor with a downward Logitech C270 camera model into a Gazebo Harmonic environment and flies one route as a PX4 native mission. PX4 takes off and holds on a simulated GNSS receiver. At the end of the hold the mission supervisor hands EKF2 to a *route estimator* through PX4's external-vision input and withholds GNSS for the whole route. After the last waypoint, or when the route is aborted, EKF2 returns to GNSS and PX4 lands in place. PX4 never flies Return (RTL).

Two flight modes use the same procedure:

| Mode | GNSS during ROUTE | Who navigates ROUTE | Used for |
|---|---|---|---|
| `closed-loop` | sent, not fused by EKF2 in ROUTE (`closed_loop_route_gnss` in `configs/sim/gnss.json`; `withheld` stops the fixes) | the route estimator (GeoVINS† + reprojection + REGAIN on the Xavier, `geovins/`) | closed-loop evaluation |
| `recording` | sent | PX4 on GNSS | recording camera and IMU input for open-loop replay (`drivers/openloop/`), smoke tests |

## Components

| Path | Role |
|---|---|
| `sim/launch/launch_route.py` | Launcher: prepares the run folder and starts every process of one flight |
| `sim/mission/px4_supervisor.py` | Mission supervisor over MAVLink: mission upload, takeoff, hold, EKF2 source switches, ROUTE, landing |
| `sim/mission/profiles.py` | Varying speed and altitude ROUTE profiles |
| `sim/mission/hold_release.py` | ROUTE start triggered by a live estimator during recordings |
| `sim/mission/route_seed.py` | EKF2 start point (hold start and ROUTE start) |
| `sim/gnss/` | Simulated GNSS receiver (HIL_GPS) and its error model |
| `sim/ros2_ws/src/regain_sim` | ROS 2 package: Gazebo sensor and mission-record topics, bridge configuration, mission upload over MAVLink, geodesy |
| `sim/px4/` | Airframe overlay, vehicle models and the seven world files |
| `sim/gz_plugins/` | Camera-mount plugin that holds the camera rigidly below the body |
| `configs/sim/` | Routes, camera profile, GNSS model, PX4 boot parameters and EKF2 source profiles |
| `third_party/px4/` | Pinned PX4 release, local patch and setup script |

## Setup

1. The environments (`environments/<environment>/routes/<route>/route.json`) and route profiles (`routes/profiles/<route>.json`) are read from the REGAIN dataset at `$REGAIN_DATA`.
2. Build PX4 SITL with the local changes (once):
   ```bash
   third_party/px4/setup_px4.sh ~/px4-regain      # clone v1.17.0, apply px4.patch, make px4_sitl
   export PX4_ROOT=~/px4-regain                   # SITL build: $PX4_ROOT/build/px4_sitl_default
   ```
   An existing tree with the same patch can be reused with `PX4_ROOT` (and `PX4_BUILD` if its build folder has another name).
3. Build the ROS 2 package, the Gazebo plugin and the Python dependencies into `build/`:
   ```bash
   scripts/build_sim.sh                 # ROS 2 package, Gazebo plugin, pymavlink and pyulog into build/
   ```
   PX4 talks to the flight over MAVLink only; the launcher removes PX4's `uxrce_dds_client` start from each flight's rootfs. Versions are listed in `third_party/VERSIONS.md`.
4. In every shell that runs a flight: `source sim/launch/env.sh`. It also puts the ROS 2 Python interpreter first on `PATH`, so a conda environment does not shadow it.

## Running a flight

```bash
source sim/launch/env.sh
python3 sim/launch/launch_route.py --route KHU_R1 --mode closed-loop \
    --run-dir RUN/runtime --score-dir RUN/scoring \
    --route-estimator geovins/relay.py \
    --sensor-recorder sim/launch/record_truth.py
```

The launcher takes the desktop Gazebo lock (`/tmp/regain-gazebo.lock`, or `$REGAIN_GAZEBO_LOCK`) for the whole flight; a caller that already holds it passes `--lock-held`. Only one Gazebo instance may run at a time. The exit status is 0 when the mission passed (route complete, landed, no failure), or when a `--route-cutoff-s` test ended and landed without failure.

Main options (`--help` lists all):

| Option | Meaning |
|---|---|
| `--route KEY` | route key in `configs/sim/routes.json`; sets the GNSS seed, hold height, launch pad and profile |
| `--route-file PATH` | an explicit `route.json` (with `--seed`, `--altitude-m`, optionally `--takeoff-pad`) |
| `--mode` | `closed-loop` or `recording` |
| `--route-estimator EXE` | estimator hook (contract below) |
| `--sensor-recorder EXE` | recorder hook, repeatable (contract below) |
| `--hold-s S` / `--hold-release FILE` | recording only: fixed GNSS hold, or hold until a live estimator's release event |
| `--initialization-timeout-s` | closed-loop hold budget for the estimator's initialization (default 90 s) |
| `--route-timeout-s` | ROUTE limit, simulation seconds (default 1,200 s) |
| `--timeout-s` | wall-clock limit of the whole flight (default 4,500 s); the supervisor's watchdog is 300 s shorter |
| `--route-cutoff-s S` | end ROUTE after S simulation seconds and land (tests only) |

### Flight phases

| Phase | What happens |
|---|---|
| WARMUP | The supervisor confirms the GNSS EKF2 profile (`EKF2_GPS_CTRL 3`, `EKF2_EV_CTRL 0`, GNSS height reference `EKF2_HGT_REF 1`), sets the EKF origin to the launch point, uploads the mission at PX4's measured launch altitude plus the hold height, waits until PX4 telemetry has been ready for 2 s, then commands takeoff and arms. |
| TAKEOFF | AUTO_TAKEOFF at 5 m/s to the hold height; the phase ends 2 s after PX4 enters AUTO_LOITER. |
| ROUTE_AUX_WARMUP | GNSS hold. The EKF2 start point is written (`hold_start_ekf2.json`) and published once on the known-start topic. closed-loop: wait for the estimator's health message (below), at most 90 s from the hold start. recording: wait `--hold-s` or the release event. |
| ROUTE_HANDOVER | closed-loop: EKF2 switches to `EKF2_GPS_CTRL 0`, `EKF2_EV_CTRL 13`, `EKF2_HGT_REF 0`: external-vision horizontal position, velocity and yaw, the barometer as the height reference until the landing; done when PX4 echoes the parameters and follows the external vision (`docs/mavlink.md`; 15 s limit). recording: GNSS stays. |
| ROUTE | AUTO_MISSION at 10 m/s (or the profile's speeds), 15 m acceptance radius; `route_start_ekf2.json` is written. In closed-loop flights GNSS fixes keep arriving as from a real receiver, EKF2 does not fuse them (`EKF2_GPS_CTRL 0`); the PX4 geofence checks them (`GF_SOURCE 1`). |
| LAND_EV_WARMUP | closed-loop: hold; EKF2 goes straight back to GNSS only (`EKF2_GPS_CTRL 3`, `EKF2_EV_CTRL 0`, `EKF2_HGT_REF 1`) and the board stops its external vision, until PX4's position agrees with GNSS (150 s limit). |
| LAND_HANDOVER | closed-loop: nothing left to switch (GNSS only since LAND_EV_WARMUP); landing command. |
| LAND | AUTO_LAND at the current position (0.7 m/s near the ground) until touchdown and disarm, then DONE. |

An abort during ROUTE goes through the same landing handover, so the vehicle always lands on GNSS: hold, GNSS only with external vision off at once (`landing_gnss`; an estimate that has diverged can then no longer steer the position or the heading), land once PX4 agrees with GNSS. Before arming the supervisor uploads the route's inclusion polygon (`configs/geofence/<route>.json`, 50 m around the launch point and the waypoints) besides the circular limits; a breach is a PX4 failsafe and starts the same fallback. Abort reasons appear in `mission_result.json` (`failure`), e.g. `map_initialization_timeout`, `route_switch_timeout`, `route_timeout`, `px4_failsafe`.

**GNSS fallback.** The same path is the fallback from ROUTE to GNSS (`failure` = `gnss_fallback:<trigger>`, details in `ekf2_source_switches.gnss_fallback`):
- a PX4 failsafe, including a geofence breach: the supervisor sets `GF_MAX_HOR_DIST` (farthest route point from the launch + 100 m) and `GF_MAX_VER_DIST` (hold height + 60 m) before arming (`geofence` in `configs/sim/px4.json`; `GF_ACTION 2` hold);
- `--ev-watchdog-s S` (off by default): the newest estimator output is older than S seconds;
- `--gnss-fallback-at-route-s S` (tests): S seconds into ROUTE.
`geovins/fly.py` passes both options and scores the fallback (`gnss_fallback`: time until EKF2 fuses GNSS, PX4's position and height resets, the estimate error when it started, the vehicle's movement until the landing command).

## Route estimator contract

The launcher starts the estimator first, as `EXE RUN_DIR`, with the flight's `ROS_DOMAIN_ID` and `GZ_PARTITION` and with `REGAIN_ESTIMATOR_READY=RUN_DIR/estimator_ready.json`. The simulator starts only after the estimator has written that file (default limit 180 s). When the mission ends the estimator receives SIGINT and has 70 s to finish its outputs; afterwards it is killed. `sim/launch/stub_estimator.py` is a minimal estimator that does nothing.

Inputs available to the estimator:

| Source | Content |
|---|---|
| `RUN_DIR/mission/environment_resolution.json` | environment, map origin (WGS-84), launch and spawn position (map ENU), initial yaw |
| `RUN_DIR/mission/flight.json` | mode, route, GNSS seed, hold height, camera profile, limits |
| `RUN_DIR/gz_models/camera_profile.json` | camera intrinsics (pinhole, zero distortion) |
| `/nav/camera/image`, `/nav/camera/camera_info` | camera, 1280×720 at 30 Hz, simulation time stamps |
| `/nav/imu` | body IMU (frame `base_link`) |
| `/regain/mission/events` | mission events (JSON strings; QoS reliable, transient local, depth 256) |
| `/regain/mission/known_start` | EKF2 hold-start point, published once (JSON; transient local, depth 1) |

A closed-loop flight mirrors the real drone: the estimator's computer owns one MAVLink link to PX4 and runs the mission supervisor (`sim/mission/px4_supervisor.py`) beside the estimator, in one process (`geovins/board_flight.py`; details in `docs/mavlink.md`). The launcher opens a PX4 External Vision MAVLink instance towards it (`estimator_ready.json` → `px4_mavlink`). Only the camera frames come from the desktop. The supervisor switches EKF2 to external vision once the estimator reports an initialized, ready and accepted estimate whose newest state is at most 150 ms old, PX4 echoes the new EKF2 parameters (`PARAM_VALUE`) and PX4's `LOCAL_POSITION_NED` stays within 1 m of the newest external vision sent for 1 s. The hold ends with `map_initialization_timeout` if this does not happen within the initialization budget. Recording flights run the same supervisor on the desktop (`px4_supervisor.py`, PX4's GCS link UDP 18570).

`/nav/ground_truth` exists only for scoring and the GNSS model and must not be used by an estimator.

The known-start message is the EKF2 global position and heading at the hold start converted to map ENU: `position_enu_m`, `yaw_enu_rad`, `timestamp_sample_us`, `takeoff_complete_timestamp_us` (hold start), `latitude_deg`, `longitude_deg`, `altitude_amsl_m`, `heading_ned_rad`, `gnss_fused`, `gnss_seed`, `policy` (`target_altitude_known_start`), `truth_derived` (always false). Its height is PX4's climb since the launch: map up = launch pad height + (PX4 altitude − PX4 altitude on the pad) (`height_source` `px4_climb_from_launch`), because PX4's absolute altitude follows its barometer height reference. `px4_map_origin_altitude_m` (PX4 pad altitude − pad map height) is the map origin's altitude in PX4's frame; the board hosts send external-vision down as −(map up + this value), so the height they send matches PX4.

### Sensor recorders

A sensor recorder is started as `EXE RUN_DIR SCORE_DIR` together with the simulator and stopped with SIGINT. `sim/launch/record_truth.py` writes `SCORE_DIR/ground_truth.csv` (simulator pose of the body in map ENU at 30 Hz) and `SCORE_DIR/landed.csv` (PX4 land detector). The scoring folder must be disjoint from the run folder.

### Recording with a live release event

`--hold-release FILE` (recording only) holds on GNSS until `FILE` contains a JSON object with `swap_event_us`, the simulation time at which a live estimator running beside the flight would have handed over to map-aided navigation. ROUTE then starts 0.84 s after that moment (or at once if the event arrives later), and the hold is limited to 90 s. The schedule is written to `RUN_DIR/mission/route_schedule.json`.

## Outputs

`RUN_DIR` (visible to the estimator):

| File | Content |
|---|---|
| `mission/flight.json` | flight settings |
| `mission/environment_resolution.json`, `route.snapshot.json`, `profile.snapshot.json` | resolved environment and the route and profile that flew |
| `mission/native_mission.json` | uploaded PX4 mission (items, horizontal reference, altitude reference) |
| `mission/native_mission_events.csv` | every supervisor event (phases, commands, parameter confirmations, EKF2 resets, waypoint arrivals) as flattened JSON records (`regain_sim.record_io.read_records`) |
| `mission/native_progress.csv` | PX4 MAVLink mission, command and parameter messages |
| `mission/hold_start_ekf2.json`, `mission/route_start_ekf2.json` | EKF2 start points |
| `mission/mission_result.json` | outcome: `passed`, `failure`, `final_state`, waypoints, route start/end (simulation s), EKF2 source switches |
| `mission/takeoff_pad.json`, `takeoff_pad_scene.txt` | launch box (Korean environments) and its presence in Gazebo |
| `logs/*.log` | one log per process |
| `launch_result.json` | launcher exit status and every process's return code |

`SCORE_DIR` (never an estimator input): `gnss_bias.jsonl` (bias, truth and transmitted fix of every GNSS sample), `gnss_bridge_events.jsonl` (phase changes, PX4's decoded fixes, EKF2 source flags) and the recorders' files.

## GNSS model

`sim/gnss/gnss_bridge.py` adds a stationary first-order Gauss–Markov bias to the simulator position in each map axis and sends the result to PX4 as MAVLink HIL_GPS at 10 Hz: σ = 1.7, 1.7, 2.2 m (east, north, up) and τ = 60 s, following the u-blox NEO-M8 receiver of the real S500. PX4 receives `eph` 1.0 m and `epv` 1.2 m. The process is seeded per route (`gnss_seed`), so every repetition and method on a route sees the same GNSS errors. Parameters are in `configs/sim/gnss.json`.

## Routes

`configs/sim/routes.json` lists every route with its data ID (the key), thesis name, GNSS seed and hold height. Constant routes fly at 10 m/s and a constant height; the six varying routes replace ROUTE with a frozen profile of up to 15 m/s and terrain-following heights while keeping the launch, takeoff and hold of their base route.

## Smoke test

```bash
PX4_ROOT=... scripts/smoke/sim.sh                           # KHU R1, recording mode, ROUTE cut after 90 s
```

It flies takeoff, hold, mission start, 90 s of ROUTE and landing with the stub estimator, checks phases, mission progress, GNSS and ground-truth records, and reports any simulator process that is still alive.
