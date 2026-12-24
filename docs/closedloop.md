# Closed-loop flights on the Jetson Xavier NX

> **Not yet ported to MAVLink.** This 2D-rigid REGAIN closed loop still forwards the Gazebo IMU over the desktop link and publishes the external vision to PX4 over uXRCE-DDS, which the launcher no longer starts (MAVLink only since 2026-12-24). Port it like `geovins/board_flight.py` (board process owns the PX4 link and runs `sim/mission/px4_supervisor.py`) before flying it again; GeoVINS† (`docs/geovins.md`) is the InSpace default.

A closed-loop flight puts the REGAIN estimator on the Jetson Xavier NX of the real S500 and lets PX4 fly a simulated route on its output. The desktop runs Gazebo and PX4 SITL (`docs/simulation.md`); the board runs the estimator, the native filter and the matchers. The two are joined by a wired Ethernet link: the desktop streams the camera as C270-style JPEG frames and every IMU sample to the board, and the board returns its external-vision estimate, which the desktop publishes to PX4. During ROUTE EKF2 has no GNSS, so the vehicle navigates on the board's estimate alone.

## Flight procedure

| Phase | Desktop | Board |
|---|---|---|
| start | The relay writes the board flight settings, starts the board host over ssh and waits until its matchers are loaded (about 20 s) | The host loads the reference map and the matchers and runs each CUDA model once on synthetic images |
| WARMUP, TAKEOFF | IMU, camera frames and mission events are streamed | A bootstrap filter session starts after two stationary IMU seconds on the pad at the launch point |
| ROUTE_AUX_WARMUP (GNSS hold) | The known start (EKF2 position and heading at the hold start) is forwarded | Keyframes go to the seed matcher (patch registration, then SuperPoint + LightGlue); five seconds after the first accepted keyframe, 3 to 5 keyframes are solved jointly with the IMU; a new session catches up on the buffered data and replaces the bootstrap session (filter exchange); the native filter switches to the comparison method |
| ROUTE_HANDOVER | The first board estimate is published; once the health message reports an initialized, fresh, accepted estimate, the supervisor switches EKF2 from GNSS to external vision | Keyframes go to the ALIKED + LightGlue tracking matcher; each response is one measurement packet; a packet whose candidates are all rejected inflates the covariance according to the method |
| ROUTE | Every board estimate goes to `/fmu/in/vehicle_visual_odometry` | as above |
| LAND_EV_WARMUP | Estimates continue while EKF2 fuses GNSS again | as above |
| LAND_HANDOVER, LAND | Camera and estimates stop; PX4 lands on GNSS | The filter stops |
| end (SIGINT from the launcher) | The relay ends the flight, waits for the board host, copies its outputs and checks for leftover board processes | The host closes its sessions and matcher process and writes its summary |

Joint initialization may start and commit only during the hold, at most 90 s after the hold start; otherwise the supervisor aborts with `map_initialization_timeout` and lands on GNSS. The estimate sent to PX4 is the IMU state of the latest processed camera frame in NED, with the diagonal of the native covariance. North and east are measured from the launch point (the EKF2 origin); down is minus the altitude above mean sea level (map up plus the map origin altitude, `map_origin_altitude_m` in the board flight settings), so the stock PX4 EKF2 keeps its altitude when external vision becomes its height reference; an estimate older than 250 ms when it is ready is not sent. The health message is ready while the newest published estimate is at most 150 ms old.

## Components

| Path | Runs on | Role |
|---|---|---|
| `drivers/closedloop/fly.py` | desktop | Fly one route (`sim/launch/launch_route.py --mode closed-loop`) and score it |
| `drivers/closedloop/relay.py` | desktop | Route estimator hook: starts the board host, streams sensors, publishes estimates and health |
| `drivers/closedloop/link.py` | both | Wire format of the control and image connections |
| `drivers/closedloop/replay_link.py` | desktop | Board check without the simulator: replays a recording to the board host over the same link in real time |
| `drivers/closedloop/board/run_host.sh` | board | Runs the host under the board lock in its own session with a wall-clock limit and stops any leftover process |
| `drivers/closedloop/board/host.py` | board | The flight host: link threads, sensor loop, `regain.host.Host`, external-vision output |
| `drivers/closedloop/board/matcher.py` | board | Matcher process (reference map, ALIKED + LightGlue, patch and SuperPoint + LightGlue) and its client |
| `drivers/closedloop/board/check.py` | board | Installation check, optionally with one seed and one tracking request on a frame |
| `configs/closedloop/flight.json` | both | Default method and link settings (ports, time limits, output age, stop phases) |
| `scripts/board/` | desktop/board | `deploy.sh`, `sync_data.sh`, `build.sh`, `env.sh` (see `docs/xavier_setup.md`) |

The estimator itself is the shared package (`regain/`): `regain.host.Host` in real time with the matchers in their own process, `regain.filter.estimator.Estimator` and the native filter `native_regain`. Settings come from `configs/regain/` (observation noise, filter, joint initialization, matchers) and `configs/regain/c270_camera.json` (camera-IMU extrinsics, IMU noise, C270 JPEG tables); the camera intrinsics are those of the flight's camera profile and are checked against `/nav/camera/camera_info`.

## Running

Set up the board once (`docs/xavier_setup.md`) and the simulator (`docs/simulation.md`). Then, in a shell on the desktop:

```bash
source sim/launch/env.sh
export PX4_ROOT=... PX4_BUILD=... XRCE_AGENT=...      # as for any simulation flight
export REGAIN_BOARD=xavier                             # ssh target or ~/.ssh/config alias of the board
scripts/board/deploy.sh                                # after every code change
python3 drivers/closedloop/fly.py --route KHU_R1 --method REGAIN
```

| Option | Meaning |
|---|---|
| `--route` | Route key in `configs/sim/routes.json` (the map region follows from its route ID) |
| `--method` | `REGAIN`, `none`, `FUT`, `capped_FUT`, `independent`, `no_landmarks`, `vertical` |
| `--out` | New flight folder (default `$REGAIN_RUNS/closedloop/<route>/<method>-<time>`) |
| `--route-cutoff-s` | End ROUTE after this many simulation seconds and land (tests) |
| `--timeout-s` | Wall-clock limit of the flight (default 3,000 s) |
| `--score FLIGHT` | Score an existing flight folder |

`relay.py` can also be given to `launch_route.py --route-estimator` directly; it then takes its method from `REGAIN_CLOSEDLOOP_METHOD` (default: `configs/closedloop/flight.json`). Board access: `REGAIN_BOARD`, `REGAIN_BOARD_SSH_OPTIONS` (extra ssh options such as `-o HostKeyAlias=NAME -i KEY`), `REGAIN_BOARD_ROOT` (default `~/REGAIN`). One flight runs at a time: the launcher holds the desktop Gazebo lock and the board host the board lock (`~/REGAIN/.board.lock`, 30 s wait).

Without the simulator, `drivers/closedloop/replay_link.py --recording $REGAIN_DATA/recordings/KHU_R1 --out DIR --route-seconds 40` replays a recording to the board host over the flight link in real time and reports the initialization, packet outcomes, timing and the 2D error of the board outputs (open loop).

## Outputs

`OUT/runtime/` is the launcher's run folder (`docs/simulation.md`); the estimator's files are in `OUT/runtime/estimator/`:

| File | Contents |
|---|---|
| `board_flight.json` | Settings sent to the board: route, method, flight height, calibration, launch point, link settings |
| `board_ready.json` | Board address and the matcher load time |
| `board_host.log` | Board host output |
| `ev.csv` | Every board estimate: sample time, board and desktop receipt times, NED position, whether it was published |
| `camera.csv` | Every frame sent to the board with its JPEG size and encoding time |
| `relay_summary.json` | Counts, end-to-end latency, board exit status, board processes after the flight |
| `board/host/` | Board outputs: `timing.jsonl` (every map request and response with the native replies, packets, catch-up, initialization, phases), `frames.csv`, `ev.csv`, `seed_matches.jsonl`, `filter/` (sessions and joint-initialization attempts), `summary.json` |
| `board/exit_status`, `board/leftover.txt` | Board host exit status and any process of its session left after it ended |

`OUT/score.json` (written by `fly.py`, from the simulator truth after the flight):

| Field | Meaning |
|---|---|
| `initialization` | Joint initialization completed, time from the hold start, attempts |
| `handover` | Simulation time at which EKF2 fused external vision without GNSS |
| `outcomes` | Tracking packets by decision (`accepted`, `all_rejected`, `empty`, `untestable`), inflations, seed and catch-up responses |
| `route_error` | Published estimates over ROUTE against the truth at their sample times: 2D and 3D RMSE, maximum and final 2D error, longest gap between estimates |
| `end_to_end_latency_ms` | Camera capture to publication on the desktop (simulation time) |
| `processes` | Launcher process return codes, board host exit status and leftovers |

## Smoke test

```bash
PX4_ROOT=... PX4_BUILD=... XRCE_AGENT=... REGAIN_BOARD=xavier scripts/smoke/closedloop.sh   # KHU R1, REGAIN
```

It deploys the repository, runs `board/check.py` on the board, flies the whole route, prints the score and checks that no simulator or board flight process is left (`--route`, `--method`, `--cutoff S`, `--no-deploy`).
