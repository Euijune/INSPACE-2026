# GeoVINS† comparison system

GeoVINS† is our implementation of GeoVINS V3: an MSCKF visual-inertial filter (OpenVINS) whose map observations are 3D map points. Every tracking keyframe is matched to the reference orthophoto with SuperPoint + LightGlue, the matches are lifted with the DSM, and an EPnP RANSAC accepts the pose. The accepted map inliers become map-point observations of the filter: a map point that is already a landmark gets a bearing and an absolute-position measurement (σ = 1, 1, 2 m), a new one is registered by delayed initialization from at least three keyframe observations. Both tests are χ² 95 % gates. The camera is the C270 model (1280 × 720) and the joint initialization during the GNSS hold follows the REGAIN thesis setting (patch registration, SuperPoint + LightGlue fallback, 3 to 5 keyframes solved with the IMU).

The thesis reports the first three configurations (`configs/geovins/configurations.json`); INSPACE-2026 adds the ALIKED tracking variant, which only swaps the tracking matcher of the reprojection path (seed requests and joint initialization are unchanged; when the reprojection fails a keyframe falls back to SuperPoint on the camera image):

| Configuration | Thesis name | Tracking map input | PnP thresholds | Filter |
|---|---|---|---|---|
| `geovins` | GeoVINS† | nearest map tile, rotated to the estimated heading | 3 px RANSAC, 2 px median (per 1024 px of width) | GeoVINS V3 |
| `reprojection` | GeoVINS† + reprojection | camera image reprojected on a 0.5 m ground grid with the VIO pose and the DSM, next to the map window of the same grid (+15 m on every side) | 1.0 m RANSAC, 2/3 m median ground distance, converted with the height above ground, never below the pixel thresholds | GeoVINS V3 |
| `reprojection_regain` | GeoVINS† + reprojection + REGAIN | as above | as above | GeoVINS V3 with the REGAIN map-packet inflation |
| `reprojection_regain_aliked` | GeoVINS† + reprojection + REGAIN (ALIKED) | as above, matched with ALIKED-N16 + LightGlue (grid image and map window at twice their resolution, at most 1,024 and 2,048 keypoints; keyframe links with the ALIKED LightGlue) | as above | as above |

**REGAIN on map points.** One map packet is the map-point observation set of one tracking response (plus the delayed registrations that its keyframe links finished). When a packet had at least one registration or absolute-position test and every test was rejected, the filter adds q B Bᵀ to the covariance, where B moves the east/north position of the IMU, every clone and every global landmark together (the shared horizontal translation). q follows the REGAIN scale rule with the 5 m horizontal cap: b = max(1, min(2, 25 m² / λmax(P_EN))), q = (b − 1) tr(P_EN) / 2. Relative positions keep their covariance. The native filter applies it when `GEOVINS_REGAIN_INFLATION=1`; without the variable it is off.

## Components

| Path | Role |
|---|---|
| `native/geovins_filter/` | GeoVINS† native filter with the REGAIN map-packet hook (`build.sh` → `build/<arch>/bin/native_geovins`) |
| `geovins/matcher.py` | Matcher process: tracking (nearest tile or reprojection) and seed (patch, then SuperPoint + LightGlue crop) |
| `geovins/estimator.py` | Filter host (`regain.filter.estimator`) with the GeoVINS request policy: seed requests at the known start and turned to its EKF2 heading, no map retrieval |
| `geovins/host.py` | Camera/IMU events, one map request at a time, external-vision output |
| `geovins/board_flight.py`, `geovins/board/run_flight.sh` | Board side of a closed-loop flight |
| `geovins/relay.py` | Desktop route estimator (simulator hook, `docs/simulation.md`): board start, camera frames to the board, board outputs back |
| `geovins/link.py` | Wire format of the desktop–board control and image connections |
| `geovins/fly.py` | One closed-loop flight and its score |
| `geovins/replay.py` | Filter replay of a recorded flight with identical inputs, inflation off and/or on |
| `geovins/score.py` | Flight and replay scoring (evaluation only) |
| `geovins/deploy.sh`, `geovins/board/setup.sh` | Board copy and native build (board data: `scripts/board/sync_data.sh`) |
| `configs/geovins/` | Configurations, filter/matcher settings, link settings |

The wire format between desktop and board is `geovins/link.py`. The surfaces of the maps (map v3) and the routes are those of REGAIN (`configs/regain/`).

## Setup

Desktop:

```bash
native/geovins_filter/build.sh ~/workspace/open_vins     # build/x86_64/bin/native_geovins
native/joint_init/build.sh CERES_PREFIX                   # build/x86_64/bin/joint_init (if not built yet)
```

The dataset holds the tile geometry of every route (`geovins/tiles/<route>`: `manifest.json` and `db.npz` of the map v3 C270 tile database; used by the `geovins` configuration) and the recorded closed-loop flights of the three configurations (`geovins/flights/<configuration>/<route>-<round>-<attempt>`, inputs of the filter replay).

Board (Jetson Xavier NX, JetPack 4.6), from the desktop:

```bash
REGAIN_BOARD=<ssh target> geovins/deploy.sh
```

It copies `regain/`, `geovins/`, `native/` and `configs/` to `$REGAIN_BOARD_ROOT` (default `~/REGAIN`), copies the tile geometries to `build/data/geovins/tiles` there, links the board's map v3 arrays and SuperPoint/LightGlue weights into `~/regain_dataset` (`geovins/board/data_links.tsv`) and builds `native_geovins` under `~/REGAIN/.board.lock` with the runtime prefix (Boost 1.65): `REGAIN_EXTRA_CXXFLAGS=-I<prefix>/include REGAIN_EXTRA_LDLIBS="-L<prefix>/lib/aarch64-linux-gnu -l:libboost_system.so.1.65.1"`. `joint_init` must be built on the board as well (`native/joint_init/build.sh` with the runtime Ceres). The board Python is `env36` of `~/h56_geovins_msckf/runtime` (`REGAIN_BOARD_PYTHON`; PyTorch 1.10 with CUDA).

## Closed-loop flight

```bash
source sim/launch/env.sh
export PX4_ROOT=... PX4_BUILD=... REGAIN_BOARD=<ssh target> REGAIN_BOARD_ROOT=~/INSPACE-2026
python3 geovins/fly.py --route KHU_R1 --configuration reprojection_regain --out $REGAIN_RUNS/geovins/KHU_R1_reprojection_regain
```

The flight follows the simulator procedure (GNSS takeoff and hold, handover to external vision, ROUTE without GNSS, GNSS landing). The relay starts the board host, which loads the matchers (about 15 s) and waits for the desktop. During the hold the seed requests are matched at the known start (EKF2 position and heading at the hold start); five seconds after the first accepted seed, 3 to 5 keyframes are solved jointly and the initialized filter replaces the bootstrap filter. From then on every new filter state is sent to PX4 when it is at most 250 ms old (`output_max_age_ms`); ROUTE starts once a fresh output reports the initialized filter and PX4 follows the external vision. When the waypoints end, or on a GNSS fallback, the estimator stops and the board sends no more `ODOMETRY` (EKF2 is back on GNSS only at that moment).

The board process owns the MAVLink link to PX4 (`docs/mavlink.md`): the estimator IMU is PX4's `HIGHRES_IMU` (250 Hz, body FRD turned to FLU, EKF2's accelerometer and gyro biases added back from `SCALED_IMU`), the external vision goes to PX4 as `ODOMETRY`, and the mission supervisor runs in the same process. The desktop sends only the camera frames. The board's image reader only keeps the newest JPEG (a reader that decoded all 30 frames per second fell behind on the Xavier, and the frames then queued in the socket buffers for 200–500 ms). The main thread decodes the frame it takes in grayscale for the visual-inertial front end (8 ms on the Xavier) and decodes it in color only for the frames sent to map matching, on the request thread (18 ms; `bench/jpeg_decode_2026-12-24`); the grayscale image equals the color decode turned to gray to within rounding. Board outputs add `mission/` (the supervisor's records, also copied to `RUN_DIR/mission/`), `imu.csv` (IMU fed to the filter with the restored biases), `ev.csv` (each `ODOMETRY` with PX4's time at sending) and `px4_link` in `summary.json` (IMU rate and gaps, TIMESYNC, MAVLink packet loss). `geovins/score.py` adds the EKF2 resets and source flags from PX4's flight log (pyulog), the IMU check against the Gazebo IMU (`scoring/gazebo_imu.csv`) and the external-vision age at sending.

| Option | Meaning |
|---|---|
| `--route` | route key of `configs/sim/routes.json` |
| `--configuration` | `geovins`, `reprojection`, `reprojection_regain` |
| `--board`, `--board-root` | ssh target and repository copy on the board (default `$REGAIN_BOARD`, `$REGAIN_BOARD_ROOT`) |
| `--route-cutoff-s` | end ROUTE after this many simulation seconds and land (tests) |
| `--score-only` | score an existing flight folder again |

Outputs: `runtime/` (simulator run folder with `geovins/` from the relay: `flight.json`, `ev.csv` of every published output, `link.json`; and `board/` from the Xavier: `platform.txt`, `flight.log`, `run/` with `requests.csv`, `results.csv`, `estimates.csv`, `events.csv`, `images.csv`, `seed_matches.jsonl`, `reprojection.jsonl`, `filter/` with every filter session and joint-initialization attempt, `summary.json`), `scoring/` (simulator truth) and `score.json`:

| `score.json` | Meaning |
|---|---|
| `passed`, `final_state`, `failure`, `waypoints` | mission outcome |
| `initialization_time_s` | hold start to the geographic initialization (simulation s) |
| `hold_to_route_s`, `route_duration_s` | hold start to ROUTE, ROUTE length; external vision is EKF2's only horizontal source during ROUTE |
| `route_tracking` | ROUTE tracking requests and their PnP acceptance |
| `route_map_packets` | map-point packets of ROUTE: registration and absolute-position tests accepted/rejected, packets with all tests rejected, inflations, the longest run of all-rejected packets |
| `route_position` | 2D/3D RMSE of the sent estimates against the simulator truth over ROUTE |
| `processes` | launcher process exits, board exit and board processes left after the flight |

The board writes the map-packet trace (`regain_map_packets.csv`) in every configuration; only `reprojection_regain` inflates.

## Filter replay with identical inputs

Every filter session of a flight logs its input (`native_input.log`, `native_argv.json`). `geovins/replay.py` feeds the input of the geographically initialized session of a recorded flight to `native_geovins` again, with the inflation off and on. The map packets are those the flight produced, so the comparison isolates the inflation (open loop).

```bash
python3 geovins/replay.py RUN/runtime/board/run OUT --inflation both \
    --truth RUN/scoring/ground_truth.csv --window-s ROUTE_START_S ROUTE_END_S
```

`OUT/off` and `OUT/on` hold the filter states, replies, map-packet trace and `summary.json` (registrations and absolute positions accepted/rejected, all-rejected packets, inflations, longest all-rejected run, 2D/3D RMSE); `OUT/comparison.json` holds both. Recorded flights are linked under `$REGAIN_DATA/geovins/flights/`.

## IMU-input replay

`geovins/replay_imu.py RUN OUT` replays the geographically initialized filter session of a closed-loop flight with only its IMU lines swapped (variants `board`, `board_shift`, `gazebo_same`, `gazebo_full`, `gazebo_smoothed`, `board_offset`, `mix_gyro_gazebo`, `mix_accel_gazebo`; the Gazebo IMU is a scoring record, used here only to diagnose the IMU path). It is how the EKF2 gyro bias left in `HIGHRES_IMU` was found (`docs/mavlink.md`).

## Smoke test

```bash
scripts/smoke/geovins.sh            # native build check, inflation off/on replay of a recorded flight
scripts/smoke/geovins.sh --flight   # additionally a KHU R1 closed-loop flight cut after 120 s of ROUTE (needs the simulator and the board)
```

## Notes

- The thesis flights ran with the board's desktop GUI off (`systemctl isolate multi-user.target`, which needs sudo on the board). `run_flight.sh` records the GUI state in `platform.txt`; it does not change it.
- The board reads the map arrays, weights and tiles from `/data/regain_dataset` on the board, copied by `scripts/board/sync_data.sh`.
- `REGAIN_BOARD` may be an ssh host alias; the relay resolves the board's address for the TCP link with `ssh -G`.
- Board outputs stay under `<board root>/runs/geovins/<flight>`; the relay copies them to `runtime/board/` after every flight.
