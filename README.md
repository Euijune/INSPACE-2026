# REGAIN

Code for the master's thesis on **REGAIN (Rejection-Triggered Global Translation Inflation)** for map-aided visual–inertial navigation of a UAV without GNSS.

When every geographic (map) measurement from a matching request is rejected by the gate, a Kalman filter that is already wrong in global position keeps rejecting the measurements that would correct it. REGAIN responds to such a rejection by inflating the covariance along the horizontal translation shared by the current pose, the stored keyframe poses and the landmarks. Relative geometry is preserved, global position uncertainty grows, and the next correct measurement can pass the gate again.

The repository contains two filters and three ways to run them:

| | REGAIN system | GeoVINS† (comparison) |
|---|---|---|
| Geographic measurement | 2D rigid registration (east, north, yaw) of ALIKED-N16 + LightGlue matches | 3D map-point registration and PnP position (SuperPoint + LightGlue) |
| Filter | `native/regain_filter` (OpenVINS MSCKF) | `native/geovins_filter` (OpenVINS MSCKF), REGAIN as an optional map-point hook |
| Open-loop replay of simulation recordings | `drivers/openloop/` | `geovins/replay.py` |
| Real-flight replay (AerialVL TD_02/06/07) | `drivers/td/` | — |
| Closed-loop flight, estimator on a Jetson Xavier NX | `drivers/closedloop/` | `geovins/fly.py` |

The same C++ source builds for the x86 replay machine and for the Xavier (aarch64); the experiment branches differ only in the driver that feeds the filter.

## Layout

```
native/       C++ filters and the joint-initialization solver (build.sh per component)
regain/       Python package shared by every driver (matching, joint initialization and catch-up,
              filter session, maps and surfaces, scoring); Python 3.6 compatible for the board
drivers/      openloop/ (record, replay), td/ (AerialVL replay), closedloop/ (desktop relay, board host)
geovins/      GeoVINS† host, matcher process, seeds, reprojection, relay and replay
sim/          Gazebo + PX4 SITL: ROS 2 package, launcher with an estimator hook, mission supervisor,
              GNSS bridge and error model, airframes, worlds, camera mount plugin
configs/      observation noise, gates, cameras, routes, filter and flight settings
scripts/      builds, data linking, board deployment, smoke tests
third_party/  pinned versions and local patches (PX4, OpenVINS)
docs/         per-area documentation
```

## Requirements

- **Desktop / replay machine:** Ubuntu 22.04, ROS 2 Humble, Gazebo Harmonic, PX4 v1.17.0 with `third_party/px4/px4.patch`, Micro-XRCE-DDS-Agent v3.0.1, OpenVINS (commit in `third_party/VERSIONS.md`), Eigen, OpenCV 4, Ceres 2.0, a CUDA GPU, and a Python 3.10 environment with PyTorch, kornia, OpenCV, SciPy and rasterio (`$REGAIN_PYTHON`).
- **Board:** Jetson Xavier NX with JetPack 4.6 (CUDA 10.2), Python 3.6 with PyTorch 1.10; see `docs/xavier_setup.md`.
- **Data** (not in this repository): reference maps (orthophoto and DSM per region), Gazebo environments and routes, C270 camera profiles, matcher weights, recordings, AerialVL records. They are in the REGAIN dataset at `REGAIN_DATA` (default `/data/regain_dataset`, on the desktop and on the board; the board runtime is `/data/regain_runtime`).

Environment variables: `REGAIN_DATA`, `REGAIN_RUNS` (outputs, default `~/regain_runs`), `REGAIN_PYTHON`, `REGAIN_BOARD` (ssh target or `~/.ssh/config` alias of the board, default `xavier`), `REGAIN_BOARD_ROOT` (default `~/REGAIN`), `PX4_ROOT`.

## Build

```bash
native/regain_filter/build.sh  /path/to/open_vins     # build/<arch>/bin/native_regain
native/geovins_filter/build.sh /path/to/open_vins     # build/<arch>/bin/native_geovins
native/joint_init/build.sh     /path/to/ceres_prefix  # build/<arch>/bin/joint_init
scripts/build_sim.sh                                  # ROS 2 package and Gazebo plugin into build/
third_party/px4/setup_px4.sh   /path/to/PX4-Autopilot # PX4 v1.17.0 + patch (or point PX4_ROOT at an existing build)
```

Board: `scripts/board/deploy.sh` and `scripts/board/sync_data.sh` (copies the maps, weights and tiles the board reads to `/data/regain_dataset` on the board), then on the board `scripts/board/build.sh` (native filter, joint initialization, ALIKED CUDA operator). GeoVINS† on the board: `geovins/deploy.sh`.

## Run

```bash
# Open loop: record one route in Gazebo, then replay it with one method and delay schedule
drivers/openloop/record.py --route KHU_R1 --out $REGAIN_RUNS/recordings/KHU_R1
drivers/openloop/replay.py --route KHU_R2 --method REGAIN --delay 7411 --score --out $REGAIN_RUNS/openloop/KHU_R2_REGAIN

# AerialVL real-flight record
drivers/td/replay.py --record td07 --method REGAIN --score --out $REGAIN_RUNS/td/td07_REGAIN

# Closed loop with the estimator on the Xavier
drivers/closedloop/fly.py --route KHU_R1 --method REGAIN --out $REGAIN_RUNS/closedloop/KHU_R1_REGAIN

# GeoVINS†: closed loop (geovins | reprojection | reprojection_regain) and offline replay
geovins/fly.py --route KHU_R1 --configuration reprojection_regain --out $REGAIN_RUNS/geovins/KHU_R1
geovins/replay.py RECORD OUT --inflation both
```

Methods: `none`, `independent` (per-position inflation), `fut`, `fut-capped`, `REGAIN`. Smoke tests for each area are in `scripts/smoke/`.

## Documentation

`docs/simulation.md`, `docs/openloop.md`, `docs/td.md`, `docs/closedloop.md`, `docs/xavier_setup.md`, `docs/geovins.md`; native command protocol in `native/regain_filter/src/PROTOCOL.md`; development rules in `docs/CONVENTIONS.md`; where each module came from in `docs/provenance/`.
