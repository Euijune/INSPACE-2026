# Development conventions

This repository is the single code base for the REGAIN thesis experiments: REGAIN and the GeoVINS† comparison system, run three ways (open-loop replay of simulation recordings, Jetson Xavier NX closed-loop flights in Gazebo, and replay of AerialVL real-flight records).

## Layout and ownership

| Path | Contents |
|---|---|
| `native/openvins_objects.sh` | Compiles the OpenVINS units both filters link against |
| `native/regain_filter/` | REGAIN filter (C++), `build.sh OPENVINS_SOURCE` → `build/<arch>/bin/native_regain` |
| `native/geovins_filter/` | GeoVINS† filter with the REGAIN map-point hook → `build/<arch>/bin/native_geovins` |
| `native/joint_init/` | Joint-initialization solver → `build/<arch>/bin/joint_init` |
| `regain/` | Shared Python package (matching, joint initialization and catch-up, filter session, maps and surfaces, configuration, paths) |
| `drivers/openloop/` | Record a route in Gazebo; replay a recording with one method |
| `drivers/td/` | Replay an AerialVL TD record |
| `geovins/` | GeoVINS† closed loop: desktop relay, board process (estimator host, matchers, mission supervisor, MAVLink link), wire format, scoring |
| `sim/` | ROS 2 packages, PX4 patch, airframe and worlds, Gazebo plugins, GNSS error model, SITL launcher, mission supervisor |
| `configs/` | Versioned settings (observation noise, gates, cameras, routes, matcher settings) |
| `scripts/` | Build, data linking, board deployment, smoke tests |
| `third_party/` | Pinned versions and local patches of external sources |
| `docs/` | User documentation |

Build outputs go to `build/` and run outputs to `$REGAIN_RUNS`; both are outside version control.

## Paths and data

- No absolute paths in code. Use `regain/paths.py`:
  - `REGAIN_ROOT`: repository root (default: derived from the package location).
  - `REGAIN_DATA`: data root (default `/data/regain_dataset`, on the desktop and on the board).
  - `REGAIN_RUNS`: run output root (default `~/regain_runs`).
  - `REGAIN_BOARD`: ssh target of the Xavier (default `xavier`), `REGAIN_BOARD_ROOT` (default `~/REGAIN` on the board).
  - `REGAIN_BOARD_PYTHON` / `REGAIN_BOARD_TORCH_PYTHON`: Python interpreters on the board.
- Data layout under `$REGAIN_DATA` (subfolders are added by area as needed): `maps/`, `environments/`, `cameras/`, `weights/`, `routes/`, `recordings/`, `aerialvl/`.
- Data is never copied into the repository. The code reads the REGAIN dataset at `$REGAIN_DATA` (default `/data/regain_dataset`, on the desktop and on the board). `scripts/board/sync_data.sh` copies the part the board reads (array-backed maps, weights, GeoVINS tiles) from the desktop.
- The REGAIN dataset is shared with the thesis code and is never changed from here. Data that only INSPACE uses lives in `$INSPACE_DATA` (default `data/` in the repository root, not in git; on the desktop a link to `/data2/inspace-2026-data`, on the board a folder that `deploy.sh` leaves alone). Surface descriptions name such files `inspace:<path>`. `scripts/data/inspace_maps.py` builds them and `scripts/board/sync_inspace_data.sh` copies their array form to the board.
- Map surfaces: the four UAVScenes regions (AMtown, AMvalley, HKairport, HKisland) use the 0.1 m DSM rendered from the UAVScenes LiDAR mesh, the surface the Gazebo camera sees (`$INSPACE_DATA/maps/<region>/dsm_010m.tif`). For AMtown this replaces the 0.5 m collision DEM of the dataset (`maps/amtown/dsm.tif`), which the thesis runs keep; for the other three regions the file is the same as the dataset's. KHU, Jeju and Yeongdeungpo use the dataset's DSM.

## Code

- Everything under `regain/` and the board-side parts of `geovins/` runs on the board under Python 3.6. Keep it 3.6-compatible: no `dataclasses`, no `from __future__ import annotations`, no walrus operator, no `f"{x=}"`, no positional-only parameters, no `list[int]`-style generics.
- Desktop/server-only scripts may use Python 3.10.
- Modules are named by what they do, not by hypothesis IDs (no `h74_`, `c65b`, `r2`, `H80` in new names). Keep a provenance table instead (below).
- Choose one working version per component: the latest version that supports every configuration the thesis reports. Exact byte equality with flown code is not required; intended behaviour is.
- Leave out campaign tooling (Slurm dispatch, resume, re-fly, publishing, audits, aggregation across campaigns), `.before-*` copies, and debugging dumps that the methods do not need.
- Every entry point has `argparse` with `--help` and writes its outputs under a run directory it is given.
- Comments and documentation are in English.

## Provenance

Each area writes `docs/provenance/<area>.md`: one row per module, `new path | origin path | what changed`. This is for maintainers; user-facing docs must not contain flight IDs, run-folder names or mission tags.

## Shared resources

- Never modify, move or delete anything outside this repository: not the old workspace folders, not `/data`, `/data2`, and not the existing board folders. New board files go only under `~/REGAIN` on the board. Reading old locations is fine.
- Gazebo/PX4 on the desktop: one instance at a time. Wrap runs in `flock /tmp/regain-gazebo.lock`.
- Xavier: wrap builds and runs in `flock ~/REGAIN/.board.lock` on the board. Board Python environments currently live under `~/h56_geovins_msckf/runtime` (`env36`, `sp_lg_py36`); set `OPENBLAS_CORETYPE=ARMV8`. No sudo is available.
- Do not `git commit`.
