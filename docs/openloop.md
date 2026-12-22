# Open-loop replay

An open-loop replay feeds one simulation recording to the REGAIN estimator with one comparison method and one delay schedule. Only the recorded camera frames, the IMU, the mission phase clock and the GNSS-fused EKF2 position and heading at the start of the hold reach the estimator. The simulator's ground truth is read only after the replay, for scoring.

## What happens during a replay

1. **Bootstrap.** After two stationary IMU seconds a filter session starts at the EKF2 position and heading. It runs visual-inertial odometry without map information.
2. **Joint initialization during the hold.** While the vehicle hovers on GNSS (the hold phase), keyframes are registered to the reference map: photometric patch registration first, SuperPoint + LightGlue on a perspective map crop when the patch registration fails. Five seconds after the first registered keyframe, three to five keyframes are solved jointly with the IMU (`native/joint_init`). A new filter session starts from the solution and catches up on the buffered sensor data; tracking requests on saved images may be applied during the catch-up. The new session then replaces the bootstrap session (the filter exchange).
3. **Tracking.** After the exchange the comparison method is selected in the filter and each keyframe goes to the ALIKED-N16 + LightGlue tracking matcher. The camera frame is projected to the ground next to an orthophoto window 15 m larger on every side, and up to three rigid east/north/yaw candidates are fitted. Each response becomes one measurement packet: candidates are tested best first against the gate (NIS ≤ 11.34) and the first accepted one updates the filter.
4. **Inflation.** When every tested candidate of a packet is rejected, the filter inflates the covariance once according to the method: `REGAIN` adds the same east/north covariance to the current position, every clone position and every landmark (the shared global translation), up to a 5 m horizontal 1σ; `none` leaves the covariance unchanged.

The replay runs in logical time: every IMU sample and frame is delivered at its recorded time, and each matching response is applied at the delay its request number has in the delay schedule (`configs/regain/delays/`). The result therefore does not depend on how fast the machine is. The schedules `7411`, `7412` and `7413` were sampled from closed-loop flights; `--prefix-delay` (default `7411`) is used for the requests before the filter exchange and `--delay` for the requests after it.

By default the replay reuses the matching responses recorded with the recording for the requests before the filter exchange, so every method of a route starts tracking from the same initialized state; the replay compares its filter exchange with the recorded one and writes the result to `exchange.json` (`--strict-init` makes a difference an error). `--live-init` matches those requests again.

## Requirements

- `build/<arch>/bin/native_regain` (`native/regain_filter/build.sh OPENVINS_SOURCE`) and `build/<arch>/bin/joint_init` (`native/joint_init/build.sh CERES_PREFIX`, a static Ceres 2.0 with MINIGLOG).
- A Python 3.10 environment with PyTorch (CUDA), torchvision, kornia, OpenCV, SciPy, NumPy and rasterio.
- `$REGAIN_DATA` linked from `scripts/data_links/core.tsv`: the reference maps (`maps/<region>/dop.tif`, `dsm.tif`), the LightGlue sources and weights (`weights/`), and the recordings (`recordings/<route>`).

## Running

```bash
python drivers/openloop/replay.py --route KHU_R5 --method REGAIN --delay 7412 --out $REGAIN_RUNS/KHU_R5/REGAIN_7412 --score
```

| Option | Meaning |
|---|---|
| `--route` | Route name in `configs/regain/routes.json` |
| `--method` | `none`, `REGAIN`, `FUT`, `capped_FUT`, `independent`, `no_landmarks`, `vertical` |
| `--delay`, `--prefix-delay` | Delay schedule after and before the filter exchange (name or file) |
| `--out` | New run directory |
| `--recording` | Recording directory (default `$REGAIN_DATA/recordings/<route>`) |
| `--frames-archive`, `--frames-index` | Read the frames from a tar archive with a byte-offset index |
| `--route-seconds` | Stop the replay this many seconds after ROUTE starts |
| `--live-init`, `--strict-init` | See above |
| `--score` | Score the run against the recording's ground truth afterwards |
| `--device` | Torch device of the matchers (`cuda`, `cuda:1`, `cpu`) |

A full route takes one to three minutes on one RTX 4090.

## Outputs

| File | Contents |
|---|---|
| `run.json` | Route, method, delay schedules, observation settings, joint-initialization and filter settings |
| `timing.jsonl` | Every map request and response with its timing, the candidates, the packet decision and the raw native replies |
| `frames.csv` | Estimated IMU position per processed frame |
| `filter/` | Native sessions: `bootstrap/` and `joint_000/` (solver inputs and outputs, `native_states.csv`) |
| `exchange.json` | Host state at the filter exchange and the comparison with the recorded exchange |
| `initialization.json` | Hold window, attempts and the time the joint initialization completed |
| `score.json` | 2D/3D RMSE, NEES, update gaps, packet outcomes, false rejection and false acceptance rates |
| `intervals.csv`, `candidates.csv` | Update gaps and per-candidate gate decisions with their truth NIS |

## Recording a route

```bash
export PX4_ROOT=... XRCE_AGENT=...                      # simulator setup, see simulation.md
REGAIN_PYTHON=/path/to/torch/python python drivers/openloop/record.py --route KHU_R1 [--route-cutoff-s 60]
```

The vehicle takes off and holds on GNSS. Beside the simulator, REGAIN runs live on the camera and IMU stream (`drivers/openloop/live_exchange.py`, the flight's route estimator) with the same delivery rule, delays and matchers as a replay, and stops at its filter exchange. ROUTE starts 0.84 s after that moment (hold limit 90 s), so the recorded hold is the one a closed-loop flight would have flown. GNSS stays fused in every phase. `drivers/openloop/sensor_recorder.py` writes the camera frames as JPEGs with the quantization tables and 4:2:2 chroma of a real C270 in MJPEG mode, and the IMU; `sim/launch/record_truth.py` writes the ground truth into `scoring/`. After landing the bundle is exported and checked.

| Folder of a recording | Contents |
|---|---|
| `input/` | `bundle.json`, `calibration.json`, `frames.json` + `frames/`, `imu.npy`, `phases.json`, `hold_start_ekf2.json` |
| `exchange/` | the live initialization: `swap.json` (state at the exchange), `common/matching.json` (its matching responses) |
| `scoring/` | `ground_truth.csv` and the GNSS records (never a replay input) |
| `runtime/` | simulator run folder (mission records, logs) |

A replay of the recording with the recorded responses reproduces the live exchange (`exchange.json` reports the comparison). `--route-cutoff-s` ends ROUTE early for short tests. `record.py --check RECORDING` validates an existing recording.

## Smoke test

`scripts/smoke/openloop.sh [ROUTE] [ROUTE_SECONDS] [DEVICE]` replays the beginning of a route with `none` and `REGAIN` and prints the packet outcomes, the number of inflations and the 2D RMSE of both.
