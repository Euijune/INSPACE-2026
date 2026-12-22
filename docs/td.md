# AerialVL real-flight replay

The AerialVL records TD_02, TD_06 and TD_07 are real flights with a downward camera, an IMU and a GNSS solution. The replay runs the same estimator, matchers and filter as the open-loop replay on one record, paced at 1× on the wall clock.

## Differences from the open-loop replay

- **Real time.** IMU samples are delivered at their recorded arrival times. The matcher runs in a worker thread; when frame processing falls behind, only the latest delivered frame is processed and the others are dropped. Two runs of the same record and method therefore differ.
- **Start.** The estimator receives the GNSS position and the PX4 heading at the first frame once, and nothing else from the reference. The records begin in flight, so the pre-initialization filter starts without the stationary-IMU check (roll and pitch from the mean accelerometer, zero velocity); it carries no map information and the joint initialization solves the state anew. There is no hold phase: joint initialization happens whenever enough keyframes are registered, without the zero-velocity prior of a hover.
- **Scoring.** Positions are compared with the record's GNSS solution (`gnss_enu.csv`) from the moment of initialization to the last frame.

## Data

Each record lives under `$REGAIN_DATA/aerialvl/<record>/`:

| Folder | Contents |
|---|---|
| `bundle/` | `bundle.json`, `calibration.json`, `frames.json`, `imu.npy`, `seed.json`, `worker_config.json` |
| `export/` | `frames/` (undistorted 1024×768 JPEG), `dop_025m.tif`, `dsm_050m.tif`, `gnss_enu.csv`, `imu.csv`, `calibration.json` |

The reference map of a record is the AerialVL satellite orthophoto with the Copernicus GLO-30 DEM, both reprojected to a local transverse Mercator grid (raster x = east + 500000, y = north + 1000000, height = up + 1000).

## Running

```bash
python drivers/td/replay.py --record td07 --method REGAIN --out $REGAIN_RUNS/td07/REGAIN_1 --score
```

| Option | Meaning |
|---|---|
| `--record` | `td02`, `td06` or `td07` under `$REGAIN_DATA/aerialvl/` |
| `--bundle`, `--export` | Explicit input folders instead of `--record` |
| `--method` | Comparison method (as in the open-loop replay) |
| `--seconds` | Replay only the first seconds of the record |
| `--stationary-start` | Require two stationary IMU seconds before the pre-initialization filter starts (by default it starts at once, since the records begin in flight) |
| `--check` | Check the inputs and exit |
| `--score` | Score against the GNSS solution afterwards |

Outputs: `inputs.json`, `timing.jsonl`, `frames.csv` (with the processing time per frame), `seed_matches.jsonl`, `filter/`, `summary.json` (delivered and dropped frames, initialization), and with `--score` `score.json` (2D/3D RMSE against GNSS, update gaps, packet outcomes, initialization time).

## Smoke test

`scripts/smoke/td.sh [RECORD] [SECONDS] [METHOD] [DEVICE]` checks the inputs, replays the first seconds of a record and prints the initialization time, the frame counts, the packet outcomes and the 2D RMSE.
