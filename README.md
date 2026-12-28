# INSPACE-2026

GNSS-denied flight of a real quadrotor with [REGAIN](https://github.com/Euijune/REGAIN), a map-aided visual–inertial navigation method. The goal is a flight demonstration at Kyung Hee University (KHU).

A Jetson Xavier NX estimates the drone's position by tracking camera and IMU motion and matching the images to an orthophoto map. PX4 flies the waypoints on that estimate; GNSS is used only for takeoff, hold, landing and emergencies.

## Two evaluations, one onboard estimator

```
HiTL simulation   Gazebo camera + IMU ──► Xavier NX ──► PX4 SITL ──► Gazebo vehicle
Real flight       C270 camera + FC IMU ──► Xavier NX ──► KOA FC (PX4) ──► S500 motors
```

In the HiTL simulation the whole estimator runs on the real Xavier NX; the flight controller (FC), vehicle and sensors are simulated. The FC stays out of the loop because its vendor firmware cannot send motor outputs to a simulator, and rebuilding it would put the flight setup at risk.

## Status (2026-12-24)

- **HiTL simulation:** working. The PX4 link is being moved from uXRCE-DDS to MAVLink, as on the real drone.
- **Real flight:** the MAVLink link to the FC is tested over USB. The onboard flight program is not written yet.

First HiTL flights, horizontal RMSE in metres (one flight per route):

| Configuration | KHU R1 | KHU R2 | KHU R3 | Mean |
|---|---:|---:|---:|---:|
| GeoVINS† (our implementation) | 9.18 | initialization timed out | 7.14 | – |
| + reprojection + REGAIN, SuperPoint | 14.26 | 1.69 | 2.18 | 6.04 |
| + reprojection + REGAIN, ALIKED | 1.78 | 1.49 | 1.96 | 1.74 |

## Steps to real flight

| Stage | Test |
|---|---|
| **S0** (started) | On the ground, propellers off: Xavier–FC link and camera timing |
| **S1** | Fly on GNSS and record data for replay |
| **S2** | Fly on GNSS with the estimator running onboard, its output unused |
| **S3** | Fly a short segment on the estimate |
| **S4** | Fly the full route at KHU on the estimate |

## Run a HiTL flight

Set up the [simulator](docs/simulation.md) and the [Xavier NX](docs/xavier_setup.md) once. The maps and model weights are read from `/data/regain_dataset` (not in this repository). Then, on the desktop:

```bash
export REGAIN_BOARD=xavier REGAIN_BOARD_ROOT='~/INSPACE-2026' PX4_ROOT=$PWD/build/px4
source sim/launch/env.sh
geovins/deploy.sh        # after code changes
python3 geovins/fly.py --route KHU_R1 --configuration reprojection_regain_aliked --out runs/KHU_R1_test
```

The result is in `runs/KHU_R1_test/score.json`.

## More

- [Estimator, configurations and outputs](docs/geovins.md)
- [MAVLink link and FC bench test](docs/mavlink.md)
- [Flight controller: firmware, settings and change log](firmware/koafc/README.md)
- [2D version from the thesis](docs/closedloop.md)
- [Code layout and conventions](docs/CONVENTIONS.md)
