# KOA FC firmware

KOA Drone FC (STM32H743), the flight controller of the S500. This folder keeps the vendor firmware as shipped, the
factory state read on 2026-11-27 (read only, nothing changed), the tools that read it, and a script that rebuilds the
firmware the way the vendor did.

## Vendor firmware (as shipped)

`vendor/koadrone_koafc_default_v1.16.2.px4`

| Field | Value |
|---|---|
| SHA-256 | `5cc3ab97f1babed0ace6977e061397949a5bcbba3ef2453bce4c457dbacaa9e5` |
| PX4 | 1.16.2, `git_identity` `v1.16.2-1.0.1`, commit `0202d394a0c5db252c1c73d39aef0208c333bde8` ("boards: koadrone_koafc: re-enable battery failsafe"), board target `boards/koadrone/koafc` in the public PX4 repository |
| Board ID | 1013 |
| Image | 1,737,320 of 1,835,008 bytes (2 MB flash minus 256 KB for the bootloader and parameters) |
| Compiler (string in the image) | GCC 9.3.1 20200408 = GNU Arm Embedded Toolchain 9-2020-q2-update |
| Built | Nov 3 2026 |
| Modules | no `pwm_out_sim`, so HiTL (actuator outputs back to Gazebo) needs a rebuild |

`vendor/vendor_download_page.html` is the vendor's download page the file came from.

## Factory state (2026-11-27)

`factory_state/00_factory_before_changes.params`: all 935 parameters as shipped (motor outputs not assigned,
accelerometer not calibrated). `01`–`04`: `ver all`, modules, ports, sensors, EKF2 and uORB as read over the USB MAVLink
shell. `tools/fc_nsh.py` and `tools/fc_params.py` read the shell and the parameters
(`/dev/serial/by-id/usb-Koadrone_KoaFC_0-if00`).

## Rebuilding

`build_koafc.sh [--pwm-out-sim]` builds into `build/koa_fw/` (desktop only, nothing is flashed): the same commit tagged
`v1.16.2-1.0.1` with GCC 9-2020-q2-update. Compared with the vendor image (2026-12-22):

| Build | Image size | Free |
|---|---:|---:|
| vendor | 1,737,320 | 97,688 |
| `build_koafc.sh` | 1,737,392 | 97,616 |
| `build_koafc.sh --pwm-out-sim` | 1,744,500 | 90,508 |
| same commit, GCC 10.3-2021.07, no tag | 1,723,856 | 111,152 |

The parameter metadata (1,709 parameters and their defaults) and the airframe list of the rebuild equal the vendor's.
The readable strings differ only in the build date and time and in three source paths that PX4 embeds for its error
reports (the vendor's build folder against ours); their different lengths shift the data that follows them, which
explains the 72 bytes. The compiler accounts for the 13 KB of the GCC 10.3 build.

## Flashing and restoring

Flashing goes through the PX4 bootloader (QGroundControl, custom firmware file); the bootloader itself is never
written, so a firmware that does not boot can be replaced. Before flashing, save all parameters (they hold the sensor
calibration); after it, compare `ver all`, the sensors and the parameters with the saved state. To restore the vendor
firmware, flash `vendor/koadrone_koafc_default_v1.16.2.px4` (check the SHA-256 first) and load the saved parameters.

HiTL needs `SYS_HITL 1`: the FC then uses simulated sensors and sends its motor outputs to the simulator. Fly no real
vehicle in that state; set `SYS_HITL 0`, reboot and check that the sensors are real before any flight.

## Changes

Every change to the FC and the state folders are listed in `CHANGES.md`.
