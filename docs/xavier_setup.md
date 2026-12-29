# Jetson Xavier NX setup

The board side of a closed-loop flight runs from a copy of this repository at `~/REGAIN` on the Jetson Xavier NX (JetPack 4.6, L4T R32.6.1, CUDA 10.2). Everything the setup creates stays under `~/REGAIN` (build and run outputs) and `~/regain_dataset` (symlinks to existing data); no administrator rights are needed.

## Requirements on the board

| Item | Location (default) | Used for |
|---|---|---|
| Python 3.6 with CUDA PyTorch 1.10, torchvision 0.11.1, OpenCV, NumPy, kornia | `$REGAIN_BOARD_RUNTIME/env36` (`/data/regain_runtime/env36`; was `~/h56_geovins_msckf/runtime/env36`, which adds `sp_lg_py36` and the prefix packages) | board host and matcher process |
| Runtime prefix with Boost 1.65 headers and `libboost_system.so.1.65.1` | `$REGAIN_BOARD_RUNTIME/prefix/usr` | building and running `native_regain` |
| OpenVINS source (commit 69488123) | `$REGAIN_BOARD_RUNTIME/open_vins` | building `native_regain` |
| Static Ceres 2.0 (MINIGLOG, no gflags/LAPACK/SuiteSparse) | `$REGAIN_BOARD_RUNTIME/ceres` | building `joint_init` |
| CUDA toolkit 10.2 and `g++-7` | `/usr/local/cuda`, `/usr/bin/g++-7` | building the ALIKED CUDA op |
| Reference maps (array-backed copies of the map v3 rasters), LightGlue source, ALIKED and SuperPoint weights | copied by `scripts/board/sync_data.sh` | matchers |

`scripts/board/env.sh` sets `REGAIN_ROOT`, `REGAIN_DATA` (`/data/regain_dataset`), `REGAIN_RUNS` (`~/REGAIN/runs`), the interpreter (`REGAIN_BOARD_PYTHON`), `LD_LIBRARY_PATH` for the prefix, `OPENBLAS_CORETYPE=ARMV8` and the board lock `~/REGAIN/.board.lock`. Every variable can be overridden before sourcing it.

## Steps (fresh board)

From the desktop, with `REGAIN_BOARD` set to the board's ssh target (an `~/.ssh/config` alias with the board's key and host-key alias works best; `REGAIN_BOARD_SSH_OPTIONS` adds options otherwise):

```bash
scripts/board/deploy.sh                                  # rsync the repository to ~/REGAIN (build/, runs/ untouched)
scripts/board/sync_data.sh    # maps, weights and tiles the board reads -> /data/regain_dataset on the board
REGAIN_BOARD_ROOT='~/INSPACE-2026' scripts/board/sync_inspace_data.sh   # INSPACE-only maps -> ~/INSPACE-2026/data
ssh $REGAIN_BOARD 'cd ~/REGAIN && scripts/board/build.sh'        # native_regain (~11 min), joint_init, ALIKED op
geovins/deploy.sh                                        # GeoVINS† board code and native_geovins (docs/geovins.md)
```

`build.sh` builds what is missing (or the named steps; `--force` rebuilds) under the board lock:

| Step | Output | How |
|---|---|---|
| `native` | `build/aarch64/bin/native_regain` | `native/regain_filter/build.sh` with the runtime's OpenVINS, `-I<prefix>/include` and `-l:libboost_system.so.1.65.1` |
| `joint_init` | `build/aarch64/bin/joint_init` | `native/joint_init/build.sh` with the runtime's Ceres |
| `aliked` | `build/aarch64/lib/deform_conv2d_cuda.so` | The Jetson torchvision 0.11.1 wheel has only the CPU kernel of `deform_conv2d`, which ALIKED uses. The CUDA kernel is compiled from the torchvision v0.11.1 source (cloned into `build/src/` when `TORCHVISION_SOURCE` is not given) for sm_72 and checked against the CPU kernel. `ALIKED_OP=FILE` copies an existing build instead (it is checked the same way). |

The matcher process loads the op from `build/aarch64/lib/` when it exists.

`scripts/board/sync_data.sh` copies from the desktop dataset the files the board reads (array-backed maps, weights, GeoVINS tiles) into `/data/regain_dataset` on the board, as real files.

## Operating notes

- The board must stay on the wired link (the desktop connects to the board's address resolved from `REGAIN_BOARD` with `ssh -G`); the control and image ports are 5656 and 5657 (`configs/geovins/flight.json`); the PX4 MAVLink link uses UDP 14591 on the board in SITL and TELEM2 on the flight controller (`docs/mavlink.md`).
- Builds, checks and flights take the board lock; a flight waits at most 30 s for it.
- Memory: the matcher process takes about 2 GB of the 8 GB unified memory (CUDA context, models, the region's orthophoto); it stops itself when less than 100 MB remain available. Run flights with the desktop session (graphical target) off when possible; it holds about 1.5 GB.
- Board run outputs accumulate in `$REGAIN_BOARD_ROOT/runs/geovins/`; the relay copies each flight's folder to the desktop.
- UDP receive buffer: `regain/px4_mavlink.py` asks for a 4 MiB socket receive buffer on the SITL link, which the kernel caps at `net.core.rmem_max` (212,992 B by default, about 0.3–0.5 s of PX4 traffic). Since 2026-12-28 the board sets `net.core.rmem_max = 4194304` in `/etc/sysctl.d/90-inspace-mavlink.conf`. The flight controller link (TELEM2, serial) does not use it.
