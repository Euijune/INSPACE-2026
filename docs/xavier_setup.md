# Jetson Xavier NX setup

The board side of a closed-loop flight runs from a copy of this repository at `~/REGAIN` on the Jetson Xavier NX (JetPack 4.6, L4T R32.6.1, CUDA 10.2). Everything the setup creates stays under `~/REGAIN` (build and run outputs) and `~/regain_dataset` (symlinks to existing data); no administrator rights are needed.

## Requirements on the board

| Item | Location (default) | Used for |
|---|---|---|
| Python 3.6 with CUDA PyTorch 1.10, torchvision 0.11.1, OpenCV, NumPy, kornia | `$REGAIN_BOARD_RUNTIME/env36` (`~/h56_geovins_msckf/runtime/env36`, which adds `sp_lg_py36` and the prefix packages) | board host and matcher process |
| Runtime prefix with Boost 1.65 headers and `libboost_system.so.1.65.1` | `$REGAIN_BOARD_RUNTIME/prefix/usr` | building and running `native_regain` |
| OpenVINS source (commit 69488123) | `$REGAIN_BOARD_RUNTIME/open_vins` | building `native_regain` |
| Static Ceres 2.0 (MINIGLOG, no gflags/LAPACK/SuiteSparse) | `$REGAIN_BOARD_RUNTIME/ceres` | building `joint_init` |
| CUDA toolkit 10.2 and `g++-7` | `/usr/local/cuda`, `/usr/bin/g++-7` | building the ALIKED CUDA op |
| Reference maps (array-backed copies of the map v3 rasters), LightGlue source, ALIKED and SuperPoint weights | listed in `scripts/board/data_links.tsv` | matchers |

`scripts/board/env.sh` sets `REGAIN_ROOT`, `REGAIN_DATA` (`~/regain_dataset`), `REGAIN_RUNS` (`~/REGAIN/runs`), the interpreter (`REGAIN_BOARD_PYTHON`), `LD_LIBRARY_PATH` for the prefix, `OPENBLAS_CORETYPE=ARMV8` and the board lock `~/REGAIN/.board.lock`. Every variable can be overridden before sourcing it.

## Steps (fresh board)

From the desktop, with `REGAIN_BOARD` set to the board's ssh target (an `~/.ssh/config` alias with the board's key and host-key alias works best; `REGAIN_BOARD_SSH_OPTIONS` adds options otherwise):

```bash
scripts/board/deploy.sh                                  # rsync the repository to ~/REGAIN (build/, runs/ untouched)
ssh $REGAIN_BOARD 'cd ~/REGAIN && scripts/board/link_data.sh'    # ~/regain_dataset symlinks from scripts/board/data_links.tsv
ssh $REGAIN_BOARD 'cd ~/REGAIN && scripts/board/build.sh'        # native_regain (~11 min), joint_init, ALIKED op
ssh $REGAIN_BOARD 'cd ~/REGAIN && source scripts/board/env.sh && $REGAIN_BOARD_PYTHON -B drivers/closedloop/board/check.py'
```

`build.sh` builds what is missing (or the named steps; `--force` rebuilds) under the board lock:

| Step | Output | How |
|---|---|---|
| `native` | `build/aarch64/bin/native_regain` | `native/regain_filter/build.sh` with the runtime's OpenVINS, `-I<prefix>/include` and `-l:libboost_system.so.1.65.1` |
| `joint_init` | `build/aarch64/bin/joint_init` | `native/joint_init/build.sh` with the runtime's Ceres |
| `aliked` | `build/aarch64/lib/deform_conv2d_cuda.so` | The Jetson torchvision 0.11.1 wheel has only the CPU kernel of `deform_conv2d`, which ALIKED uses. The CUDA kernel is compiled from the torchvision v0.11.1 source (cloned into `build/src/` when `TORCHVISION_SOURCE` is not given) for sm_72 and checked against the CPU kernel. `ALIKED_OP=FILE` copies an existing build instead (it is checked the same way). |

The matcher process loads the op from `build/aarch64/lib/` when it exists.

`check.py` prints a JSON report: the Python version and imports of `regain` and the board host, whether both native binaries load, CUDA availability and the ALIKED op's agreement with the CPU kernel. With `--frame JPG --pose JSON --route-id ID --flight-height-m H` it also starts the flight's matcher process and runs one seed and one tracking request on that frame (for example a hold frame of a recording and its `hold_start_ekf2.json`).

`scripts/board/data_links.tsv` lists, for each path under `~/regain_dataset`, an existing source on the board (`~/` is the board home). The map entries point at array-backed copies (`<raster>.data.npy`, `.mask.npy`, `.meta.json`, see `regain/rasters.py`) of the map v3 GeoTIFFs in `scripts/data_links/core.tsv`; the board's Python has no usable rasterio. To set up a board without those files, copy the arrays from a desktop that has them into `~/regain_data/maps/<region>/` and adjust `board.tsv`. `scripts/link_local_data.sh` on the desktop ignores `board.tsv`.

## Operating notes

- The board must stay on the wired link (the desktop connects to the board's address resolved from `REGAIN_BOARD` with `ssh -G`); the control and image ports are 5656 and 5657 (`configs/closedloop/flight.json`).
- Builds, checks and flights take the board lock; a flight waits at most 30 s for it.
- Memory: the matcher process takes about 2 GB of the 8 GB unified memory (CUDA context, models, the region's orthophoto); it stops itself when less than 100 MB remain available. Run flights with the desktop session (graphical target) off when possible; it holds about 1.5 GB.
- Board run outputs accumulate in `~/REGAIN/runs/closedloop/`; the relay copies each flight's folder to the desktop.
