# Provenance: board link and board scripts (Jetson Xavier NX)

The thesis flights ran the desktop relay `evaluation_relay.py` of H74-20 (with the `refly_relay.py` overlay for the 1,200 s ROUTE limit) and, on the board, the host copied to `~/h74/H74-20/code/host` (desktop copies: `/data2/gazebo_aligned_h74/H74-18/xavier_check/deployment/{host-changes,reference-host}`; `native_adapter.py` as in `/data/xavier_archive_20261221/h81/H81-1/code/host/`). That host rewrote the source of the H56/H25 board harness (`~/h56_geovins_msckf/harness`) at import time. Origins below are relative to `gazebo_aligned/docs/analysis/2026-12-07-[H74]shared-translation-aliked-redesign/` (written `[H74]/`), the deployment copy above (written `[dep]/`) and the board harness `~/h56_geovins_msckf/harness/` (written `[h56]/`).

| New path | Origin path | What changed |
|---|---|---|
| `geovins/link.py` | `[h56]/wire56.py`, `[H74]/H74-1/code/host/jpeg_link.py`, `[dep]/host-changes/jpeg_link.py` | One wire module for both sides (control framing, JPEG frames); the JPEG is decoded on the board; frame magic and codec name renamed; IMU, mission-event, known-start and external-vision messages left out (the board process talks to PX4 over MAVLink) |
| `scripts/board/build.sh` | `[H74]/H74-1/code/host/build_aliked_cuda.sh`, `[H74]/H74-7/code/{build_board.sh,board_cxx.sh}`, `h17_runtime/geovins_v2/build_joint_init_cpp.sh` | One script for the three board builds under the board lock; torchvision v0.11.1 source cloned into `build/src/` when not given |
| `scripts/board/env.sh` | `[dep]/host-changes/run_board_flight.sh` (environment block) | Only locations, library path and OpenBLAS/CUDA settings; no native or host switches |
| `scripts/board/deploy.sh`, `scripts/board/link_data.sh` | `scripts/link_local_data.sh` | New |
| `scripts/data_links/board.tsv` | `~/h74/H74-4/maps`, `~/h74/H74-7.AEJo8Q/maps`, `~/h74/aliked/weights`, `~/h56_geovins_msckf/code/third_party/h17_runtime/{lightglue_source,torch_cache}` | New; the map arrays have the same metadata and sizes as the desktop copies `/data2/gazebo_aligned_h74/H74-4/board_replay/maps` and `/data2/gazebo_aligned_h74/H74-8/8E/maps` |
| `regain/host.py` (`Host.install_joint_window`; seed responses checked with `JointWindow.phase_at`) | `[dep]/reference-host/joint_window.py` (`bind`) | Backward-compatible addition so that a live host can install its hold window after construction |
| `scripts/link_local_data.sh` | — | Skips `board.tsv` |
