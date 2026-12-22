# Provenance: GeoVINS† comparison system

Origins are relative to `gazebo_aligned/` (written `ga/`), its analysis folders `ga/docs/analysis/<date>-[Hnn]…/` (written `[Hnn]/`), the Xavier home `xavier:~` (copies in `regain_sources_20261221/xavier/`) and the desktop data folders. The thesis flights of the three configurations ran the board host `xavier:~/h79/H79-1/code/flight_h79.py` (Python build, patch variant `a02`); the reprojection and inflation flights only switched `GEOVINS_REGAIN_REPROJECT` / `GEOVINS_REGAIN_INFLATION` and added `[H80]/H80-4/code/geometry` to the path.

## Versions chosen

| Component | Versions found | Chosen | Why |
|---|---|---|---|
| Native filter | H56-1 binary (no REGAIN lines, flown by GeoVINS† in H79-2), H80-1 build (H51 sources + `h56.patch` + `regain_map_packet.h` hooks, flown by all three configurations from H80-4 on), H80-7 staging (+ per-request inflation for a replay study) | H80-1 build | Supports all three configurations; with the inflation off it is the H56-1 filter. The `h56.patch` options (relaxation, Schmidt hooks, map-bias models, packet trace) were unset in every thesis flight and are left out. |
| `matcher_v2.py` | pre-H80 board copy (`de813e46`, GeoVINS† in H79-2), H80-8 backup (`72b0b3bf`, reprojection flights), current repository copy (`b23f1a15`, ALIKED switch) | H80-8 backup | The reprojection path with ground-distance PnP thresholds; with reprojection off it is the pre-H80 matcher (thresholds default to the pixel values). The ALIKED switch belongs to a later study. |
| Ground projection | H80-1 (`733a9b09`), H80-4…8 (`854d7e54`) | H80-4 | The version of the flown reprojection configurations; identical to `regain.matching.projection` plus the height above ground in the result. |
| Matcher process | `c65b.py` (Python), `c657t.py` (TensorRT) | `c65b.py` | The thesis configurations ran the Python build. |
| Seed patch variant | `direct`, `a02` | `a02` | Set by the relays of all thesis GeoVINS† flights (the REGAIN seed). |
| Relay | `relay_h79.py`, `relay_h80.py` (H80-1/4/5/6/8) | H80-5/H80-6 | One script per flight with the configuration as a switch. |

## Files

| New path | Origin path | What changed |
|---|---|---|
| `native/geovins_filter/src/native_geovins.cpp` | `/data2/gazebo_aligned_h51_r6_live/native_sources/native_online_v2.cpp` with the hooks of `[H80]/H80-1/code/wire_regain_native.py` | Hooks written in; registration-lease commands (`Q`, `L`, `R`), H30/H48/H51 traces, feature log, map-bias/sigma-scale/repeat options and the H56 options left out (none was set in the thesis flights). On a recorded flight input, replies and states are byte-identical to a desktop build of the flown sources, inflation off and on. |
| `native/geovins_filter/src/geo_update.h`, `joint_state.h` | `native_sources/geo_update_v2.h`, `joint_state_v2.h` | Renamed (include updated) |
| `native/geovins_filter/src/regain_map_packet.h` | `ga/third_party/h17_runtime/geovins_v2/regain_map_packet.h` (= H80-7 staging) | Packet trace switch (`GEOVINS_PACKET_TRACE`) separate from the inflation switch, expansion count in the final line |
| `native/geovins_filter/build.sh` | `[H80]/H80-1/code/build_xavier_native.sh`, `[H56]/H56-3/native/build.sh` | No source patching at build time, shared OpenVINS objects (`native/openvins_objects.sh`), no link-time wrapping |
| `geovins/matcher.py` | `/data2/gazebo_aligned_h80/H80-8/backup/matcher_v2.py.xavier` (`tile_cut`, `pnp`, `regain_query`, `regain_match_cut`, `track`, `match`), `xavier:~/h56_geovins_msckf/harness/replay56.py` (`TileGeometry`, nearest-tile tracking), `[H65]/H65-3/code/xbase/c65b.py` (seed), `harness/replay.py` (`matcher_main`, `MatcherClient`) | Built on `regain.matching` (crop matcher, patch matcher, seed matcher, ground projector); VPR, AdHoP, OrthoTrack crops and the call budget left out; raw pixels instead of PNG over the pipe; CUDA warm-up on noise instead of a stored frame |
| `geovins/estimator.py` | `xavier:~/h56_geovins_msckf/code/gazebo_aligned_eval/geovins_v2_live.py` (V3 profile), `[H64]/H64-5/board/h64_seed_centre.py`, `xavier:~/h79/H79-1/code/seed_heading_h79.py`, `replay56.configure_host` (recover → track), `flight_link_r2.aged_output` | Subclass of `regain.filter.estimator.Estimator` (same V3 lifecycle); VPR re-initialization and call policy left out (off in the flights) |
| `geovins/host.py` | `harness/replay.py` (`Host`), `harness/replay_imu_thread.py` (`ThreadedImuHost`), `harness/imu_intake.py`, `ga/ros2_ws/.../mission_phase_gate.py`, `known_start.py` | One class; stage timers, resource monitor and recorded-bundle delivery left out |
| `geovins/board_flight.py` | `xavier:~/h79/H79-1/code/flight_link_r2.py`, `flight_h79.py`, `jpeg_link.py`, `harness/wire56.py` | Wire format of `drivers/closedloop/link.py`; flight file written by the relay instead of a board bundle |
| `geovins/board/run_flight.sh` | `xavier:~/h80/H80-5/code/run_board_flight_h80.sh`, `H80-6/…`, `xavier:~/h79/H79-1/code/run_board_flight_h79.sh` | Configuration from the flight file; board lock `~/REGAIN/.board.lock`; GUI state recorded, not enforced |
| `geovins/relay.py` | `[H80]/H80-5/code/relay_h80.py`, `H80-6/code/relay_h80.py`, `[H74]/H74-1/code/host/desktop_overlay/{h74_remote_host,c270_encoder,sitecustomize}.py`, `ga/ros2_ws/.../geovins_v2_scheduler.py` | One ROS 2 node on the simulator hook instead of the stock scheduler with an overlay; C270 encoder of `drivers/openloop/sensor_recorder.py`; no OpenVINS preparation output (EKF2 is on GNSS until the handover) |
| `geovins/fly.py` | `[H80]/H80-5/code/launch_h80.sh` | Simulator of `sim/` |
| `geovins/replay.py` | `[H80]/H80-7/code/replay.py` | One session with the inflation off/on; packet thinning schedules and the per-request variant left out |
| `geovins/score.py` | `[H80]/H80-1/code/score_h80.py` | Per-flight summary only |
| `geovins/deploy.sh`, `geovins/board/setup.sh`, `geovins/board/data_links.tsv` | `[H80]/H80-1/code/build_xavier_native.sh` (board build environment), relay `MAPS` table | New |
| `configs/geovins/configurations.json` | `run_board_flight_h80.sh` (method switches) | New file |
| `configs/geovins/filter.json` | `geovins_v2_live.PROFILES['v3']`, board `GAZEBO_ALIGNED_GEOVINS_JOINT_*` settings, `matcher_v2.py` constants, `[H80]/H80-4/PLAN.ko.md` (ground thresholds) | Values made explicit |
| `configs/geovins/flight.json` | `flight_link_r2.py`/`wire56.py` ports, `H56X_MAX_OUTPUT_AGE_US`, `[H74]/H74-20/code/flight_limits.py` (board wall limit) | Values made explicit |
| `scripts/data_links/geovins.tsv` | `/data2/gazebo_aligned_h79/H79-1/board_maps/*/tile_geometry`, flight records `/data/gazebo_aligned_h79/H79-2/py`, `/data/gazebo_aligned_h80/H80-{4,5,6}` | New |
| `docs/geovins.md`, `scripts/smoke/geovins.sh` | — | New |

## Additions to `regain/`

| Path | Addition |
|---|---|
| `regain/filter/session.py` | `SessionSettings(environment=...)`: variables set in the filter's environment after the native switches are cleared (default empty) |
| `regain/matching/projection.py` | Projection results carry `agl_m` (height above ground of the reprojection) |
