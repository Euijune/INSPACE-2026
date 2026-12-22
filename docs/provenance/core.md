# Provenance: core package, joint initialization, open-loop and AerialVL drivers

Origins are relative to `gazebo_aligned/docs/analysis/2026-12-07-[H74]shared-translation-aliked-redesign/` (written `[H74]/`), `gazebo_aligned/` (written `ga/`) or the H74-23 runtime copy `/data2/gazebo_aligned_h74/H74-23/runtime/` (written `[rt]/`). The thesis open-loop driver is H74-19 `replay/replay_recording.py` with the five H74-25 patches (`server_prepare.py`, `install_desktop_departure.py`, `prefer_raster_cache.py`, `relocate_server.py`, `linked_window.py`); the reconstruction is in `regain_sources_20261221/reconstructed_replay_driver/`.

| New path | Origin path | What changed |
|---|---|---|
| `regain/paths.py` | — | New: environment-variable locations per `docs/CONVENTIONS.md` |
| `regain/config.py` | `[H74]/H74-19/code/replay/host/claf_host.py` (`validate_settings`, `DelaySequence`), `[H74]/H74-25/code/delay_branch.py`, `[H74]/H74-19/code/server/configure.py` (`METHODS`) | Settings loaders, method table and route catalog; delay prefix/suffix switch kept |
| `regain/geometry.py` | `ga/gazebo_aligned_eval/geovins_v2_live.py`, `[H74]/H74-19/code/replay/host/geo_ortho.py`, `claf_host.py` | NumPy-only rotations (no SciPy on the board) |
| `regain/rasters.py` | `[rt]/H74-4/runtime/rasterio_shim/rasterio/__init__.py`, `affine` | Array-backed raster reader with a minimal `Affine`; GeoTIFFs still open through rasterio |
| `regain/surface.py` | `ga/gazebo_aligned_eval/map_surface.py`, `[H74]/H74-19/code/replay/host/geo_ortho.py` (`SharedMapRaster`), `[H74]/H74-19/code/replay/patch_matcher.py` (`RasterWindow`), `[H74]/H74-19/code/replay/raster_windows.py` | Surface descriptions with paths relative to `REGAIN_DATA`; DSM grid and DOP array owned by `SurfaceMap`; board memory options are arguments instead of environment variables; unused crop helpers dropped |
| `regain/matching/candidates.py` | `[H74]/H74-19/code/replay/host/matchers.py` | Candidate fit unchanged |
| `regain/matching/aliked.py` | `[H74]/H74-19/code/replay/host/matchers.py` (`AlikedMatcher`), `host/live_matcher.py` | Geometric-comparison log (analysis only) left out |
| `regain/matching/projection.py` | `[H74]/H74-19/code/replay/host/projection.py`, `host/geo_ortho.py` | Takes the shared `MapArrays` and calibration instead of a matcher directory |
| `regain/matching/superpoint.py` | `[rt]/H74-5/runtime/third_party/h17_runtime/geovins_v2/matcher_v2.py`, `[H74]/H74-19/code/replay/c1_crop_arms.py` (`optical_perspective`) | Only the seed/track path with the optical-perspective crop that REGAIN used; VPR, other crops, AdHoP and call budget left out |
| `regain/matching/patch.py` | `[H74]/H74-19/code/replay/patch_matcher.py` | Variant `a02` only (the thesis setting); variant switch and carry/reuse modes left out |
| `regain/matching/seed.py` | `[H74]/H74-19/code/replay/host/seed_matcher.py` | Matchers passed in instead of constructed lazily |
| `regain/matching/models.py` | `[H74]/H74-19/code/replay/host/matchers.py` (`_runtime_source`, `_weights`) | Weights and LightGlue sources from `configs/regain/matchers.json` |
| `regain/filter/session.py` | `ga/gazebo_aligned_eval/geovins_v2_native_session.py`, `geovins_contract.py` (`parse_state`), `delay_covariance.py` (`roundoff_psd`), `[H74]/H74-19/code/replay/host/native_cli.py`, `host/native_adapter.py` (`native_args`) | Settings object instead of environment variables; method is selected with `YM` on the session; native source switches are cleared from the child environment |
| `regain/filter/packets.py` | `[H74]/H74-19/code/replay/host/native_adapter.py`, `host/claf_host.py` (`PacketController`) | Point-mass grid and distance covariance (unused by REGAIN) left out |
| `regain/filter/frontend.py` | `ga/gazebo_aligned_eval/geovins_live_frontend.py` | GeoVINS V3 front end only |
| `regain/filter/bootstrap.py` | `ga/gazebo_aligned_eval/geovins_bootstrap.py`, `geovins_live.py` (`write_native_config`) | Bootstrap file writer split out |
| `regain/filter/estimator.py` | `[H74]/H74-19/code/replay/geovins_v2_live.py`, `ga/gazebo_aligned_eval/geovins_contract.py` (`ev_output`) | V3 profile only; VPR re-initialization, call policy and timed catch-up left out; joint-window gate and initialization callback are explicit hooks instead of patched methods; options from `configs/regain/joint_init.json` |
| `regain/joint_init.py` | `[rt]/H74-5/runtime/third_party/h17_runtime/geovins_v2/joint_init_online_cpp.py`, `geovins_v2_live.joint_solve` | Writes the solver input and runs `joint_init` directly (no second Python process); priors as arguments |
| `regain/catchup.py` | `[H74]/H74-19/code/replay/host/catchup_tracking.py` | Unchanged |
| `regain/host.py` | `[H74]/H74-19/code/replay/host/claf_host.py` (`AlignmentHost`), `host/joint_window.py`, `[H74]/H74-25/code/linked_window.py`, `[H74]/H74-19/code/replay/branch.py` (`on_swap`, method selection) | The hold window (with the 90 s in-flight completion) and the method selection at the exchange are part of the host; capture/verify stages left out |
| `regain/recording.py` | `[H74]/H74-19/code/replay/host/recorded_phases.py`, `replay_recording.py` (`ready_frames`, checks) | Recording reader with optional tar frame archive |
| `regain/replay.py` | `[H74]/H74-19/code/replay/replay_recording.py` (`replay_events`), `branch.py` (`MatchCache`), `[H74]/H74-25/code/desktop_departure.py` (`RecordedMatches`, `compare_snapshot`), `[H74]/H74-24/code/td_regain.py` (`replay`) | Recorded initialization responses replace the capture/replay stage split |
| `regain/scoring.py` | `[H74]/H74-19/code/scoring/score_replays.py` (`score_one`), `score_support.py`, `window_metrics.py`, `replay_evidence.py`, `summarize.py` (`rate_metrics`), `[H74]/H74-24/code/td_score.py` | One run at a time; clone-relative rows, window components beyond the translation and campaign aggregation left out |
| `native/joint_init/src/joint_init.cpp` | `ga/third_party/h17_runtime/geovins_v2/joint_init_cpp.cpp` | Header comment only |
| `native/joint_init/build.sh` | `ga/third_party/h17_runtime/geovins_v2/build_joint_init_cpp.sh` | Ceres prefix is an argument; output in `build/<arch>/bin` |
| `drivers/openloop/replay.py` | `[H74]/H74-19/code/replay/replay_recording.py` + H74-25 patches | One run per call; prefix from recorded responses or live; Slurm/cache/stage logic left out |
| `drivers/openloop/record.py` | `[H74]/H74-25/code/record_campaign.py`, `launch_recording.py`, `[H74]/H74-2/code/audit.py` | Runs `sim/launch/launch_route.py --mode recording` with the hooks below, exports and checks the bundle; campaign retry loop and desktop gates left out |
| `drivers/openloop/live_exchange.py` | `[H74]/H74-25/code/live_exchange.py`, `[H74]/H74-25/code/desktop_departure.py`, `[H74]/H74-19/code/replay/branch.py` (capture stage) | Route-estimator hook; reads the recorder's CSV files; writes the hold-release file named by the launcher |
| `drivers/openloop/sensor_recorder.py` | `[H74]/H74-2/code/record_sensors.py`, `[H74]/H74-25/code/sensor_recorder.py` | Camera (C270 MJPEG tables) and IMU only, into `RUN_DIR/sensors`; EKF2 and ground-truth streams left to the simulator |
| `regain/recording.py` (`export_bundle`, `read_event_records`) | `[H74]/H74-2/code/audit.py` (bundle export), `ga/ros2_ws/.../record_io.py` | Bundle export from the supervisor's event records; audit checks reduced to the replay's own consistency checks |
| `configs/regain/c270_camera.json` | `ga/docs/analysis/2026-11-25-[H58]c270-webcam-camera/H58-1/C270_PROBE.json`, `ga/config/openvins/kalibr_imu_chain.yaml`, `kalibr_imucam_chain.yaml` | JPEG tables, extrinsics and IMU noise in one file |
| `drivers/td/replay.py` | `[H74]/H74-24/code/td_regain.py`, `install_td.py`, `td_r2/prepare.py` | Local paths under `REGAIN_DATA/aerialvl`; covariance dump left out (as in the thesis revision) |
| `configs/regain/observation.json` | `[H74]/H74-5/results/config/comparison/observation.json` | Description added |
| `configs/regain/delays/delay_741{1,2,3}.json` | `[H74]/H74-5/results/delay_sequences/` | Unchanged |
| `configs/regain/joint_init.json`, `filter.json` | `replay_recording.py` environment block, `geovins_v2_live.PROFILES['v3']` | Values made explicit |
| `configs/regain/routes.json`, `surfaces/*.json` | `/data/gazebo_aligned_h74/H74-25/surfaces/H74-8/8E/surfaces/` | Raster paths relative to `REGAIN_DATA` |
| `scripts/data_links/core.tsv` | — | New |
| `$REGAIN_DATA/aerialvl/td07/{bundle,export}` (data, not in the repository) | lab server: H24-7 TD_07 bundle `bundles/full` and export `data/derived/AerialVL/H24-7_td07_full_route_1024_20261117` | Copied read-only; the bundle's absolute frame and raster paths are relocated by `drivers/td/replay.py` |
| `tests/test_core.py`, `scripts/smoke/{openloop,td}.sh` | — | New |
