# Pinned external versions

These are the versions behind every simulation flight and replay reported in the thesis. Local changes are kept as patches next to this file; the original working trees are not part of the repository.

| Component | Version | Git ref | Commit | Local changes |
|---|---|---|---|---|
| PX4-Autopilot | v1.17.0 | v1.17.0 | d6f12ad1c4f70ad3230afd7d86e971421e02fef4 | `px4/px4.patch` |
| PX4-gazebo-models | submodule of PX4 | b6127f4ec20de867e215fb5f78ae88b80f371909 | b6127f4ec20de867e215fb5f78ae88b80f371909 | none (vehicle models live in `sim/px4/models`) |
| Micro-XRCE-DDS-Client (PX4, DDS v3) | px4-release/3 | c88fb537e89a1095c49a6a535a55378d4c14cf2c | c88fb537e89a1095c49a6a535a55378d4c14cf2c | none (submodule added by `px4.patch`) |
| Micro-XRCE-DDS-Agent | v3.0.1 | v3.0.1 | 155cfaaf8b7abac2e85d4a62d3649b09ace0be55 | none |
| px4_msgs | v1.17.0 | v1.17.0 | 86d8239e962f6939e05c3737784f60c02fa884db | none |
| ROS 2 | Humble (ros-base 0.10.0) | - | - | Ubuntu 22.04 packages; ros_gz bridge `ros-humble-ros-gzharmonic` 0.244.12 |
| Gazebo | Harmonic (gz-sim 8.15.0) | - | - | Ubuntu 22.04 packages (`gz-harmonic`) |
| pymavlink | 2.4.49 | - | - | none (with fastcrc 0.3.6, pyserial 3.5; installed by `scripts/build_sim.sh`) |
| OpenVINS | upstream master | 69488123 | 69488123ed9362dd44b6f28e7f4680abbff1442b | `openvins/openvins.patch` |

Build host: Ubuntu 22.04.5, GCC 11.4, CMake 3.22, Python 3.10.12 (system Python of ROS 2 Humble).

## PX4 patch (`px4/px4.patch`)

The patch is the difference between the v1.17.0 tag and the tree that flew, including its two new airframe files and one new header. Apply it with `third_party/px4/setup_px4.sh`, which also initialises the added submodule and builds SITL.

- Micro-XRCE-DDS-Client v3: new submodule `src/modules/uxrce_dds_client/Micro-XRCE-DDS-Client-v3`, Kconfig option `UXRCE_DDS_CLIENT_USE_DDS_V3` and its CMake selection (backport of upstream PR #27597), enabled in `boards/px4/sitl/default.px4board`. This matches the v3 agent.
- `dds_topics.yaml`: publishes `estimator_aid_src_aux_global_position`, `estimator_aid_src_ev_pos`, `estimator_aid_src_ev_hgt` and `estimator_aid_src_ev_yaw` to ROS 2.
- EKF2 external-vision height (`ev_height_control.cpp`, `ev_local_height_contract.h`): the external-vision position is supplied in the EKF-origin local NED frame, so its down component is converted to an absolute down value by subtracting the EKF global-origin altitude before height fusion.
- Airframes `4100_gz_s500_nav` (S500 geometry, 0.25 m arms) and `4110_gz_s500_nav_aligned`, registered in the ROMFS airframe list. At run time the launcher overlays `sim/px4/airframes/` on the build, so the files in the patch only serve the build.
- `px4-rc.gzsim`: `--headless-rendering` when PX4 starts Gazebo itself with `HEADLESS` set (unused by the REGAIN launcher, which starts Gazebo itself).
- GCC 15 only: `maybe-uninitialized` warnings from Gazebo headers are not promoted to errors in the Gazebo bridge and plugins.

## OpenVINS patch (`openvins/openvins.patch`)

Recorded for completeness; the REGAIN and GeoVINS† filters compile only unmodified OpenVINS units (`native/openvins_objects.sh`). The patch is `git diff` of the working tree that ran plus the three new files it references (`RelativeMotionRosExport.h`, `RelativeMotionSnapshot.h`, `test_relative_motion_snapshot.cpp`). It changes the inertial initializer options, adds a relative-motion snapshot export to the ROS 2 visualizer and subscriber, and exposes the corresponding VioManager accessors.
