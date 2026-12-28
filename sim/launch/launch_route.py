#!/usr/bin/env python3
"""Fly one route in Gazebo Harmonic with PX4 SITL and hand ROUTE to a pluggable route estimator.

PX4 talks to the rest of the flight over MAVLink only (no uXRCE-DDS). The launcher starts, in this order: the route
estimator (if any) and waits for its readiness marker, Gazebo (headless), the ros_gz bridges (clock, camera, ground
truth, IMU), the GNSS bridge (MAVLink HIL_GPS), the sensor recorders, the desktop mission supervisor (recording
flights) and PX4. It returns when ``RUN_DIR/mission/mission_result.json`` appears and then stops every process it
started.

Route estimator contract (``--route-estimator EXE``):
  * started as ``EXE RUN_DIR`` before the simulator, with ROS_DOMAIN_ID and GZ_PARTITION of the flight; the
    supervisor's arguments are already in ``RUN_DIR/mission/supervisor_arguments.json``;
  * must write ``RUN_DIR/estimator_ready.json`` when it is ready for sensor data (``--estimator-ready-timeout-s``);
  * may read ``RUN_DIR/mission/{environment_resolution,flight}.json`` and the camera topic of ``regain_sim.topics``;
  * a closed-loop estimator owns the mission (``"mission_supervisor": "estimator"`` in the marker): it runs
    ``sim/mission/px4_supervisor.py`` beside the estimator on its own MAVLink link to PX4, which the marker's
    ``"px4_mavlink": {"host", "remote_port", "local_port", "imu_rate_hz"}`` asks the launcher to open (an External
    Vision instance, as MAV_1_MODE 8 on TELEM2 of the flight controller). It writes ``mission/mission_result.json``
    and, after an abort, ``mission/landing_cleanup.json``;
  * receives SIGINT when the mission ends and has 70 s to finish its own outputs.

Sensor recorder contract (``--sensor-recorder EXE``, repeatable): started as ``EXE RUN_DIR SCORE_DIR`` and
stopped with SIGINT. ``sim/launch/record_truth.py`` writes the scoring references.

The launcher holds ``$REGAIN_GAZEBO_LOCK`` (default /tmp/regain-gazebo.lock) for the whole flight unless
``--lock-held`` says the caller already holds it.
"""
import argparse
from contextlib import ExitStack
import fcntl
import json
import math
import os
import re
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
SIM = HERE.parent
ROOT = SIM.parent
sys.path.insert(0, str(ROOT))
from regain import paths  # noqa: E402

from camera_model import build_model_dir, load_profile  # noqa: E402
from environment import local_world, resolve_environment, validate_world, write_resolution  # noqa: E402

MODES = ("recording", "closed-loop")
READY_MARKER = "estimator_ready.json"
DEFAULT_LOCK = "/tmp/regain-gazebo.lock"


def write_json(path, value, *, exclusive=True):
    with Path(path).open("x" if exclusive else "w") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def stop(processes):
    """SIGINT, then SIGTERM, then SIGKILL to each process group that is still alive."""
    for sig, wait_s in ((signal.SIGINT, 8), (signal.SIGTERM, 4), (signal.SIGKILL, 2)):
        active = [proc for proc in processes if proc.poll() is None]
        if not active:
            break
        for proc in active:
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + wait_s
        for proc in active:
            try:
                proc.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                pass


def build_rootfs(rootfs, px4_build, px4_root, airframes):
    """PX4 working directory whose etc/ links to the build, with the REGAIN airframes overlaid."""
    rootfs.mkdir()
    etc = rootfs / "etc"
    etc.mkdir()
    build_etc = px4_build / "etc"
    for entry in sorted(build_etc.iterdir()):
        if entry.name != "init.d-posix":
            (etc / entry.name).symlink_to(entry)
    posix = etc / "init.d-posix"
    posix.mkdir()
    for entry in sorted((build_etc / "init.d-posix").iterdir()):
        if entry.name != "airframes":
            (posix / entry.name).symlink_to(entry)
    frames = posix / "airframes"
    frames.mkdir()
    ours = {path.name: path for path in airframes.iterdir() if path.is_file()}
    for entry in sorted((build_etc / "init.d-posix/airframes").iterdir()):
        if entry.name not in ours:
            (frames / entry.name).symlink_to(entry)
    for name, path in sorted(ours.items()):
        (frames / name).symlink_to(path)
    if (px4_root / "test_data").is_dir():
        (rootfs / "test_data").symlink_to(px4_root / "test_data")
    # MAVLink only: PX4 SITL would start the uXRCE-DDS client unconditionally.
    rcs = posix / "rcS"
    lines = rcs.read_text().splitlines()
    dds = [i for i, line in enumerate(lines) if line.strip().startswith("uxrce_dds_client start")]
    if len(dds) != 1:
        raise RuntimeError(f"expected one uxrce_dds_client start line in {rcs}")
    lines[dds[0]] = "# uxrce_dds_client disabled by sim/launch/launch_route.py (MAVLink only)"
    rcs.unlink()
    rcs.write_text("\n".join(lines) + "\n")
    rcs.chmod(0o755)


def add_companion_link(rootfs, link):
    """PX4 SITL MAVLink instance to the companion computer: External Vision mode (HIGHRES_IMU unlimited, TIMESYNC,
    LOCAL_POSITION_NED, ATTITUDE, ...; ODOMETRY received), appended to px4-rc.mavlink of this flight's rootfs."""
    script = rootfs / "etc/init.d-posix/px4-rc.mavlink"
    text = script.read_text()
    script.unlink()
    host = str(link["host"])
    if not all(part.isdigit() for part in host.split(".")) or host.count(".") != 3:
        raise ValueError(f"companion host must be an IPv4 address: {host}")
    script.write_text(text.rstrip("\n") + "\n\n# Companion computer link (REGAIN: estimator and mission supervisor)\n"
                      f"mavlink start -x -u {int(link['local_port'])} -r 4000000 -m extvision "
                      f"-o {int(link['remote_port'])} -t {host}\n")


def route_settings(opt):
    """Route, profile and per-route settings from configs/sim/routes.json (or an explicit route file)."""
    config = json.loads((ROOT / "configs/sim/routes.json").read_text())
    defaults = config["defaults"]
    if opt.route_file is not None:
        spec = dict(route=str(opt.route_file), takeoff_pad=opt.takeoff_pad, registered=True)
        key = None
    else:
        if opt.route not in config["routes"]:
            raise SystemExit(f"unknown route {opt.route}; known: {sorted(config['routes'])}")
        key, spec = opt.route, dict(config["routes"][opt.route])
    seed = opt.seed if opt.seed is not None else spec.get("gnss_seed")
    altitude = opt.altitude_m if opt.altitude_m is not None else spec.get("altitude_m")
    if seed is None or altitude is None:
        raise SystemExit("--seed and --altitude-m are required with --route-file")
    profile = opt.profile if opt.profile is not None else spec.get("profile")
    return dict(
        key=key, thesis_name=spec.get("thesis_name"), route=paths.data_path(spec["route"]),
        profile=paths.data_path(profile) if profile else None, gnss_seed=int(seed), altitude_m=float(altitude),
        takeoff_pad=bool(spec.get("takeoff_pad", False)), registered=bool(spec.get("registered", True)),
        arrival_radius_m=float(defaults["arrival_radius_m"]), speed_m_s=float(defaults["speed_m_s"]),
        route_timeout_s=float(opt.route_timeout_s or defaults["route_timeout_s"]),
        landing_timeout_s=float(defaults["landing_timeout_s"]),
        initialization_timeout_s=float(opt.initialization_timeout_s or defaults["initialization_timeout_s"]))


STALE_ASSET_URI = re.compile(r"file://[^<\s]*/environments/[^/<\s]+/environment_assets")


def link_environment_model(model_dir, target):
    """The world's environment model in ``target``. Some environment models of the REGAIN dataset (the UAVScenes ones)
    still name their heightmap and meshes by absolute URIs under the asset store they were exported from
    (``file:///data/gazebo_assets/.../environment_assets``), which no longer exists; their ``model.sdf`` is rewritten
    into the flight folder with those URIs pointing at the dataset's ``environment_assets`` and the other entries are
    linked. Models with relative URIs are linked as they are. The dataset is never modified."""
    text = (model_dir / "model.sdf").read_text()
    if not STALE_ASSET_URI.search(text):
        target.symlink_to(model_dir)
        return
    target.mkdir()
    for entry in model_dir.iterdir():
        if entry.name != "model.sdf":
            (target / entry.name).symlink_to(entry)
    (target / "model.sdf").write_text(STALE_ASSET_URI.sub("file://" + str(model_dir.parent), text))


def run(opt):
    settings = route_settings(opt)
    px4_root = Path(opt.px4_root or os.environ.get("PX4_ROOT") or "").expanduser()
    if not str(px4_root) or not px4_root.is_dir():
        raise SystemExit("PX4 source tree not found: pass --px4-root or set PX4_ROOT")
    px4_build = Path(opt.px4_build or os.environ.get("PX4_BUILD") or px4_root / "build/px4_sitl_default").expanduser()
    if not (px4_build / "bin/px4").is_file():
        raise SystemExit(f"PX4 SITL binary not found in {px4_build}: pass --px4-build or set PX4_BUILD")
    px4_config = ROOT / "configs/sim/px4.json"
    px4 = json.loads(px4_config.read_text())
    from ament_index_python.packages import get_package_share_directory
    from regain_sim.imu_bridge import imu_bridge_config
    bridge_config = Path(get_package_share_directory("regain_sim")) / "config/bridge_base.yaml"

    root, score = opt.run_dir.resolve(), opt.score_dir.resolve()
    if root == score or root in score.parents or score in root.parents:
        raise ValueError("--run-dir and --score-dir must be disjoint")
    resolution = resolve_environment(settings["route"], SIM / "px4/worlds", registered=settings["registered"])
    validate_world(resolution)
    world = resolution.environment_id
    root.mkdir(parents=True, exist_ok=False)
    score.mkdir(parents=True, exist_ok=False)
    mission_dir, logs = root / "mission", root / "logs"
    mission_dir.mkdir()
    logs.mkdir()
    rootfs = root / "px4-rootfs"
    build_rootfs(rootfs, px4_build, px4_root, SIM / "px4/airframes")
    resolution_path = mission_dir / "environment_resolution.json"
    write_resolution(resolution_path, resolution)
    route_snapshot = mission_dir / "route.snapshot.json"
    shutil.copyfile(settings["route"], route_snapshot)
    if settings["profile"] is not None:
        shutil.copyfile(settings["profile"], mission_dir / "profile.snapshot.json")

    gz_models = root / "gz_models"
    camera_name, camera = load_profile(ROOT / "configs/sim/camera_profiles.json", opt.camera_profile)
    build_model_dir(SIM / "px4/models", gz_models, camera_name, camera)
    link_environment_model(Path(resolution.model_dir), gz_models / world)
    local_sdf = root / f"{world}.sdf"
    pad = mission_dir / "takeoff_pad.json"
    local_world(resolution, local_sdf, pad if settings["takeoff_pad"] else None)
    vehicle_instance = px4["vehicle_model"] + "_0"
    imu_config = root / "imu_bridge.yaml"
    imu_config.write_text(imu_bridge_config(world, vehicle_instance))
    scenario_watchdog = opt.timeout_s - 300.
    write_json(mission_dir / "flight.json", dict(
        mode=opt.mode, route_key=settings["key"], thesis_name=settings["thesis_name"],
        route_id=resolution.route_id, environment_id=world, gnss_seed=settings["gnss_seed"],
        truth_derived=False, pre_route_source="gnss", camera_profile=camera_name,
        altitude_m=settings["altitude_m"], arrival_radius_m=settings["arrival_radius_m"],
        speed_m_s=settings["speed_m_s"], profile=str(settings["profile"]) if settings["profile"] else None,
        initialization_timeout_s=settings["initialization_timeout_s"], route_timeout_s=settings["route_timeout_s"],
        landing_timeout_s=settings["landing_timeout_s"], hold_s=opt.hold_s,
        hold_release=str(opt.hold_release) if opt.hold_release else None, route_cutoff_s=opt.route_cutoff_s,
        launcher_timeout_wall_s=opt.timeout_s, scenario_watchdog_wall_s=scenario_watchdog,
        px4_boot_params=px4["boot_params"], route_estimator=str(opt.route_estimator) if opt.route_estimator else None,
        sensor_recorders=[str(item) for item in opt.sensor_recorder]))

    env = {key: value for key, value in os.environ.items() if not key.startswith("PX4_")}
    # Children that run "python3" get the ROS 2 interpreter this launcher runs on.
    env.update(PATH=os.pathsep.join((str(Path(sys.executable).parent), env.get("PATH", ""))),
               ROS_DOMAIN_ID=str(opt.ros_domain), GZ_PARTITION=f"regain-{uuid.uuid4().hex}",
               GZ_SIM_RESOURCE_PATH=os.pathsep.join(map(str, (gz_models, SIM / "px4/models",
                                                              px4_root / "Tools/simulation/gz/models"))),
               GZ_SIM_SYSTEM_PLUGIN_PATH=os.pathsep.join(map(str, (ROOT / "build/sim/gz_plugins",
                                                                   px4_build / "src/modules/simulation/gz_plugins"))),
               GZ_SIM_SERVER_CONFIG_PATH=str(px4_root / "src/modules/simulation/gz_bridge/server.config"),
               REGAIN_CAMERA_GIMBAL="0")
    spawn_pose = (*resolution.spawn_enu_m, 0, 0, resolution.initial_yaw_enu_rad)
    px4_env = dict(env, PX4_SYS_AUTOSTART=str(px4["autostart"]), PX4_SIM_MODEL=px4["sim_model"],
                   PX4_GZ_WORLD=world, PX4_GZ_MODELS=str(gz_models), PX4_GZ_WORLDS=str(root), HEADLESS="1",
                   PX4_GZ_STANDALONE="1", PX4_GZ_MODEL_POSE=",".join(map(str, spawn_pose)))
    px4_env.update({f"PX4_PARAM_{name}": str(value) for name, value in px4["boot_params"].items()})

    processes = []
    result = mission_dir / "mission_result.json"
    supervisor = [sys.executable, SIM / "mission/px4_supervisor.py", "--route-manifest", route_snapshot,
                  "--environment-resolution", resolution_path, "--output", result,
                  "--px4-config", px4_config, "--mode", opt.mode, "--gnss-seed", settings["gnss_seed"],
                  "--altitude", settings["altitude_m"], "--speed", settings["speed_m_s"],
                  "--arrival-radius", settings["arrival_radius_m"],
                  "--initialization-timeout-s", settings["initialization_timeout_s"],
                  "--route-timeout", settings["route_timeout_s"],
                  "--landing-timeout", settings["landing_timeout_s"],
                  "--scenario-watchdog", scenario_watchdog]
    if settings["profile"] is not None:
        supervisor += ["--profile", mission_dir / "profile.snapshot.json"]
    if opt.hold_s is not None:
        supervisor += ["--hold-s", opt.hold_s]
    if opt.hold_release is not None:
        supervisor += ["--hold-release", opt.hold_release.resolve()]
    if opt.route_cutoff_s is not None:
        supervisor += ["--route-cutoff-s", opt.route_cutoff_s]
    if opt.gnss_fallback_at_route_s is not None:
        supervisor += ["--gnss-fallback-at-route-s", opt.gnss_fallback_at_route_s]
    if opt.ev_watchdog_s is not None:
        supervisor += ["--ev-watchdog-s", opt.ev_watchdog_s]
    write_json(mission_dir / "supervisor_arguments.json", list(map(str, supervisor)))
    cleanup = mission_dir / "landing_cleanup.json"
    deadline = time.monotonic() + opt.timeout_s
    summary = dict(started_unix_s=time.time(), returncode=None, error=None)

    with ExitStack() as stack:
        def launch(name, argv, *, cwd=root, process_env=env):
            log = stack.enter_context((logs / f"{name}.log").open("x"))
            proc = subprocess.Popen(list(map(str, argv)), cwd=cwd, env=process_env,
                                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            proc.name = name
            processes.append(proc)
            return proc

        def check_children():
            exited = [f"{p.name}({p.returncode})" for p in processes if p is not estimator and p.poll() is not None]
            if exited:
                raise RuntimeError(f"SITL process exited early: {exited}; see {logs}")

        estimator = None
        try:
            if opt.route_estimator:
                estimator = launch("route_estimator", [opt.route_estimator.resolve(), root],
                                   process_env=dict(env, REGAIN_ESTIMATOR_READY=str(root / READY_MARKER)))
                ready_deadline = min(deadline, time.monotonic() + opt.estimator_ready_timeout_s)
                while not (root / READY_MARKER).is_file() and time.monotonic() < ready_deadline:
                    if estimator.poll() is not None:
                        raise RuntimeError(f"route estimator exited before it was ready; see {logs}")
                    time.sleep(.2)
                if not (root / READY_MARKER).is_file():
                    raise TimeoutError("route estimator was not ready before simulator start")
            marker = json.loads((root / READY_MARKER).read_text()) if estimator is not None else {}
            estimator_supervises = marker.get("mission_supervisor") == "estimator"
            if opt.mode == "closed-loop" and not estimator_supervises:
                raise RuntimeError("closed-loop flights need an estimator that runs the mission supervisor on its "
                                   "MAVLink link to PX4 (estimator_ready.json: mission_supervisor = estimator)")
            if marker.get("px4_mavlink"):
                companion = marker["px4_mavlink"]
                add_companion_link(rootfs, companion)
                px4_env["PX4_PARAM_IMU_INTEG_RATE"] = str(int(companion.get("imu_rate_hz", 250)))
            launch("gazebo", ["gz", "sim", "--headless-rendering", "-r", "-s", local_sdf])
            for name, config in (("base_sensor", bridge_config), ("raw_imu", imu_config)):
                launch(name, ["ros2", "run", "ros_gz_bridge", "parameter_bridge", "--ros-args",
                              "-r", f"__node:={name}_bridge", "-p", f"config_file:={config}",
                              "-p", "use_sim_time:=true"])
            launch("gnss", [sys.executable, SIM / "gnss/gnss_bridge.py", "--resolution", resolution_path,
                            "--mode", opt.mode, "--seed", settings["gnss_seed"], "--score-dir", score,
                            "--config", ROOT / "configs/sim/gnss.json", "--ros-args", "-p", "use_sim_time:=true"])
            for index, recorder in enumerate(opt.sensor_recorder):
                launch("sensor_recorder" if index == 0 else f"sensor_recorder_{index}",
                       [recorder.resolve(), root, score])
            if not estimator_supervises:
                launch("mission", supervisor + ["--ros-args", "-p", "use_sim_time:=true"])
            launch("px4", [px4_build / "bin/px4", "-d", rootfs, "-w", rootfs], cwd=rootfs, process_env=px4_env)
            if pad.is_file():
                pad_scene = mission_dir / "takeoff_pad_scene.txt"
                pad_deadline = min(deadline, time.monotonic() + 150)
                while not pad_scene.exists() and time.monotonic() < pad_deadline:
                    check_children()
                    probe = subprocess.run(["gz", "model", "--list"], env=env, capture_output=True,
                                           text=True, timeout=8, check=False)
                    if json.loads(pad.read_text())["model"] in probe.stdout:
                        pad_scene.write_text(probe.stdout)
                        break
                    time.sleep(1)
            while not result.is_file():
                if cleanup.is_file():
                    # A landing after an abort may outlast the flight deadline.
                    deadline = max(deadline, json.loads(cleanup.read_text())["deadline_monotonic_s"] + 5.)
                if time.monotonic() >= deadline:
                    raise TimeoutError("SITL mission did not finish within the time limit")
                check_children()
                time.sleep(0.5)
            mission = json.loads(result.read_text())
            print(f"Mission {mission['final_state']} (passed={mission['passed']}): {result}", flush=True)
            cutoff_done = (mission.get("cutoff_exercised") and mission["final_state"] == "DONE"
                           and mission["failure"] is None)
            summary.update(final_state=mission["final_state"], passed=mission["passed"],
                           failure=mission["failure"], cutoff_exercised=bool(mission.get("cutoff_exercised")))
            summary["returncode"] = 0 if mission["passed"] or cutoff_done else 1
            return summary["returncode"]
        except BaseException as error:
            summary.update(returncode=1, error=repr(error))
            raise
        finally:
            if estimator is not None and estimator.poll() is None:
                estimator.send_signal(signal.SIGINT)
            try:
                stop([proc for proc in reversed(processes) if proc is not estimator])
            finally:
                if estimator is not None:
                    try:
                        estimator.wait(timeout=70)
                    except subprocess.TimeoutExpired:
                        stop([estimator])
                summary.update(finished_unix_s=time.time(),
                               processes={p.name: p.returncode for p in processes})
                write_json(root / "launch_result.json", summary, exclusive=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog=__doc__.split("\n\n", 1)[1])
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--route", help="route key in configs/sim/routes.json (e.g. KHU_R1)")
    target.add_argument("--route-file", type=Path, help="explicit route.json (needs --seed and --altitude-m)")
    parser.add_argument("--run-dir", type=Path, required=True, help="new runtime folder (estimator-visible)")
    parser.add_argument("--score-dir", type=Path, required=True,
                        help="new scoring folder for truth and GNSS records (never an estimator input)")
    parser.add_argument("--mode", choices=MODES, required=True,
                        help="recording: GNSS in every phase; closed-loop: GNSS withheld from EKF2 during ROUTE")
    parser.add_argument("--seed", type=int, help="GNSS error seed (default: the route's gnss_seed)")
    parser.add_argument("--altitude-m", type=float, help="takeoff and hold height above launch (default: route's)")
    parser.add_argument("--profile", type=Path, help="speed and altitude profile (default: the route's, if any)")
    parser.add_argument("--takeoff-pad", action="store_true", help="add the 4 m launch box (with --route-file)")
    parser.add_argument("--camera-profile", help="camera profile in configs/sim/camera_profiles.json")
    parser.add_argument("--route-estimator", type=Path, help="estimator executable, started as EXE RUN_DIR")
    parser.add_argument("--estimator-ready-timeout-s", type=float, default=180.)
    parser.add_argument("--sensor-recorder", type=Path, action="append", default=[],
                        help="recorder executable, started as EXE RUN_DIR SCORE_DIR (repeatable)")
    parser.add_argument("--hold-s", type=float, help="recording: GNSS hold duration [simulation s]")
    parser.add_argument("--hold-release", type=Path,
                        help="recording: hold until this JSON file reports swap_event_us (sim/mission/hold_release.py)")
    parser.add_argument("--route-cutoff-s", type=float, help="end ROUTE after this many simulation seconds (tests)")
    parser.add_argument("--gnss-fallback-at-route-s", type=float,
                        help="closed-loop test: fall back to GNSS this many simulation seconds into ROUTE")
    parser.add_argument("--ev-watchdog-s", type=float,
                        help="closed-loop: fall back to GNSS when the estimator output is older than this in ROUTE")
    parser.add_argument("--initialization-timeout-s", type=float, help="closed-loop hold budget (default 90 s)")
    parser.add_argument("--route-timeout-s", type=float, help="ROUTE limit in simulation seconds (default 1200)")
    parser.add_argument("--timeout-s", type=float, default=4500., help="wall-clock limit of the whole flight")
    parser.add_argument("--ros-domain", type=int, default=124)
    parser.add_argument("--px4-root", help="PX4 source tree (default: $PX4_ROOT)")
    parser.add_argument("--px4-build", help="PX4 SITL build folder (default: $PX4_BUILD or PX4_ROOT/build/px4_sitl_default)")
    parser.add_argument("--lock-held", action="store_true", help="the caller already holds the Gazebo lock")
    opt = parser.parse_args()
    if not 360 < opt.timeout_s:
        parser.error("--timeout-s must exceed 360 s")
    if opt.mode != "recording" and (opt.hold_s is not None or opt.hold_release is not None):
        parser.error("--hold-s and --hold-release are recording options")
    if opt.hold_s is not None and (opt.hold_release is not None or not math.isfinite(opt.hold_s) or opt.hold_s < 0):
        parser.error("--hold-s must be finite, nonnegative and not combined with --hold-release")
    if opt.seed is not None and opt.seed < 0:
        parser.error("--seed must be nonnegative")
    if opt.route_cutoff_s is not None and not (math.isfinite(opt.route_cutoff_s) and opt.route_cutoff_s > 0):
        parser.error("--route-cutoff-s must be positive")

    def interrupt(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    if opt.lock_held:
        return run(opt)
    with open(os.environ.get("REGAIN_GAZEBO_LOCK", DEFAULT_LOCK), "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            return run(opt)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


if __name__ == "__main__":
    raise SystemExit(main())
