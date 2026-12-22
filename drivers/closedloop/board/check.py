#!/usr/bin/env python3
"""Check the board installation of the closed-loop host, optionally with one matcher round on a camera frame.

Without ``--frame`` it imports the shared package and the board host, checks that ``native_regain`` and
``joint_init`` are built and start, that CUDA torch is available and that the ALIKED deformable-convolution
op loads and agrees with the CPU kernel. With ``--frame JPG --pose JSON`` it also starts the flight's
matcher process for ``--route-id`` (the same code path as a flight) and sends one seed request (patch
registration, then SuperPoint + LightGlue) and one tracking request (ALIKED + LightGlue) for the frame at the
given pose. ``--pose`` is a JSON file with ``position_enu_m`` (camera centre, map ENU) and ``yaw_enu_rad``
(IMU heading), e.g. a recording's ``hold_start_ekf2.json``.

Prints one JSON report; writes nothing outside ``--out`` (default: a new folder under $REGAIN_RUNS/checks).

Python 3.6 compatible (run with the board's env36 interpreter after ``source scripts/board/env.sh``).
"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))


def check_imports():
    import regain  # noqa: F401
    from regain import catchup, config, geometry, host, joint_init, paths, rasters, surface  # noqa: F401
    from regain.filter import bootstrap, estimator, frontend, packets, session  # noqa: F401
    from regain.matching import candidates, models, projection  # noqa: F401
    import link  # noqa: F401
    import matcher  # noqa: F401
    import host as board_host  # noqa: F401
    return dict(python=sys.version.split()[0], regain=regain.__version__, methods=sorted(config.METHODS))


def check_binaries():
    from regain import paths
    report = {}
    for name in ('native_regain', 'joint_init'):
        binary = paths.binary(name)
        entry = dict(path=str(binary), executable=os.access(str(binary), os.X_OK))
        if entry['executable']:
            # Without arguments both print their usage and exit non-zero; a missing library fails to load (127).
            result = subprocess.run([str(binary)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=20)
            entry.update(returncode=result.returncode, loads=result.returncode not in (126, 127),
                         output=result.stdout.decode(errors='replace').strip().splitlines()[:2])
        report[name] = entry
    return report


def check_torch():
    import torch
    from regain import paths
    from torchvision.ops import deform_conv2d
    library = paths.build() / 'lib' / 'deform_conv2d_cuda.so'
    report = dict(torch=torch.__version__, cuda=torch.version.cuda, cuda_available=torch.cuda.is_available(),
                  aliked_op=str(library), aliked_op_present=library.is_file())
    if library.is_file() and torch.cuda.is_available():
        torch.manual_seed(0)
        x, weight = torch.randn(1, 2, 12, 12), torch.randn(3, 2, 3, 3)
        offset, mask = torch.rand(1, 18, 10, 10) - .5, torch.rand(1, 9, 10, 10)
        with torch.no_grad():
            reference = deform_conv2d(x, offset, weight, mask=mask)
            torch.ops.load_library(str(library))
            device = deform_conv2d(x.cuda(), offset.cuda(), weight.cuda(), mask=mask.cuda()).cpu()
        report['aliked_op_max_difference'] = float((device - reference).abs().max())
    return report


def check_matchers(args, out):
    import cv2
    import numpy as np
    from regain import config
    from regain.geometry import rotation_z
    from regain.recording import recording_calibration
    import host as board_host
    import matcher

    camera = config.read_json(ROOT / 'configs' / 'regain' / 'c270_camera.json')
    bgr = cv2.imread(str(args.frame), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError('unreadable frame ' + str(args.frame))
    height, width = bgr.shape[:2]
    fx = (width / 2.) / math.tan(math.radians(args.horizontal_fov_deg) / 2.)
    info = dict(k=[fx, 0., width / 2., 0., fx, height / 2., 0., 0., 1.], width=width, height=height, d=[0.] * 5)
    route = board_host.regain_route(args.route_id)
    filter_settings = config.read_json(ROOT / 'configs' / 'regain' / 'filter.json')
    calibration = dict(recording_calibration(info, camera), fi_max_dist=route['feature_depth_m'],
                       map_prior_sigma_m=filter_settings['map_prior_sigma_m'])
    flight = dict(calibration=calibration, flight_height_m=args.flight_height_m, link=dict(preload_cuda=True))
    pose = json.loads(args.pose.read_text())
    centre = [float(v) for v in pose['position_enu_m']]
    rotation = rotation_z(float(pose['yaw_enu_rad'])) @ np.asarray(camera['T_cam_imu'], float)[:3, :3].T
    started = time.monotonic()
    process, conn, ready = board_host.start_matcher(board_host.matcher_settings(flight, route, out, args.device), 300)
    rows = []
    client = matcher.MatcherClient(conn, 120, rows.append)
    report = dict(matcher_ready_wall_s=time.monotonic() - started, matcher=ready)
    try:
        for index, mode in enumerate(('seed', 'track')):
            job = dict(mode=mode, frame=index, time=float(index), capture_s=float(index), frame_id=index,
                       camera_center_enu_m=centre, R_CtoE=rotation.ravel().tolist(), agl_hint=None, recovery=False,
                       bgr=bgr)
            t0 = time.monotonic()
            reply = client.seed(job) if mode == 'seed' else client.track(job)
            elapsed = time.monotonic() - t0
            if mode == 'seed':
                report['seed'] = dict(round_trip_s=elapsed, accepted=bool(reply.get('accepted')),
                                      inliers=reply.get('inliers'), reason=reply.get('reason'),
                                      compute_s=reply.get('compute_s'))
            else:
                best = max(reply.get('candidates') or [dict(inliers=0)], key=lambda c: c['inliers'])
                report['track'] = dict(round_trip_s=elapsed, status=reply.get('status'), reason=reply.get('reason'),
                                       num_matches=reply.get('num_matches'), candidates=len(reply.get('candidates') or []),
                                       best_inliers=best['inliers'], best_delta_enu=best.get('delta_enu'),
                                       compute_s=reply.get('compute_s'), inference_s=reply.get('inference_s'))
        report['matcher_errors'] = rows
    finally:
        client.close(process)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--frame', type=Path, help='camera JPEG for one matcher round')
    parser.add_argument('--pose', type=Path, help='JSON with position_enu_m and yaw_enu_rad of the frame')
    parser.add_argument('--route-id', default='campus_gis_8192_scurve_r1', help='simulation route ID (map region)')
    parser.add_argument('--flight-height-m', type=float, default=80.)
    parser.add_argument('--horizontal-fov-deg', type=float, default=48.808874951732385,
                        help='pinhole camera of the frame (default: the C270 profile)')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--out', type=Path, help='new output folder (default $REGAIN_RUNS/checks/<time>)')
    args = parser.parse_args(argv)
    report = dict(imports=check_imports(), binaries=check_binaries())
    out = None
    if args.frame is not None:
        # Before this process touches CUDA: the matcher process needs the board's memory.
        if args.pose is None:
            parser.error('--frame needs --pose')
        from regain import paths
        out = args.out or paths.runs() / 'checks' / time.strftime('%Y%m%d-%H%M%S')
        out.mkdir(parents=True, exist_ok=False)
        report['matchers'] = check_matchers(args, out)
    report['torch'] = check_torch()
    if out is not None:
        (out / 'check.json').write_text(json.dumps(report, indent=2, default=str) + '\n')
    print(json.dumps(report, indent=2, default=str))
    binaries = report['binaries']
    ok = (all(entry.get('loads') for entry in binaries.values()) and report['torch']['cuda_available']
          and report['torch'].get('aliked_op_max_difference', 1.) < 1e-4)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
