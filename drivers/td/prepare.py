#!/usr/bin/env python3
"""Prepare one AerialVL TD record for drivers/td/replay.py: export the ROS bag, then write the replay bundle.

Inputs (defaults under ``$REGAIN_DATA/aerialvl/sources``): ``bags/TD_XX_processed.bag``, the Kalibr calibration of the
platform (``calibration/kalibr_imucam_chain.yaml``, ``kalibr_imu_chain.yaml``), the AerialVL raw satellite image
(``satellite/@map@<lon_left>@<lat_top>@<lon_right>@<lat_bottom>@.tif``) and the Copernicus GLO-30 DEM tile (``dem/``).

Outputs in ``$REGAIN_DATA/aerialvl/<record>`` (or ``--out``):

``export/``
    frames/*.jpg and frames.csv (undistorted with the Kalibr K and zero distortion, resized by ``--scale`` with
    INTER_AREA, K scaled with the pixel-centre convention; ``receipt_s`` = bag receive time), imu.csv, calibration.json,
    camera_info.json, gnss_enu.csv and pose_stream.csv (start and evaluation only), evaluation_camera_gt.csv,
    geodata.json, source.json, dop_025m.tif (satellite image reprojected to 0.25 m) and dsm_050m.tif (DEM, 0.5 m nodes).
``bundle/``
    bundle.json, frames.json, imu.npy, phases.json, seed.json, worker_config.json, calibration.json, camera_info.json.

Local frame: transverse Mercator (WGS84, k0=1) centred on the GNSS centroid of the record; raster x = east + 500000,
y = north + 1000000, DSM value = up + 1000. Time: sensor header stamps minus a fixed integer epoch offset. The estimator
receives one GNSS position and the PX4 yaw at the first frame and nothing else from the reference; the GNSS and pose
streams are kept for scoring.

The flight height of the matcher is the median GNSS height above the DEM, and the VIO feature depth limit is 250 m or
the camera axis depth at 15 deg tilt and the maximum height, rounded up to 25 m.
"""
import argparse, csv, glob, json, math, sys, time, os
from pathlib import Path
import numpy as np
import cv2
import rasterio
from rasterio.windows import Window
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation, Slerp
from rosbags.rosbag1 import Reader
from rosbags.typesys import get_typestore, Stores, get_types_from_msg

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from regain import paths  # noqa: E402

TILT_DEG, DEPTH_DEFAULT_M, DEPTH_STEP_M = 15., 250., 25.

# ----------------------------------------------------------------------------- WGS84 / TM
A_WGS, F_WGS = 6378137.0, 1 / 298.257223563
E2 = F_WGS * (2 - F_WGS)


class TransverseMercator:
    """Krüger series (Karney 2011 coefficients), k0=1, origin at (lat0, lon0); errors < 1 nm here."""

    def __init__(self, lat0, lon0, false_e=0.0, false_n=0.0):
        n = F_WGS / (2 - F_WGS)
        self.lat0, self.lon0, self.fe, self.fn = lat0, lon0, false_e, false_n
        self.A = A_WGS / (1 + n) * (1 + n ** 2 / 4 + n ** 4 / 64 + n ** 6 / 256)
        self.alpha = [n / 2 - 2 * n ** 2 / 3 + 5 * n ** 3 / 16 + 41 * n ** 4 / 180 - 127 * n ** 5 / 288 + 7891 * n ** 6 / 37800,
                      13 * n ** 2 / 48 - 3 * n ** 3 / 5 + 557 * n ** 4 / 1440 + 281 * n ** 5 / 630 - 1983433 * n ** 6 / 1935360,
                      61 * n ** 3 / 240 - 103 * n ** 4 / 140 + 15061 * n ** 5 / 26880 + 167603 * n ** 6 / 181440,
                      49561 * n ** 4 / 161280 - 179 * n ** 5 / 168 + 6601661 * n ** 6 / 7257600,
                      34729 * n ** 5 / 80640 - 3418889 * n ** 6 / 1995840,
                      212378941 * n ** 6 / 319334400]
        self.beta = [n / 2 - 2 * n ** 2 / 3 + 37 * n ** 3 / 96 - n ** 4 / 360 - 81 * n ** 5 / 512 + 96199 * n ** 6 / 604800,
                     n ** 2 / 48 + n ** 3 / 15 - 437 * n ** 4 / 1440 + 46 * n ** 5 / 105 - 1118711 * n ** 6 / 3870720,
                     17 * n ** 3 / 480 - 37 * n ** 4 / 840 - 209 * n ** 5 / 4480 + 5569 * n ** 6 / 90720,
                     4397 * n ** 4 / 161280 - 11 * n ** 5 / 504 - 830251 * n ** 6 / 7257600,
                     4583 * n ** 5 / 161280 - 108847 * n ** 6 / 3991680,
                     20648693 * n ** 6 / 638668800]
        self.delta = [2 * n - 2 * n ** 2 / 3 - 2 * n ** 3 + 116 * n ** 4 / 45 + 26 * n ** 5 / 45 - 2854 * n ** 6 / 675,
                      7 * n ** 2 / 3 - 8 * n ** 3 / 5 - 227 * n ** 4 / 45 + 2704 * n ** 5 / 315 + 2323 * n ** 6 / 945,
                      56 * n ** 3 / 15 - 136 * n ** 4 / 35 - 1262 * n ** 5 / 105 + 73814 * n ** 6 / 2835,
                      4279 * n ** 4 / 630 - 332 * n ** 5 / 35 - 399572 * n ** 6 / 14175,
                      4174 * n ** 5 / 315 - 144838 * n ** 6 / 6237,
                      601676 * n ** 6 / 22275]
        self.n0 = self._forward_raw(np.array([lat0]), np.array([lon0]))[1][0]

    def _forward_raw(self, lat, lon):
        e = np.sqrt(E2)
        phi = np.radians(lat); lam = np.radians(lon - self.lon0)
        s = np.sin(phi)
        t = np.sinh(np.arctanh(s) - e * np.arctanh(e * s))
        xi0 = np.arctan2(t, np.cos(lam)); eta0 = np.arctanh(np.sin(lam) / np.sqrt(1 + t ** 2))
        xi, eta = xi0.copy(), eta0.copy()
        for j, a in enumerate(self.alpha, 1):
            xi = xi + a * np.sin(2 * j * xi0) * np.cosh(2 * j * eta0)
            eta = eta + a * np.cos(2 * j * xi0) * np.sinh(2 * j * eta0)
        return self.A * eta, self.A * xi

    def forward(self, lat, lon):
        """lat/lon degrees -> (east_m, north_m) relative to the origin, plus false easting/northing."""
        e, n = self._forward_raw(np.asarray(lat, float), np.asarray(lon, float))
        return e + self.fe, n - self.n0 + self.fn

    def inverse(self, east, north):
        xi = (np.asarray(north, float) - self.fn + self.n0) / self.A; eta = (np.asarray(east, float) - self.fe) / self.A
        xi0, eta0 = xi.copy(), eta.copy()
        for j, b in enumerate(self.beta, 1):
            xi0 = xi0 - b * np.sin(2 * j * xi) * np.cosh(2 * j * eta)
            eta0 = eta0 - b * np.cos(2 * j * xi) * np.sinh(2 * j * eta)
        chi = np.arcsin(np.sin(xi0) / np.cosh(eta0))
        phi = chi.copy()
        for j, d in enumerate(self.delta, 1):
            phi = phi + d * np.sin(2 * j * chi)
        lam = np.arctan2(np.sinh(eta0), np.cos(xi0))
        return np.degrees(phi), self.lon0 + np.degrees(lam)

    def wkt(self, label='TD'):
        return ('PROJCS["' + label + ' local TM",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],'
                'AUTHORITY["EPSG","6326"]],PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],'
                'AUTHORITY["EPSG","4326"]],PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",%.12f],PARAMETER["central_meridian",%.12f],'
                'PARAMETER["scale_factor",1],PARAMETER["false_easting",%g],PARAMETER["false_northing",%g],UNIT["metre",1,AUTHORITY["EPSG","9001"]],'
                'AXIS["Easting",EAST],AXIS["Northing",NORTH]]' % (self.lat0, self.lon0, self.fe, self.fn))


def geodetic_to_ecef(lat, lon, h):
    phi, lam = np.radians(lat), np.radians(lon)
    N = A_WGS / np.sqrt(1 - E2 * np.sin(phi) ** 2)
    return np.column_stack([(N + h) * np.cos(phi) * np.cos(lam), (N + h) * np.cos(phi) * np.sin(lam), (N * (1 - E2) + h) * np.sin(phi)])


def ecef_to_enu(xyz, lat0, lon0, h0):
    phi, lam = np.radians(lat0), np.radians(lon0)
    R = np.array([[-np.sin(lam), np.cos(lam), 0], [-np.sin(phi) * np.cos(lam), -np.sin(phi) * np.sin(lam), np.cos(phi)],
                  [np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)]])
    return (xyz - geodetic_to_ecef(lat0, lon0, h0)) @ R.T


def normal_gravity(lat_deg, h_m):
    """WGS84 normal gravity (Somigliana, 1980 constants) with free-air correction."""
    s2 = np.sin(np.radians(lat_deg)) ** 2
    return 9.780327 * (1 + 0.0053024 * s2 - 0.0000058 * np.sin(2 * np.radians(lat_deg)) ** 2) - 3.086e-6 * h_m


def load_yaml_matrix(path, key):
    """Minimal parser for the Kalibr yaml lists (the venv has PyYAML too, but %YAML:1.0 header trips it)."""
    import yaml
    text = Path(path).read_text().replace('%YAML:1.0', '')
    return yaml.safe_load(text)


def dedupe_stream(t, values):
    """Keep the first sample of each distinct value (the bag republishes a 5 Hz GNSS / 20 Hz pose stream at 235 Hz)."""
    change = np.r_[True, np.any(np.diff(values, axis=0) != 0, axis=1)]
    return t[change], values[change]


def export_record(a, out):
    """Export the bag ``a.bag`` into ``out`` (frames, IMU, calibration, GNSS/pose streams, map rasters)."""
    (out / 'frames').mkdir(parents=True, exist_ok=False)
    # ------------------------------------------------------------------ calibration
    cam = load_yaml_matrix(Path(a.calib_dir) / 'kalibr_imucam_chain.yaml', 'cam0')['cam0']
    imu_cal = load_yaml_matrix(Path(a.calib_dir) / 'kalibr_imu_chain.yaml', 'imu0')['imu0']
    fu, fv, cu, cv = cam['intrinsics']; W, H = cam['resolution']
    K = np.array([[fu, 0, cu], [0, fv, cv], [0, 0, 1.0]]); D = np.array(cam['distortion_coeffs'], float)
    T_cam_imu = np.array(cam['T_cam_imu'], float)
    assert cam['distortion_model'] == 'radtan' and cam['camera_model'] == 'pinhole'
    map1, map2 = cv2.initUndistortRectifyMap(K, D, None, K, (W, H), cv2.CV_32FC1)
    Wo, Ho = int(round(W * a.scale)), int(round(H * a.scale))   # output size and intrinsics (pixel-centre convention)
    fo, fvo, co, cvo = fu * a.scale, fv * a.scale, (cu + 0.5) * a.scale - 0.5, (cv + 0.5) * a.scale - 0.5
    noise = {k: float(imu_cal[k]) for k in ['accelerometer_noise_density', 'accelerometer_random_walk', 'gyroscope_noise_density', 'gyroscope_random_walk']}
    commented = {'accelerometer_noise_density': 0.008014723010274465, 'accelerometer_random_walk': 0.00011829746649760812,
                 'gyroscope_noise_density': 0.0072653692482922486, 'gyroscope_random_walk': 7.553397982639002e-05}

    # ------------------------------------------------------------------ bag scan
    ts = get_typestore(Stores.ROS1_NOETIC)
    topics = {'/camera_array/cam0/image_raw/compressed': 'cam', '/imu/data': 'imu', '/mavros/global_position/global': 'gps',
              '/mavros/local_position/pose': 'pose', '/gnss/data': 'gpgga', '/bwRad_tf350': 'radar'}
    imu = []; gps = []; pose = []; gpgga = []; radar = []; frames = []
    with Reader(Path(a.bag)) as r:
        bag_start = r.start_time
        epoch = a.epoch_offset if a.epoch_offset is not None else int(bag_start // 10 ** 9)
        t_lo = bag_start + int((a.t_start - 3) * 1e9); t_hi = min(bag_start + int((a.t_end + 3) * 1e9), r.end_time)
        for c in r.connections:
            if c.topic in ('/gnss/data', '/bwRad_tf350'):
                try: ts.register(get_types_from_msg(c.msgdef.data if hasattr(c.msgdef, 'data') else c.msgdef[1], c.msgtype))
                except Exception as e: print('custom type registration failed', c.topic, repr(e), flush=True)
        cons = [c for c in r.connections if c.topic in topics]
        fid = 0
        for c, t, raw in r.messages(connections=cons, start=t_lo, stop=t_hi):
            kind = topics[c.topic]
            if kind == 'cam':
                seq, sec, nsec = np.frombuffer(raw[:12], dtype='<u4'); st = (int(sec) - epoch) + int(nsec) * 1e-9
                if a.t_start <= (int(sec) * 10 ** 9 + int(nsec) - bag_start) * 1e-9 <= a.t_end:
                    m = ts.deserialize_ros1(raw, c.msgtype)
                    im = cv2.imdecode(np.frombuffer(m.data, np.uint8), cv2.IMREAD_COLOR)
                    if im is None or im.shape[:2] != (H, W): raise RuntimeError('decode/size %s' % str(None if im is None else im.shape))
                    und = cv2.remap(im, map1, map2, cv2.INTER_LINEAR)
                    if (Wo, Ho) != (W, H): und = cv2.resize(und, (Wo, Ho), interpolation=cv2.INTER_AREA)
                    name = 'frames/%06d.jpg' % fid
                    cv2.imwrite(str(out / name), und, [cv2.IMWRITE_JPEG_QUALITY, a.jpeg_quality])
                    frames.append((st, name, int(seq), int(sec), int(nsec), t)); fid += 1
                    if fid % 200 == 0: print('frames', fid, flush=True)
                continue
            try: m = ts.deserialize_ros1(raw, c.msgtype)
            except Exception as e:
                if kind in ('gpgga', 'radar'): continue
                raise
            h = m.header.stamp; st = (int(h.sec) - epoch) + int(h.nanosec) * 1e-9
            if kind == 'imu':   # last column: bag receive time (s, same epoch)
                w = m.angular_velocity; ac = m.linear_acceleration; imu.append([st, w.x, w.y, w.z, ac.x, ac.y, ac.z, t * 1e-9 - epoch])
            elif kind == 'gps': gps.append([st, m.latitude, m.longitude, m.altitude])
            elif kind == 'pose':
                p = m.pose.position; q = m.pose.orientation; pose.append([st, p.x, p.y, p.z, q.x, q.y, q.z, q.w])
            elif kind == 'gpgga': gpgga.append([st, m.latitude, m.longitude, m.altitude, m.geiod, m.satelliteNum, m.HDOP, m.GPSstatus])
            elif kind == 'radar': radar.append([st, m.distance * 0.01, m.intensity])
    imu = np.array(imu); gps = np.array(gps); pose = np.array(pose); gpgga = np.array(gpgga); radar = np.array(radar)
    if len(frames) < 2: raise RuntimeError('no frames in window')
    tf = np.array([f[0] for f in frames])
    assert np.all(np.diff(tf) > 0) and np.all(np.diff(imu[:, 0]) > 0)
    # IMU: from 1 s before the first frame to 1 s after the last frame
    keep = (imu[:, 0] >= tf[0] - 1.0) & (imu[:, 0] <= tf[-1] + 1.0); imu = imu[keep]
    with (out / 'frames.csv').open('w') as f:   # receipt_s = bag receive time
        w = csv.writer(f); w.writerow(['timestamp', 'file', 'receipt_s'])
        for st, name, seq, sec, nsec, tb in frames: w.writerow(['%.6f' % st, name, '%.6f' % (tb * 1e-9 - epoch)])
    with (out / 'imu.csv').open('w') as f:
        w = csv.writer(f); w.writerow(['timestamp', 'wx', 'wy', 'wz', 'ax', 'ay', 'az', 'receipt_s'])
        for row in imu: w.writerow(['%.9f' % row[0]] + ['%.10g' % v for v in row[1:7]] + ['%.6f' % row[7]])
    print('frames', len(frames), 'imu', len(imu), 'gps', len(gps), 'pose', len(pose), 'gpgga', len(gpgga), 'radar', len(radar), flush=True)

    # ------------------------------------------------------------------ local frame
    tg, g = dedupe_stream(gps[:, 0], gps[:, 1:4])
    win = (tg >= tf[0] - 1) & (tg <= tf[-1] + 1)
    lat0 = float(np.round(g[win, 0].mean(), 6)); lon0 = float(np.round(g[win, 1].mean(), 6))
    tm = TransverseMercator(lat0, lon0, 0.0, 0.0)
    # self-checks: forward/inverse round trip and ECEF tangent-plane agreement
    chk_lat = lat0 + np.linspace(-0.01, 0.01, 7); chk_lon = lon0 + np.linspace(-0.015, 0.015, 7)
    e_tm, n_tm = tm.forward(chk_lat, chk_lon); lat_b, lon_b = tm.inverse(e_tm, n_tm)
    roundtrip_m = float(np.max(np.hypot((lat_b - chk_lat) * 111320, (lon_b - chk_lon) * 111320 * np.cos(np.radians(lat0)))))
    enu = ecef_to_enu(geodetic_to_ecef(chk_lat, chk_lon, 0.0), lat0, lon0, 0.0)
    tangent_diff_m = float(np.max(np.hypot(enu[:, 0] - e_tm, enu[:, 1] - n_tm)))
    print('TM checks: roundtrip %.3e m, tangent-plane difference %.3e m over +-1.4 km' % (roundtrip_m, tangent_diff_m), flush=True)
    assert roundtrip_m < 1e-6 and tangent_diff_m < 0.01

    # ------------------------------------------------------------------ ground truth at frame times
    lat_f = np.interp(tf, tg, g[:, 0]); lon_f = np.interp(tf, tg, g[:, 1]); alt_f = np.interp(tf, tg, g[:, 2])
    e_f, n_f = tm.forward(lat_f, lon_f)
    tp, pq = dedupe_stream(pose[:, 0], pose[:, 1:8])
    rot = Rotation.from_quat(pq[:, 3:7]); slerp = Slerp(tp, rot)
    tfc = np.clip(tf, tp[0], tp[-1]); R_BtoE = slerp(tfc).as_matrix()
    R_ItoC = T_cam_imu[:3, :3]; p_IinC = T_cam_imu[:3, 3]; p_CinI = -R_ItoC.T @ p_IinC
    p_body = np.column_stack([e_f, n_f, alt_f])
    p_cam = p_body + np.einsum('nij,j->ni', R_BtoE, p_CinI)
    q_cam = Rotation.from_matrix(np.einsum('nij,kj->nik', R_BtoE, R_ItoC)).as_quat()  # R_CtoE = R_BtoE R_ItoC^T (Hamilton xyzw)
    # whole GNSS stream (5 Hz, deduplicated) and PX4 orientation stream in the local frame, for evaluation and the start
    e_g, n_g = tm.forward(g[:, 0], g[:, 1])
    with (out / 'gnss_enu.csv').open('w') as f:
        w = csv.writer(f); w.writerow(['timestamp', 'east_m', 'north_m', 'up_m', 'lat', 'lon'])
        for i in range(len(tg)): w.writerow(['%.6f' % tg[i], '%.4f' % e_g[i], '%.4f' % n_g[i], '%.4f' % g[i, 2], '%.9f' % g[i, 0], '%.9f' % g[i, 1]])
    with (out / 'pose_stream.csv').open('w') as f:
        w = csv.writer(f); w.writerow(['timestamp', 'qx', 'qy', 'qz', 'qw'])
        for i in range(len(tp)): w.writerow(['%.6f' % tp[i]] + ['%.9f' % v for v in pq[i, 3:7]])
    with (out / 'evaluation_camera_gt.csv').open('w') as f:
        w = csv.writer(f); w.writerow(['frame_id', 'file', 'source_frame', 'timestamp_us', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw'])
        for i, (st, name, seq, sec, nsec, tb) in enumerate(frames):
            w.writerow([i, name.split('/')[-1], '%s:cam0:seq%d' % (Path(a.bag).name, seq), int(round(st * 1e6)), *['%.6f' % v for v in p_cam[i]], *['%.9f' % v for v in q_cam[i]]])
    # vertical datum evidence inside the window: MAVROS alt vs GPGGA MSL altitude and geoid separation; radar + DEM
    dem = rasterio.open(a.dem); T = dem.transform; dem_tags = dem.tags()
    def dem_sample(lat, lon, arr, window_off=(0, 0)):
        col = (lon - T.c) / T.a - 0.5 - window_off[0]; row = (lat - T.f) / T.e - 0.5 - window_off[1]
        return map_coordinates(arr, [row, col], order=1, mode='nearest')
    evidence = {}
    if len(gpgga):
        gw = (gpgga[:, 0] >= tf[0]) & (gpgga[:, 0] <= tf[-1])
        alt_m = np.interp(gpgga[gw, 0], tg, g[:, 2])
        evidence['mavros_alt_minus_gpgga_altitude_m'] = {'median': float(np.median(alt_m - gpgga[gw, 3])), 'max_abs': float(np.max(np.abs(alt_m - gpgga[gw, 3])))}
        evidence['gpgga_geoid_separation_m'] = {'min': float(gpgga[gw, 4].min()), 'max': float(gpgga[gw, 4].max())}
        evidence['gpgga_satellites'] = {'min': int(gpgga[gw, 5].min()), 'max': int(gpgga[gw, 5].max())}; evidence['gpgga_hdop'] = {'min': float(gpgga[gw, 6].min()), 'max': float(gpgga[gw, 6].max())}
        evidence['gpgga_fix_quality_values'] = sorted(set(int(v) for v in gpgga[gw, 7]))
    if len(radar):
        rw = (radar[:, 0] >= tf[0]) & (radar[:, 0] <= tf[-1]) & (radar[:, 1] < 349.0)
        big = dem.read(1)
        hr = dem_sample(np.interp(radar[rw, 0], tg, g[:, 0]), np.interp(radar[rw, 0], tg, g[:, 1]), big)
        res = np.interp(radar[rw, 0], tg, g[:, 2]) - hr - radar[rw, 1]
        evidence['mavros_alt_minus_dem_minus_radar_m'] = {'median': float(np.median(res)), 'p5': float(np.percentile(res, 5)), 'p95': float(np.percentile(res, 95)), 'n': int(rw.sum())}
        evidence['radar_agl_m'] = {'median': float(np.median(radar[rw, 1])), 'min': float(radar[rw, 1].min()), 'max': float(radar[rw, 1].max())}
        del big
    print('vertical datum evidence', json.dumps(evidence), flush=True)

    # ------------------------------------------------------------------ map rasters
    M = a.margin_m
    e_lo = np.floor((e_f.min() - M) / 0.5) * 0.5; e_hi = np.ceil((e_f.max() + M) / 0.5) * 0.5
    n_lo = np.floor((n_f.min() - M) / 0.5) * 0.5; n_hi = np.ceil((n_f.max() + M) / 0.5) * 0.5
    gsd = 0.25; cols = int(round((e_hi - e_lo) / gsd)); rows = int(round((n_hi - n_lo) / gsd))
    dop_gt = [e_lo + 500000.0, gsd, 0.0, n_hi + 1000000.0, 0.0, -gsd]
    # pixel centres -> lat/lon -> source pixel (source pixels are areas; corner coordinates from the file name)
    name = Path(a.sat).name.split('@'); lonL, latT, lonR, latB = [float(v) for v in name[2:6]]
    src = rasterio.open(a.sat); SW, SH = src.width, src.height; dlon = (lonR - lonL) / SW; dlat = (latT - latB) / SH
    ce = e_lo + (np.arange(cols) + 0.5) * gsd; cn = n_hi - (np.arange(rows) + 0.5) * gsd
    EE, NN = np.meshgrid(ce, cn); lat_g, lon_g = tm.inverse(EE.ravel(), NN.ravel())
    sx = ((lon_g - lonL) / dlon - 0.5).reshape(rows, cols); sy = ((latT - lat_g) / dlat - 0.5).reshape(rows, cols)
    x0, x1 = int(np.floor(sx.min())) - 2, int(np.ceil(sx.max())) + 3; y0, y1 = int(np.floor(sy.min())) - 2, int(np.ceil(sy.max())) + 3
    if x0 < 0 or y0 < 0 or x1 > SW or y1 > SH: raise RuntimeError('map window leaves the satellite image: %s' % str((x0, y0, x1, y1)))
    srcim = src.read([1, 2, 3], window=Window(x0, y0, x1 - x0, y1 - y0)).transpose(1, 2, 0).copy()  # RGB kept
    dop = cv2.remap(srcim, (sx - x0).astype(np.float32), (sy - y0).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); del srcim
    from rasterio.transform import Affine
    with rasterio.open(out / 'dop_025m.tif', 'w', driver='GTiff', width=cols, height=rows, count=3, dtype='uint8',
                       transform=Affine(dop_gt[1], 0.0, dop_gt[0], 0.0, dop_gt[5], dop_gt[3]), tiled=True, compress='deflate') as dst:
        dst.write(dop.transpose(2, 0, 1))   # georeferenced GeoTIFF (bands R, G, B) for rasterio readers
    # DSM 0.5 m, node semantics: value at transform*(col,row), bilinear from the 30 m DEM (EGM2008 orthometric) + 1000
    dcols = int(round((e_hi - e_lo) / 0.5)) + 1; drows = int(round((n_hi - n_lo) / 0.5)) + 1
    dsm_gt = [e_lo + 500000.0, 0.5, 0.0, n_hi + 1000000.0, 0.0, -0.5]
    de = e_lo + np.arange(dcols) * 0.5; dn = n_hi - np.arange(drows) * 0.5
    DE, DN = np.meshgrid(de, dn); dlat_g, dlon_g = tm.inverse(DE.ravel(), DN.ravel())
    dcol = (dlon_g - T.c) / T.a - 0.5; drow = (dlat_g - T.f) / T.e - 0.5
    wx0, wx1 = int(np.floor(dcol.min())) - 1, int(np.ceil(dcol.max())) + 2; wy0, wy1 = int(np.floor(drow.min())) - 1, int(np.ceil(drow.max())) + 2
    sub = dem.read(1, window=Window(wx0, wy0, wx1 - wx0, wy1 - wy0)).astype(np.float64)
    if not np.isfinite(sub).all() or (dem.nodata is not None and (sub == dem.nodata).any()): raise RuntimeError('DEM nodata in window')
    up = map_coordinates(sub, [drow - wy0, dcol - wx0], order=1, mode='nearest').reshape(drows, dcols)
    dsm = (up + 1000.0).astype(np.float32)
    with rasterio.open(out / 'dsm_050m.tif', 'w', driver='GTiff', width=dcols, height=drows, count=1, dtype='float32',
                       transform=Affine(0.5, 0.0, dsm_gt[0], 0.0, -0.5, dsm_gt[3]), tiled=True, compress='deflate') as dst:
        dst.write(dsm[None])   # node semantics: the matcher reads it with height_sample_offset_pixels 0
    # GT-vs-map consistency: camera height above the DEM under the trajectory
    agl = alt_f - map_coordinates(sub, [(lat_f - T.f) / T.e - 0.5 - wy0, (lon_f - T.c) / T.a - 0.5 - wx0], order=1, mode='nearest')
    print('dop', dop.shape, 'dsm', dsm.shape, 'up range', float(up.min()), float(up.max()), 'GT height above DEM median', float(np.median(agl)), flush=True)

    # ------------------------------------------------------------------ calibration.json / native_config.txt / geodata.json
    g0 = float(normal_gravity(lat0, float(np.median(alt_f))))
    calib = {'fx': fo, 'fy': fvo, 'cx': co, 'cy': cvo, 'width': Wo, 'height': Ho, 'fi_max_dist': float(a.max_depth),
             'scale_from_source': a.scale, 'source_intrinsics': {'fx': fu, 'fy': fv, 'cx': cu, 'cy': cv, 'width': W, 'height': H},
             'T_cam_imu': T_cam_imu.tolist(), 'time_offset': 0.0,
             'distortion': {'model': 'none (frames undistorted with the Kalibr radtan coefficients, K kept as output intrinsics)', 'source_radtan': D.tolist()},
             'imu_noise': noise, 'imu_noise_commented_alternative': commented, 'imu_rate_hz': float(imu_cal['update_rate']),
             'gravity_m_s2': g0, 'gravity_note': 'WGS84 normal gravity at lat0 and the window altitude (Somigliana + free-air); Gazebo binary used 9.8066',
             'map_prior_sigma_m': list(a.map_sigma), 'map_prior_note': 'GeoVINS V3 value kept although the elevation source is a 30 m DEM',
             'source': 'kalibr_imucam_chain.yaml / kalibr_imu_chain.yaml, see SOURCE.md'}
    (out / 'calibration.json').write_text(json.dumps(calib, indent=2))
    camera_info = {'width': Wo, 'height': Ho, 'distortion_model': 'plumb_bob', 'd': [0.0] * 5,   # the replay checks it against calibration.json
                   'k': [fo, 0.0, co, 0.0, fvo, cvo, 0.0, 0.0, 1.0]}
    (out / 'camera_info.json').write_text(json.dumps(camera_info, indent=2))
    geodata = {'schema_version': 1, 'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'region': '%s (AerialVL, Shandong; %s)' % (a.label, Path(a.bag).name),
               'sources': {'dop': a.sat, 'dsm': a.dem, 'dop_corners_lonlat': {'lon_left': lonL, 'lat_top': latT, 'lon_right': lonR, 'lat_bottom': latB, 'source_pixels': [SW, SH]},
                           'dsm_note': 'Copernicus GLO-30 public DEM (1 arcsec, EGM2008 orthometric), bilinear resample; NOT the DSM of the GeoVINS paper', 'dem_tags': dem_tags},
               'map_enu_to_raster': {'x': 'east_m + 500000.0', 'y': 'north_m + 1000000.0', 'z': 'up_m + 1000.0'},
               'crs': {'wkt': tm.wkt(a.label), 'note': 'transverse Mercator (Kruger series, k0=1) centred on the GNSS centroid of the exported span; implemented in drivers/td/prepare.py, checked against ECEF tangent plane (%.2e m) and round trip (%.2e m)' % (tangent_diff_m, roundtrip_m),
                       'origin_lat': lat0, 'origin_lon': lon0},
               'time': {'epoch_offset_s': epoch, 'note': 'all timestamps are sensor header stamps minus epoch_offset_s (seconds); camera header stamps lead bag receive time by ~41 ms, IMU header stamps are used as-is, Kalibr timeshift 0'},
               'vertical_datum': {'gt_up': 'MAVROS /mavros/global_position/global altitude, which equals the NMEA GPGGA MSL altitude field of the NovAtel receiver (orthometric, receiver geoid separation 6.2-6.3 m); treated as orthometric',
                                  'dsm_up': 'EGM2008 orthometric (Copernicus)', 'evidence': evidence,
                                  'note': 'The brief described the MAVROS altitude as ellipsoidal; the bag shows it is identical to the GPGGA MSL field and radar+DEM agree within about 1 m. Residual datum difference (receiver geoid vs EGM2008) is of order <= 1 m and is not corrected.'},
               'dop': {'source_kind': 'aerialvl_raw_satellite_imagery_reprojected', 'gsd_m': gsd, 'geotransform': dop_gt, 'pixel_semantics': 'area', 'size': [cols, rows]},
               'dsm': {'gsd_m': 0.5, 'geotransform': dsm_gt, 'pixel_semantics': 'node value at transform*(col,row); read with height_sample_offset_pixels 0', 'up_range_m': [float(up.min()), float(up.max())], 'size': [dcols, drows]},
               'window': {'t_start_rel_bag_s': a.t_start, 't_end_rel_bag_s': a.t_end, 'first_frame_s': float(tf[0]), 'last_frame_s': float(tf[-1]), 'frames': len(frames),
                          'margin_m': M, 'gt_height_above_dem_median_m': float(np.median(agl)), 'gt_horizontal_extent_m': [float(e_f.min()), float(e_f.max()), float(n_f.min()), float(n_f.max())]},
               'gt_orientation': {'source': '/mavros/local_position/pose (PX4 ENU/FLU), slerp at frame times; PX4 body frame assumed to coincide with the Xsens IMU frame only for this GT orientation (used only for the 0.1 m lever arm); Xsens AHRS yaw differs from PX4 yaw by about -9 deg over the recording'},
               'gnss': {'source': '/mavros/global_position/global, identical to /gnss/data GPGGA (NovAtel single-point, README: 1.5 m RMS); 5 Hz values held at 235 Hz, deduplicated then linearly interpolated; antenna-IMU lever arm unknown and ignored'}}
    (out / 'geodata.json').write_text(json.dumps(geodata, indent=2))
    (out / 'source.json').write_text(json.dumps({'bag': a.bag, 'frames': len(frames), 'imu_count': len(imu), 'interval': [float(tf[0]), float(tf[-1])], 'epoch_offset_s': epoch,
                                                 'GT_use': 'evaluation only', 'undistortion': 'cv2.initUndistortRectifyMap(K, radtan, K) + INTER_LINEAR, JPEG q%d' % a.jpeg_quality}, indent=2))
    print('export done', flush=True)


def flight_settings(ex):
    """Matcher flight height (median height above the DEM) and VIO feature depth limit of an export."""
    cal = json.loads((ex / 'calibration.json').read_text())
    with (ex / 'frames.csv').open() as f:
        tf = np.array([float(r['timestamp']) for r in csv.DictReader(f)])
    with (ex / 'gnss_enu.csv').open() as f:
        g = np.array([[float(r[k]) for k in ('timestamp', 'east_m', 'north_m', 'up_m')] for r in csv.DictReader(f)])
    g = g[(g[:, 0] >= tf.min()) & (g[:, 0] <= tf.max())]
    with rasterio.open(ex / 'dsm_050m.tif') as d:
        z = d.read(1).astype(float); inv = ~d.transform
        col = inv.a * (g[:, 1] + 500000.) + inv.b * (g[:, 2] + 1000000.) + inv.c
        row = inv.d * (g[:, 1] + 500000.) + inv.e * (g[:, 2] + 1000000.) + inv.f
        c0 = np.clip(np.floor(col).astype(int), 0, z.shape[1] - 2); r0 = np.clip(np.floor(row).astype(int), 0, z.shape[0] - 2)
        fa = np.clip(col - c0, 0, 1); fb = np.clip(row - r0, 0, 1)
        ground = (z[r0, c0] * (1 - fa) * (1 - fb) + z[r0, c0 + 1] * fa * (1 - fb) + z[r0 + 1, c0] * (1 - fa) * fb
                  + z[r0 + 1, c0 + 1] * fa * fb) - 1000.
    agl = g[:, 3] - ground
    height = float(round(float(np.median(agl))))
    alpha = max(math.atan(cal['width'] / 2 / cal['fx']), math.atan(cal['height'] / 2 / cal['fy']))
    tilt = math.radians(TILT_DEG)
    depth = float(agl.max()) / (math.cos(tilt) - math.tan(alpha) * math.sin(tilt))
    limit = DEPTH_DEFAULT_M if depth <= DEPTH_DEFAULT_M else math.ceil(depth / DEPTH_STEP_M) * DEPTH_STEP_M
    return height, limit


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def make_bundle(label, ex, out, flight_height_m, max_depth_m):
    """Replay bundle of an export: IMU and frames with delivery = bag receive time, the start seed, settings."""
    out.mkdir(parents=True, exist_ok=False)
    imu = np.array([[float(r['receipt_s']) * 1e6, float(r['timestamp']) * 1e6] + [float(r[k]) for k in ('wx', 'wy', 'wz', 'ax', 'ay', 'az')]
                    for r in read_csv(ex / 'imu.csv')])
    imu[:, :2] = np.round(imu[:, :2])
    imu = imu[np.argsort(imu[:, 0], kind='stable')]
    if not np.isfinite(imu).all():
        raise ValueError('non-finite IMU row')
    np.save(out / 'imu.npy', imu)
    frames = [[int(round(float(r['timestamp']) * 1e6)), int(round(float(r['receipt_s']) * 1e6)), r['file']] for r in read_csv(ex / 'frames.csv')]
    frames.sort(key=lambda x: x[1])
    t0_deliver = min(frames[0][1], int(imu[0, 0]))
    first_sample = frames[0][0]
    # The record starts in cruise: the only phase event allows map requests from the first frame.
    phase = dict(event='state', state='ROUTE_AUX_WARMUP', flight_state='ROUTE_AUX_WARMUP', receipt_sim_us=t0_deliver,
                 sim_time_s=t0_deliver / 1e6, note='%s starts in cruise; map requests allowed from the first frame' % label)
    phases = [[t0_deliver, json.dumps(phase)]]
    gnss = read_csv(ex / 'gnss_enu.csv')
    tg = np.array([float(r['timestamp']) for r in gnss]); P = np.array([[float(r[k]) for k in ('east_m', 'north_m', 'up_m')] for r in gnss])
    ts = first_sample / 1e6
    start = [float(np.interp(ts, tg, P[:, i])) for i in range(3)]
    pose = read_csv(ex / 'pose_stream.csv')
    tq = np.array([float(r['timestamp']) for r in pose]); Q = np.array([[float(r[k]) for k in ('qx', 'qy', 'qz', 'qw')] for r in pose])
    R = Rotation.from_quat(Q[int(np.argmin(np.abs(tq - ts)))]).as_matrix()
    yaw = math.atan2(R[1, 0], R[0, 0])
    seed = dict(policy='target_altitude_known_start', applied_once=True, truth_derived=True,
                source='gnss_position_at_first_frame (%s starts in cruise)' % label, timestamp_sample_us=first_sample,
                takeoff_complete_timestamp_us=t0_deliver, position_enu_m=start, yaw_source='px4_pose_body_x_axis_at_first_frame',
                continuous_truth_correction=False)
    cal = json.loads((ex / 'calibration.json').read_text())
    cal['fi_max_dist_exported'] = cal['fi_max_dist']; cal['fi_max_dist'] = float(max_depth_m)
    geo = json.loads((ex / 'geodata.json').read_text())
    worker = dict(
        route_id=label + '_full', region=label, map_id=label, dop='dop_025m.tif', dsm='dsm_050m.tif',
        map_enu_to_raster_offset_m=dict(east=500000.0, north=1000000.0, up=1000.0),
        height_sample_offset_pixels=0.0, height_validity=dict(invalid_zero=False),
        intrinsics={k: cal[k] for k in ('fx', 'fy', 'cx', 'cy', 'width', 'height')}, T_cam_imu=cal['T_cam_imu'],
        flight_height_m=flight_height_m, map_version=label + '_aerialvl_satellite_025m', dsm_note=geo['sources']['dsm_note'])
    bundle = dict(
        route_id=label + '_full', frames_root='../export', launch_position_map_m=start, launch_yaw_enu_rad=yaw,
        inference_timeout_s=60.0, camera_qos_depth=1, imu_qos_depth=5,
        counts=dict(imu=int(len(imu)), frames=len(frames), phases=len(phases)), max_s=None,
        start=dict(sample_us=first_sample, deliver_us=t0_deliver, position_enu_m=start, yaw_enu_rad=yaw, yaw_deg=math.degrees(yaw)))
    (out / 'bundle.json').write_text(json.dumps(bundle, indent=2))
    (out / 'frames.json').write_text(json.dumps(frames))
    (out / 'phases.json').write_text(json.dumps(phases))
    (out / 'seed.json').write_text(json.dumps(dict(deliver_us=max(first_sample, t0_deliver), payload=json.dumps(seed))))
    (out / 'worker_config.json').write_text(json.dumps(worker, indent=2))
    (out / 'calibration.json').write_text(json.dumps(cal, indent=2))
    (out / 'camera_info.json').write_text((ex / 'camera_info.json').read_text())
    print(json.dumps(dict(bundle['counts'], flight_height_m=flight_height_m, fi_max_dist=max_depth_m, start=bundle['start'])), flush=True)


def main(argv=None):
    sources = paths.data() / 'aerialvl' / 'sources'
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--record', required=True, help='record name, e.g. td02')
    ap.add_argument('--bag', help='ROS bag (default sources/bags/TD_XX_processed.bag)')
    ap.add_argument('--out', type=Path, help='record folder to create (default $REGAIN_DATA/aerialvl/<record>)')
    ap.add_argument('--calib-dir', default=str(sources / 'calibration'))
    ap.add_argument('--sat', help='AerialVL satellite image (default: the one file in sources/satellite)')
    ap.add_argument('--dem', help='Copernicus DEM tile (default: the one file in sources/dem)')
    ap.add_argument('--t-start', type=float, default=0.0, help='window start, seconds after the bag start time')
    ap.add_argument('--t-end', type=float, default=1e9, help='window end (default: to the end of the bag)')
    ap.add_argument('--scale', type=float, default=0.5, help='image scale after undistortion (0.5: 2048x1536 -> 1024x768)')
    ap.add_argument('--max-depth', type=float, default=250.0, help='feature depth limit written by the export (m)')
    ap.add_argument('--epoch-offset', type=int, default=None, help='integer seconds subtracted from all stamps (default floor(bag start))')
    ap.add_argument('--margin-m', type=float, default=250.0, help='map margin around the GNSS track (m)')
    ap.add_argument('--map-sigma', type=float, nargs=3, default=[1.0, 1.0, 2.0])
    ap.add_argument('--jpeg-quality', type=int, default=95)
    ap.add_argument('--flight-height-m', type=float, help='matcher flight height instead of the median height above the DEM '
                    '(TD_07 in the thesis: 152)')
    ap.add_argument('--bundle-only', action='store_true', help='keep an existing export and write only the bundle')
    a = ap.parse_args(argv)
    a.label = a.record
    a.bag = a.bag or str(sources / 'bags' / ('TD_%s_processed.bag' % a.record[-2:]))
    def single(folder):
        found = sorted(glob.glob(str(sources / folder / '*.tif')))
        if len(found) != 1:
            raise SystemExit('expected one GeoTIFF in %s' % (sources / folder))
        return found[0]
    a.sat = a.sat or single('satellite')
    a.dem = a.dem or single('dem')
    root = a.out or paths.data() / 'aerialvl' / a.record
    tic = time.monotonic()
    if not a.bundle_only:
        export_record(a, root / 'export')
    height, depth = flight_settings(root / 'export')
    if a.flight_height_m is not None:
        height = a.flight_height_m
    make_bundle(a.record, root / 'export', root / 'bundle', height, depth)
    print('done %.0f s' % (time.monotonic() - tic), flush=True)


if __name__ == '__main__':
    main()
