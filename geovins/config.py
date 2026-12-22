"""GeoVINS† settings: configurations, filter/matcher settings, routes and the C270 calibration.

- ``configs/geovins/configurations.json``: the three thesis configurations (reprojection, inflation switches).
- ``configs/geovins/filter.json``: GeoVINS V3 filter session, joint initialization and matcher settings.
- ``configs/geovins/flight.json``: closed-loop link settings.
- Routes come from ``configs/regain/routes.json`` (region, route ID, map surface, feature depth); the nearest-tile
  geometry of a route is ``$REGAIN_DATA/geovins/tiles/<route_id>`` (``manifest.json``, ``db.npz``).

Python 3.6 compatible.
"""
import json
import math
from pathlib import Path

from regain import config as regain_config
from regain import paths


def read_json(path):
    return json.loads(Path(path).read_text())


def configurations():
    return read_json(paths.config_path('geovins/configurations.json'))['configurations']


def configuration(name):
    table = configurations()
    if name not in table:
        raise ValueError('unknown GeoVINS configuration {!r}; expected one of {}'.format(name, ', '.join(table)))
    return dict(table[name], name=name)


def filter_settings(path=None):
    return read_json(paths.config_path(path or 'geovins/filter.json'))


def flight_settings(path=None):
    return read_json(paths.config_path(path or 'geovins/flight.json'))


def route_by_id(route_id):
    """REGAIN route settings (region, surface, feature depth) of a simulation route ID, plus the tile geometry."""
    catalog = regain_config.load_routes()
    for name, entry in catalog['routes'].items():
        if entry['route_id'] == route_id:
            settings = regain_config.route_settings(name)
            settings['surface'] = str(settings['surface'])
            settings['tiles'] = str(paths.data_path('geovins/tiles/' + route_id))
            return settings
    raise ValueError('no route with route ID ' + str(route_id))


def calibration(pinhole, width, height, feature_depth_m, map_prior_sigma_m=(1., 1., 2.)):
    """Estimator calibration of the C270 model: intrinsics, camera-IMU extrinsics, IMU noise, gravity, map prior."""
    camera = read_json(paths.config_path('regain/c270_camera.json'))
    if (int(width), int(height)) != (camera['width'], camera['height']):
        raise ValueError('camera size differs from the C270 settings')
    values = [float(pinhole[k]) for k in ('fx', 'fy', 'cx', 'cy')]
    if not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError('finite positive intrinsics required')
    return dict(fx=values[0], fy=values[1], cx=values[2], cy=values[3], width=int(width), height=int(height),
                T_cam_imu=camera['T_cam_imu'], imu_noise=camera['imu_noise'], gravity_m_s2=camera['gravity_m_s2'],
                fi_max_dist=float(feature_depth_m), map_prior_sigma_m=[float(v) for v in map_prior_sigma_m])
