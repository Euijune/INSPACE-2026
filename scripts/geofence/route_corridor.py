#!/usr/bin/env python3
"""Inclusion-polygon geofence around a route: the launch point and the waypoints buffered by a margin.

PX4 keeps at most 64 fence vertices (DM_KEY_FENCE_POINTS_MAX, all polygons together), so the buffered corridor
is simplified until it has at most --max-vertices vertices; the simplification tolerance is added to the margin
first, so the simplified polygon still contains the whole route with at least the requested margin.

Writes OUT.json (polygon vertices in the route's ENU frame) and, unless --no-figure, OUT.png (map, route, polygon,
the circular fence GF_MAX_HOR_DIST around the launch point, and optionally flown ground-truth tracks).
The mission supervisor uploads configs/geofence/<route>.json (made with --out configs/geofence/<route> --no-figure)
as PX4's inclusion polygon before arming (configs/sim/px4.json, geofence.polygon_dir).

Usage: /usr/bin/python3 scripts/geofence/route_corridor.py --route KHU_R1 --margin-m 20 --out OUT \
           [--track RUN/scoring/ground_truth.csv ...]
Needs numpy, shapely and matplotlib (the system Python on the desktop has them).
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from shapely.geometry import LineString, Point, Polygon

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get('REGAIN_DATA', '/data/regain_dataset'))


def load_route(name):
    routes = json.loads((ROOT / 'configs/sim/routes.json').read_text())['routes']
    route = json.loads((DATA / routes[name]['route']).read_text())
    region = routes[name]['route'].split('/')[1]
    return route, region


def corridor(points, margin, max_vertices):
    line = LineString(points)
    tolerance = 0.5
    while True:
        poly = line.buffer(margin + tolerance, join_style=1).simplify(tolerance, preserve_topology=True)
        poly = Polygon(poly.exterior)
        if len(poly.exterior.coords) - 1 <= max_vertices and poly.buffer(1e-6).contains(line.buffer(margin)):
            return poly, tolerance
        tolerance *= 1.25


def map_background(region, extent_en):
    meta = json.loads((DATA / f'maps/{region}/dop.tif.meta.json').read_text())
    surface = json.loads((ROOT / f'configs/regain/surfaces/{region}.json').read_text())
    a, _, c, _, e, f = meta['transform'][:6]
    rgb = np.load(DATA / f'maps/{region}/dop.tif.data.npy', mmap_mode='r')
    if rgb.shape[0] == 3:
        rgb = np.moveaxis(rgb, 0, -1)
    east0, east1, north0, north1 = extent_en
    col0 = int(max(0, (east0 + surface['offset'][0] - c) / a))
    col1 = int(min(meta['width'], (east1 + surface['offset'][0] - c) / a))
    row0 = int(max(0, (north1 + surface['offset'][1] - f) / e))
    row1 = int(min(meta['height'], (north0 + surface['offset'][1] - f) / e))
    step = max(1, (col1 - col0) // 2000)
    image = np.asarray(rgb[row0:row1:step, col0:col1:step])
    shown = (c + col0 * a - surface['offset'][0], c + col1 * a - surface['offset'][0],
             f + row1 * e - surface['offset'][1], f + row0 * e - surface['offset'][1])
    return image, shown


def read_track(path):
    with open(path) as stream:
        rows = list(csv.DictReader(stream))
    return (np.array([[float(r['east_m']), float(r['north_m'])] for r in rows]),
            np.array([int(r['timestamp_sample_us']) * 1e-6 for r in rows]))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--route', required=True)
    parser.add_argument('--margin-m', type=float, default=20.0)
    parser.add_argument('--max-vertices', type=int, default=60)
    parser.add_argument('--circle-margin-m', type=float, default=100.0, help='current GF_MAX_HOR_DIST margin')
    parser.add_argument('--track', action='append', default=[],
                        help='LABEL=RUN/scoring/ground_truth.csv of a flight (ENU), for the figure')
    parser.add_argument('--out', required=True)
    parser.add_argument('--no-figure', action='store_true')
    opt = parser.parse_args()

    route, region = load_route(opt.route)
    launch = route['launch_enu_m'][:2]
    points = [launch, route['route_start_enu_m'][:2]] + [p[:2] for p in route['waypoints_enu_m']]
    poly, tolerance = corridor(points, opt.margin_m, opt.max_vertices)
    farthest = max(math.hypot(p[0] - launch[0], p[1] - launch[1]) for p in points)
    radius = farthest + opt.circle_margin_m
    vertices = [list(map(float, v)) for v in list(poly.exterior.coords)[:-1]]

    out = Path(opt.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tracks = []
    for spec in opt.track:
        label, path = spec.split('=', 1)
        tracks.append((label, *read_track(path)))
    exits = []
    for label, xy, t in tracks:
        outside = [i for i, p in enumerate(xy) if not poly.contains(Point(p))]
        exits.append(dict(track=label, first_outside_sim_s=round(float(t[outside[0]]), 2) if outside else None,
                          max_distance_outside_m=round(max((poly.exterior.distance(Point(xy[i])) for i in outside),
                                                           default=0.0), 1)))
    out.with_suffix('.json').write_text(json.dumps(dict(
        route=opt.route, region=region, frame='route ENU (m), launch point included', margin_m=opt.margin_m,
        launch_enu_m=[round(float(v), 3) for v in launch],
        simplification_tolerance_m=round(tolerance, 2), vertices=len(vertices), area_m2=round(poly.area, 1),
        polygon_enu_m=[[round(x, 2), round(y, 2)] for x, y in vertices],
        circle_fence=dict(center_enu_m=launch, GF_MAX_HOR_DIST=round(radius, 1), area_m2=round(math.pi * radius ** 2, 1)),
        tracks=exits), indent=1) + '\n')

    if opt.no_figure:
        print(json.dumps(dict(vertices=len(vertices), tolerance_m=round(tolerance, 2), area_m2=round(poly.area))))
        return
    pad = 60.0
    xs, ys = poly.exterior.xy
    extent = (min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad)
    fig, axes = plt.subplots(1, 2, figsize=(14, 9), gridspec_kw=dict(width_ratios=[1, 1.15]))
    for ax, zoom in zip(axes, (False, True)):
        view = extent if zoom else (launch[0] - radius - 40, launch[0] + radius + 40,
                                    launch[1] - radius - 40, launch[1] + radius + 40)
        image, shown = map_background(region, view)
        ax.imshow(image, extent=shown, origin='upper', interpolation='bilinear')
        ax.add_patch(plt.Circle(launch, radius, fill=False, ec='#e8a33d', lw=2, ls='--',
                                label=f'current circle fence (r = {radius:.0f} m)'))
        ax.fill(xs, ys, fc='#3d8be8', alpha=0.18, ec='#1f5fbf', lw=2,
                label=f'route polygon, {opt.margin_m:.0f} m margin ({len(vertices)} vertices)')
        ax.plot(*zip(*points), color='white', lw=1.6, marker='.', ms=4, label='route (waypoints)')
        for k, (label, xy, _) in enumerate(tracks):
            ax.plot(xy[:, 0], xy[:, 1], lw=1.1, color=('#7CFC00', '#ff4f4f', '#ff9f1c', '#c77dff')[k % 4],
                    label=label)
        ax.plot(*launch, marker='*', color='yellow', ms=14, mec='black', label='launch')
        ax.set_xlim(view[0], view[1])
        ax.set_ylim(view[2], view[3])
        ax.set_aspect('equal')
        ax.set_xlabel('east (m)')
        ax.set_ylabel('north (m)')
        ax.set_title(f'{opt.route}: ' + ('route polygon (zoom)' if zoom else 'circle fence vs route polygon'))
    axes[1].legend(loc='lower right', fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out.with_suffix('.png'), dpi=130)
    print(json.dumps(dict(vertices=len(vertices), tolerance_m=round(tolerance, 2), area_m2=round(poly.area),
                          circle_area_m2=round(math.pi * radius ** 2), tracks=exits), indent=1))


if __name__ == '__main__':
    main()
