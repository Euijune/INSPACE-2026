#!/usr/bin/env python3
"""Build the map files that only INSPACE uses, under ``INSPACE_DATA`` (default ``data/`` in the repository root).

UAVScenes regions (AMtown, AMvalley, HKairport, HKisland): the 0.1 m DSM rendered from the UAVScenes LiDAR mesh, the
surface the Gazebo camera sees (highest surface per pixel centre + 1,000 m, 0 where the mesh has no surface; map ENU
+ 500,000 m east, 1,000,000 m north). The source is ``UAVScenes_OrthoTrack_010m_DOPDSM/<map>/dsm_010m.tif``; it is
copied (links followed), so the shared REGAIN dataset and the thesis code are not touched (the thesis AMtown runs keep
the 0.5 m DEM of ``maps/amtown/dsm.tif``). Each copy gets the board's array form (``regain/rasters.py``):
``<file>.data.npy``, ``.mask.npy``, ``.meta.json``. ``scripts/board/sync_inspace_data.sh`` sends those to the board.

Output: ``INSPACE_DATA/maps/<region>/dsm_010m.tif`` (+ array files) and ``INSPACE_DATA/maps/README.md``.
Needs rasterio (desktop): ``~/miniconda3/envs/orthotrack/bin/python scripts/data/inspace_maps.py``.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from regain import paths  # noqa: E402

SOURCE = Path('/data/datasets/UAVScenes_OrthoTrack_010m_DOPDSM')
REGIONS = {'amtown': 'AMtown', 'amvalley': 'AMvalley', 'hkairport': 'HKairport', 'hkisland': 'HKisland'}


def md5(path):
    digest = hashlib.md5()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 22), b''):
            digest.update(block)
    return digest.hexdigest()


def array_copy(tif, relative):
    with rasterio.open(str(tif)) as raster:
        np.save(str(tif) + '.data.npy', raster.read())
        np.save(str(tif) + '.mask.npy', raster.read_masks())
        meta = dict(source=relative, width=raster.width, height=raster.height, count=raster.count,
                    transform=list(raster.transform)[:6], dtypes=list(raster.dtypes),
                    crs=raster.crs.to_wkt() if raster.crs else None, nodata=raster.nodata)
    Path(str(tif) + '.meta.json').write_text(json.dumps(meta, indent=2) + '\n')
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', type=Path, default=SOURCE)
    opt = parser.parse_args()
    out = paths.inspace_data() / 'maps'
    lines = ['# INSPACE maps', '', 'Built by `scripts/data/inspace_maps.py`; only INSPACE reads these files '
             '(surface descriptions `configs/regain/surfaces/<region>.json`, path `inspace:maps/...`).', '',
             '| region | file | size | GSD | source | md5 |', '|---|---|---|---|---|---|']
    for region, name in sorted(REGIONS.items()):
        source = (opt.source / name / 'dsm_010m.tif').resolve()
        target = out / region / 'dsm_010m.tif'
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(str(source), str(target))
        meta = array_copy(target, 'inspace:maps/{}/dsm_010m.tif'.format(region))
        digest = md5(target)
        if digest != md5(source):
            raise RuntimeError('copy differs from its source: ' + str(target))
        lines.append('| {} | `{}/dsm_010m.tif` | {} x {} | {} m | `{}` | `{}` |'.format(
            region, region, meta['width'], meta['height'], meta['transform'][0], opt.source / name / 'dsm_010m.tif',
            digest))
        print(region, meta['width'], meta['height'], digest)
    (out / 'README.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
