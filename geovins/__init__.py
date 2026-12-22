"""GeoVINS† comparison system: board host, matcher process, seeds, reprojection, desktop relay and filter replay.

GeoVINS† is the GeoVINS V3 MSCKF with 3D map-point registration and PnP absolute-position measurements (SuperPoint +
LightGlue), C270 camera, joint initialization from patch registration (SuperPoint + LightGlue fallback). The three thesis
configurations (``configs/geovins/configurations.json``) add tracking-match reprojection and the REGAIN map-packet
inflation. Board-side modules are Python 3.6 compatible.
"""
