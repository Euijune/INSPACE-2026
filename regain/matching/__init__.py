"""Map matchers.

- ``aliked``: ALIKED-N16 + LightGlue tracking matcher (REGAIN geographic measurements).
- ``superpoint``: SuperPoint + LightGlue on a perspective map crop with PnP.
- ``patch``: photometric patch registration with PnP.
- ``seed``: joint-initialization matcher (patch, then SuperPoint + LightGlue).
- ``candidates``: rigid east/north/yaw candidate fit shared by any correspondence model.
- ``projection``: heading-aligned ground projection of a frame and the map window.

``build_matchers`` constructs the set a replay or flight host needs.
"""


def build_matchers(surface, calibration, flight_height_m, device='cuda', settings=None, seed_log=None,
                   search_radius_m=15.0, tracking=True, seeding=True, release_pages=False, window_pixel_limit=0):
    """Return ``(tracking_matcher, seed_matcher)``; either is None when not requested.

    ``surface`` is a ``regain.surface.SurfaceMap`` (shared by both matchers),
    ``settings`` the dict from ``models.load_settings``.
    """
    from . import models
    from ..surface import MapArrays
    settings = settings or models.load_settings()
    track = seed = None
    if seeding:
        from .patch import PatchMatcher
        from .seed import SeedMatcher
        from .superpoint import CropMatcher
        crop = CropMatcher(surface, calibration, flight_height_m, device=device,
                           lightglue_source=settings['lightglue_source'], torch_home=settings['torch_home'])
        patch = PatchMatcher(surface.config, calibration, flight_height_m, release_pages=release_pages,
                             window_pixel_limit=window_pixel_limit)
        seed = SeedMatcher(patch, crop, log=seed_log)
    if tracking:
        from .aliked import AlikedLightGlue, TrackingMatcher
        model = AlikedLightGlue(device, settings['lightglue_source'], settings['torch_home'],
                                settings.get('deform_conv_cuda_library'))
        track = TrackingMatcher(MapArrays(surface), calibration, model, flight_height_m, search_radius_m)
    return track, seed
