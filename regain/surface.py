"""Orthophoto (DOP) and surface height (DSM) access in map ENU coordinates.

Map ENU is the raster CRS minus ``offset``. ``SurfaceMap`` lifts DOP pixels to
3D map points with the bilinear DSM rule (all four DSM support nodes valid, no
terrain inference). ``MapArrays`` holds the full DOP (BGR) and the DSM grid in
memory for the matchers. ``RasterWindow`` samples a raster through a cached
window, for the patch matcher's small footprint.
"""
import json
import mmap
from pathlib import Path

import cv2
import numpy as np

from . import paths
from .rasters import ArrayRaster, open_raster, same_grid, window as make_window

SURFACE_KEYS = ('dop_path', 'dsm_path', 'offset')


def load_surface_config(path_or_dict):
    """Read a surface description; relative raster paths are resolved against ``REGAIN_DATA``, ``inspace:`` paths against
    ``INSPACE_DATA`` (``regain.paths.dataset_path``)."""
    config = dict(path_or_dict) if isinstance(path_or_dict, dict) else json.loads(Path(path_or_dict).read_text())
    missing = [key for key in SURFACE_KEYS if key not in config]
    if missing:
        raise ValueError('surface description lacks ' + ', '.join(missing))
    for key in ('dop_path', 'dsm_path', 'building_mask_path'):
        if config.get(key):
            config[key] = str(paths.dataset_path(config[key]))
    offset = config['offset']
    if isinstance(offset, dict):
        offset = [offset['east'], offset['north'], offset['up']]
    config['offset'] = [float(v) for v in offset]
    config.setdefault('invalid_zero', True)
    config.setdefault('height_sample_offset_pixels', .5)
    return config


class SurfaceMap(object):
    def __init__(self, config):
        config = load_surface_config(config)
        self.config = config
        self.dop = open_raster(config['dop_path'])
        self.dsm = open_raster(config['dsm_path'])
        self.offset = np.asarray(config['offset'], float)
        if self.offset.shape != (3,) or not np.isfinite(self.offset).all():
            raise ValueError('finite ENU-to-raster offset required')
        self.height_sample_offset_pixels = float(config['height_sample_offset_pixels'])
        if self.height_sample_offset_pixels not in (0., .5):
            raise ValueError('unsupported height sample convention')
        self.invalid_zero = bool(config['invalid_zero'])
        self.building_mask = None
        if config.get('building_mask_path'):
            mask = open_raster(config['building_mask_path'])
            try:
                if mask.count != 1 or not same_grid(mask, self.dsm):
                    raise ValueError('building mask must match the height raster grid')
                values = mask.read(1)
                self.building_mask = (values != 0) | ~np.isfinite(values) | (mask.read_masks(1) == 0)
            finally:
                mask.close()
        self._dop_bgr = None
        self._dsm_grid = None
        self._dsm_min_up = None

    def close(self):
        self.dop.close()
        self.dsm.close()

    # ---- whole-raster arrays ------------------------------------------------------------------------
    def dop_bgr(self):
        """The full DOP as a BGR uint8 array (loaded once)."""
        if self._dop_bgr is None:
            self._dop_bgr = np.ascontiguousarray(self.dop.read([1, 2, 3]).transpose(1, 2, 0)[:, :, ::-1])
        return self._dop_bgr

    def dsm_grid(self):
        """DSM raster heights (float32) with NaN on every invalid node (loaded once)."""
        if self._dsm_grid is None:
            values = self.dsm.read(1).astype(np.float32)
            bad = ~np.isfinite(values) | (self.dsm.read_masks(1) == 0)
            if self.invalid_zero:
                bad |= values == 0
            values[bad] = np.nan
            if self.building_mask is not None:
                values[self.building_mask] = np.nan
            self._dsm_grid = values
            self._dsm_min_up = float(np.nanmin(values)) - self.offset[2]
        return self._dsm_grid

    def dsm_min_up(self):
        self.dsm_grid()
        return self._dsm_min_up

    def dsm_heights(self, en):
        """Map-up DSM heights at Nx2 ENU points with the bilinear lift rule; NaN where invalid."""
        grid = self.dsm_grid()
        en = np.atleast_2d(np.asarray(en, float))
        inv = ~self.dsm.transform
        x = en[:, 0] + self.offset[0]
        y = en[:, 1] + self.offset[1]
        c = inv.a * x + inv.b * y + inv.c - self.height_sample_offset_pixels
        r = inv.d * x + inv.e * y + inv.f - self.height_sample_offset_pixels
        col = np.floor(c).astype(np.int64)
        row = np.floor(r).astype(np.int64)
        ok = (col >= 0) & (row >= 0) & (col + 1 < grid.shape[1]) & (row + 1 < grid.shape[0])
        out = np.full(len(en), np.nan)
        if ok.any():
            cc, rr, a, b = col[ok], row[ok], (c - col)[ok], (r - row)[ok]
            z = (grid[rr, cc] * (1 - a) * (1 - b) + grid[rr, cc + 1] * a * (1 - b)
                 + grid[rr + 1, cc] * (1 - a) * b + grid[rr + 1, cc + 1] * a * b)
            out[ok] = z - self.offset[2]
        return out

    # ---- point lookups -------------------------------------------------------------------------------
    def enu_to_px(self, en):
        xy = np.atleast_2d(np.asarray(en, float)) + self.offset[:2]
        inverse = ~self.dop.transform
        return np.array([inverse * tuple(p) for p in xy])

    def ground_height(self, east, north):
        xyz, ids = self.lift(self.enu_to_px([[east, north]]))
        return float(xyz[0, 2]) if len(ids) else None

    def lift(self, pixels, origin=(0, 0)):
        """Map ENU points of DOP pixel coordinates; returns (points, indices of the lifted pixels)."""
        uv = np.asarray(pixels, float)
        if uv.ndim != 2 or uv.shape[1] != 2:
            raise ValueError('Nx2 DOP coordinates required')
        uv = uv + np.asarray(origin, float)
        valid = (np.isfinite(uv).all(1) & (uv[:, 0] >= 0) & (uv[:, 1] >= 0)
                 & (uv[:, 0] < self.dop.width) & (uv[:, 1] < self.dop.height))
        result, ids = [], []
        inverse_dsm = ~self.dsm.transform
        for idx in np.flatnonzero(valid):
            # RGB nodata is invalid even when a DSM height exists underneath.
            dc, dr = np.floor(uv[idx]).astype(int)
            rgb = self.dop.read([1, 2, 3], window=make_window(dc, dr, 1, 1), masked=True)
            if np.ma.getmaskarray(rgb).any() or not np.isfinite(np.asarray(rgb)).all():
                continue
            x, y = self.dop.transform * (uv[idx] + .5)
            c, r = inverse_dsm * (x, y)
            c -= self.height_sample_offset_pixels
            r -= self.height_sample_offset_pixels
            col, row = int(np.floor(c)), int(np.floor(r))
            if min(col, row) < 0 or col + 1 >= self.dsm.width or row + 1 >= self.dsm.height:
                continue
            if self.building_mask is not None and self.building_mask[row:row + 2, col:col + 2].any():
                continue
            values = self.dsm.read(1, window=make_window(col, row, 2, 2), masked=True)
            if np.ma.getmaskarray(values).any():
                continue
            v = np.asarray(values, float)
            if not np.isfinite(v).all() or (self.invalid_zero and (v == 0).any()):
                continue
            a, b = c - col, r - row
            z = v[0, 0] * (1 - a) * (1 - b) + v[0, 1] * a * (1 - b) + v[1, 0] * (1 - a) * b + v[1, 1] * a * b
            result.append(np.array([x, y, z]) - self.offset)
            ids.append(idx)
        return np.asarray(result, float).reshape(-1, 3), np.asarray(ids, int)


class MapArrays(object):
    """In-memory DOP/DSM view shared by the ground projector and the crop matcher.

    Lookups subtract 0.5 from rasterio's fractional column/row because
    ``cv2.remap`` samples pixel centres at integer coordinates.
    """

    def __init__(self, surface):
        self.surface = surface
        self.off = np.asarray(surface.offset, float)
        self.T = surface.dop.transform
        self.Tinv = ~self.T
        self.gsd = abs(self.T.a)
        self.bgr = surface.dop_bgr()
        self.dsm_raw = surface.dsm_grid()
        self.dTinv = ~surface.dsm.transform
        self.hoff = float(surface.height_sample_offset_pixels)

    def dop_coords(self, E, N):
        x = E + self.off[0]
        y = N + self.off[1]
        a = self.Tinv
        return ((a.a * x + a.b * y + a.c - .5).astype(np.float32),
                (a.d * x + a.e * y + a.f - .5).astype(np.float32))

    def height(self, E, N):
        x = np.asarray(E, np.float64) + self.off[0]
        y = np.asarray(N, np.float64) + self.off[1]
        a = self.dTinv
        c = (a.a * x + a.b * y + a.c - self.hoff).astype(np.float32)
        r = (a.d * x + a.e * y + a.f - self.hoff).astype(np.float32)
        out = cv2.remap(self.dsm_raw, np.atleast_2d(c), np.atleast_2d(r), cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=float('nan'))
        return out.reshape(np.shape(c)) - np.float32(self.off[2])


def _read_memmap_region(source, bands, row, column, height, width):
    """Copy a band x rows x cols region of a C-contiguous memmap and unmap it again."""
    n_bands, rows, columns = source.shape
    if not (0 <= row <= rows - height and 0 <= column <= columns - width and height > 0 and width > 0):
        raise ValueError('raster read outside its stored bounds')
    itemsize = source.dtype.itemsize
    stride = columns * itemsize
    result = np.empty((len(bands), height, width), dtype=source.dtype)
    with open(source.filename, 'rb') as stream:
        for i, band in enumerate(bands):
            first = source.offset + (band * rows + row) * stride + column * itemsize
            page, offset = divmod(first, mmap.ALLOCATIONGRANULARITY)
            length = offset + (height - 1) * stride + width * itemsize
            with mmap.mmap(stream.fileno(), length, access=mmap.ACCESS_READ,
                           offset=page * mmap.ALLOCATIONGRANULARITY) as region:
                result[i] = np.ndarray((height, width), source.dtype, buffer=region,
                                       offset=offset, strides=(stride, itemsize))
    return result


def read_masked_window(raster, indexes, window, release_pages=False):
    """Masked window read; ``release_pages`` copies array-backed regions without keeping mapped pages."""
    usable = (release_pages and isinstance(raster, ArrayRaster)
              and all(isinstance(item, np.memmap) and item.flags.c_contiguous
                      for item in (raster._data, raster._mask)))
    if not usable:
        return raster.read(indexes, window=window, masked=True)
    single = isinstance(indexes, int)
    bands = [indexes - 1] if single else [index - 1 for index in indexes]
    region = (int(window.row_off), int(window.col_off), int(window.height), int(window.width))
    values = _read_memmap_region(raster._data, bands, *region)
    masked = np.ma.MaskedArray(values, mask=_read_memmap_region(raster._mask, bands, *region) == 0)
    return masked[0] if single else masked


class RasterWindow(object):
    """Bilinear sampling of one raster through a cached window around the requested points.

    ``window_pixel_limit`` (0 = none) splits large requests so that no window
    exceeds that many pixels; ``release_pages`` reads array-backed rasters
    without keeping their pages mapped. Both bound memory on the board.
    """

    def __init__(self, path, rgb=False, mask_path=None, zero_invalid=False, release_pages=False,
                 window_pixel_limit=0):
        self.raster = open_raster(path)
        self.mask = open_raster(mask_path) if mask_path else None
        if self.mask is not None and not same_grid(self.mask, self.raster):
            raise ValueError('height raster and building mask grids differ')
        self.inverse = ~self.raster.transform
        self.resolution = abs(self.raster.transform.a)
        self.rgb = rgb
        self.zero_invalid = zero_invalid
        self.release_pages = bool(release_pages)
        self.window_pixel_limit = int(window_pixel_limit)
        self.bounds = self.values = self.valid = None
        self.blurred = {}

    def load(self, bounds):
        x0, y0, x1, y1 = bounds
        margin = int(18 / self.resolution)
        x0, y0 = max(0, x0 - margin), max(0, y0 - margin)
        x1, y1 = min(self.raster.width, x1 + margin), min(self.raster.height, y1 + margin)
        region = make_window(x0, y0, x1 - x0, y1 - y0)
        bands = [1, 2, 3] if self.rgb else 1
        if self.window_pixel_limit:
            self.bounds = self.values = self.valid = None
            self.blurred = {}
        data = read_masked_window(self.raster, bands, region, self.release_pages)
        values = np.asarray(data)
        valid = ~np.ma.getmaskarray(data) & np.isfinite(values)
        if self.zero_invalid:
            valid &= values != 0
        if self.rgb:
            valid = valid.all(axis=0)
            values = cv2.cvtColor(np.moveaxis(values, 0, 2), cv2.COLOR_RGB2GRAY)
        if self.mask is not None:
            mask = read_masked_window(self.mask, 1, region, self.release_pages)
            valid &= (np.asarray(mask) == 0) & ~np.ma.getmaskarray(mask)
        self.bounds = (x0, y0, x1, y1)
        self.values = values.astype(np.float32) if not self.rgb else values
        self.valid = valid.astype(np.uint8)
        self.blurred = {}

    def sample(self, x, y, sampling, grid_step=None):
        inv = self.inverse
        c = inv.a * x + inv.b * y + (inv.c - sampling)
        r = inv.d * x + inv.e * y + (inv.f - sampling)
        out_shape = c.shape
        valid = ((c >= 0) & (r >= 0) & (c < self.raster.width - 1)
                 & (r < self.raster.height - 1) & np.isfinite(c) & np.isfinite(r))
        output = np.full(out_shape, np.nan, np.float32)
        if not valid.any():
            return output
        x0 = int(np.floor(c[valid].min()))
        y0 = int(np.floor(r[valid].min()))
        x1 = int(np.floor(c[valid].max())) + 2
        y1 = int(np.floor(r[valid].max())) + 2
        if self.window_pixel_limit and x.ndim == 2 and max(out_shape) > 1:
            margin = int(18 / self.resolution)
            columns = min(self.raster.width, x1 + margin) - max(0, x0 - margin)
            rows = min(self.raster.height, y1 + margin) - max(0, y0 - margin)
            if columns * rows > self.window_pixel_limit:
                axis = int(columns >= rows)
                if out_shape[axis] == 1:
                    axis = 1 - axis
                parts = zip(np.array_split(x, 2, axis=axis), np.array_split(y, 2, axis=axis))
                return np.concatenate([self.sample(a, b, sampling, grid_step) for a, b in parts], axis=axis)
        b = self.bounds
        if b is None or x0 < b[0] or y0 < b[1] or x1 > b[2] or y1 > b[3]:
            self.load((x0, y0, x1, y1))
        mc = np.where(valid, c - self.bounds[0], -2).astype(np.float32).reshape(-1, out_shape[-1])
        mr = np.where(valid, r - self.bounds[1], -2).astype(np.float32).reshape(mc.shape)
        values = self.values
        if grid_step is not None:
            sigma = round(0.35 * float(grid_step) / self.resolution, 1)
            if sigma >= .6:
                if sigma not in self.blurred:
                    if len(self.blurred) >= 2:
                        self.blurred.clear()
                    self.blurred[sigma] = cv2.GaussianBlur(values, (0, 0), sigma)
                values = self.blurred[sigma]
        interpolated = cv2.remap(values, mc, mr, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).reshape(out_shape)
        ic = np.floor(mc).astype(np.int32)
        ir = np.floor(mr).astype(np.int32)
        valid_flat = valid.reshape(mc.shape)
        rows, cols = ir[valid_flat], ic[valid_flat]
        ok = self.valid[rows, cols] & self.valid[rows, cols + 1]
        ok &= self.valid[rows + 1, cols] & self.valid[rows + 1, cols + 1]
        output[valid] = np.where(ok, interpolated[valid], np.nan)
        return output

    def close(self):
        self.raster.close()
        if self.mask is not None:
            self.mask.close()
