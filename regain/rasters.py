"""Open map rasters as GeoTIFFs (rasterio) or as array-backed copies.

An array-backed raster is three files next to the GeoTIFF path:
``<path>.data.npy`` (bands x rows x cols), ``<path>.mask.npy`` (dataset masks,
0 = invalid) and ``<path>.meta.json`` (transform, size, dtypes, crs). They are
read memory-mapped and answer the small rasterio API used here (``read``,
``read_masks``, ``transform``, ``width``, ``height``). The board's Python 3.6
environment has no usable rasterio, so it always uses this form; on the
desktop either form gives the same values.
"""
import json
from pathlib import Path

import numpy as np


class Affine(object):
    """Six-parameter affine transform with the rasterio ``Affine`` operators used here."""
    __slots__ = ('a', 'b', 'c', 'd', 'e', 'f')

    def __init__(self, a, b, c, d, e, f):
        self.a, self.b, self.c, self.d, self.e, self.f = (float(v) for v in (a, b, c, d, e, f))

    def __invert__(self):
        det = self.a * self.e - self.b * self.d
        if det == 0:
            raise ValueError('singular raster transform')
        ia, ib, id_, ie = self.e / det, -self.b / det, -self.d / det, self.a / det
        return Affine(ia, ib, -ia * self.c - ib * self.f, id_, ie, -id_ * self.c - ie * self.f)

    def __mul__(self, point):
        x, y = point
        return self.a * x + self.b * y + self.c, self.d * x + self.e * y + self.f

    def __iter__(self):
        return iter((self.a, self.b, self.c, self.d, self.e, self.f))

    def __eq__(self, other):
        return tuple(self) == tuple(other)[:6]

    def __ne__(self, other):
        return not self == other

    def __repr__(self):
        return 'Affine({})'.format(', '.join(repr(v) for v in self))


class Window(object):
    """Integer pixel window (rasterio ``Window`` subset)."""

    def __init__(self, col_off, row_off, width, height):
        self.col_off, self.row_off, self.width, self.height = (int(v) for v in (col_off, row_off, width, height))


class ArrayRaster(object):
    def __init__(self, path):
        p = str(path)
        meta = json.loads(Path(p + '.meta.json').read_text())
        self._data = np.load(p + '.data.npy', mmap_mode='r')
        self._mask = np.load(p + '.mask.npy', mmap_mode='r')
        self.transform = Affine(*meta['transform'][:6])
        self.width, self.height, self.count = int(meta['width']), int(meta['height']), int(meta['count'])
        self.shape = (self.height, self.width)
        self.dtypes = tuple(meta['dtypes'])
        self.crs = meta['crs']
        self.nodata = meta.get('nodata')
        self.name = p
        if self._data.shape != (self.count, self.height, self.width) or self._mask.shape != self._data.shape:
            raise ValueError('array raster does not match its metadata: ' + p)

    def _slices(self, window):
        if window is None:
            return slice(0, self.height), slice(0, self.width)
        c, r, w, h = int(window.col_off), int(window.row_off), int(window.width), int(window.height)
        if c < 0 or r < 0 or w <= 0 or h <= 0 or c + w > self.width or r + h > self.height:
            raise ValueError('window outside the raster')
        return slice(r, r + h), slice(c, c + w)

    def _bands(self, indexes):
        if isinstance(indexes, int):
            return [indexes - 1], True
        bands = range(1, self.count + 1) if indexes is None else indexes
        return [b - 1 for b in bands], False

    def read(self, indexes=None, window=None, masked=False):
        rows, cols = self._slices(window)
        bands, single = self._bands(indexes)
        data = np.array(self._data[bands, rows, cols])
        if masked:
            data = np.ma.MaskedArray(data, mask=np.array(self._mask[bands, rows, cols]) == 0)
        return data[0] if single else data

    def read_masks(self, indexes=None, window=None):
        rows, cols = self._slices(window)
        bands, single = self._bands(indexes)
        mask = np.array(self._mask[bands, rows, cols])
        return mask[0] if single else mask

    def close(self):
        self._data = self._mask = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
        return False


def has_array_copy(path):
    return Path(str(path) + '.meta.json').is_file()


def open_raster(path):
    """Array-backed copy when present, else the GeoTIFF through rasterio."""
    if has_array_copy(path):
        return ArrayRaster(path)
    import rasterio
    return rasterio.open(str(path))


def window(col_off, row_off, width, height):
    """A window object accepted by both raster kinds."""
    try:
        from rasterio.windows import Window as RasterioWindow
    except ImportError:
        return Window(col_off, row_off, width, height)
    return RasterioWindow(col_off, row_off, width, height)


def same_grid(first, second):
    return (tuple(first.transform)[:6] == tuple(second.transform)[:6] and first.shape == second.shape
            and str(first.crs) == str(second.crs))
