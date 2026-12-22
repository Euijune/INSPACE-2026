"""Matcher process of the board host and the host-side client.

The matchers run in their own process (``multiprocessing`` spawn), as in the
flights of the thesis: the estimator thread keeps the interpreter while a
matcher runs, and the process owns the CUDA context and the orthophoto. The
host sends each request with the raw BGR pixels of its frame over a pipe and
waits for the reply on the host's request thread.

- ``serve(conn, settings)``: process entry. Builds the surface and the matchers
  (``regain.matching.build_matchers``), optionally runs the CUDA kernels once
  on synthetic images (no map search, no estimator input), answers ``ready``
  and then one request at a time.
- ``MatcherClient``: callables ``track(job)`` and ``seed(job)`` for
  ``regain.host.Host``. A failed or timed-out call returns an empty response
  (no candidates, seed not accepted) so the host loop goes on; late replies of
  timed-out requests are discarded.

Python 3.6 compatible.
"""
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time
import traceback

MEMORY_FLOOR_BYTES = 100 * 1024 * 1024


def _watch_memory(stop, floor=MEMORY_FLOOR_BYTES):
    """Stop this process before the board runs out of memory (unified CPU/GPU memory)."""
    while not stop.wait(.5):
        with open('/proc/meminfo') as stream:
            available = next(int(line.split()[1]) * 1024 for line in stream if line.startswith('MemAvailable:'))
        if available < floor:
            print('matcher process stopped: MemAvailable below {} MiB'.format(floor >> 20), file=sys.stderr, flush=True)
            os.kill(os.getpid(), signal.SIGTERM)


def _warm_up(track, seed, calibration):
    """Run each CUDA model once on noise so that the first map request does not pay the kernel loading."""
    import numpy as np
    import torch
    timings = {}
    random = np.random.RandomState(0)
    if seed is not None:
        crop = seed.crop
        started = time.monotonic()
        noise = random.rand(int(calibration['height']), int(calibration['width'])).astype(np.float32)
        gray = torch.from_numpy(noise).unsqueeze(0).to(crop.device)
        with torch.no_grad():
            query = crop.sp.extract(gray, resize=1024)
            reference = crop.sp_map.extract(gray.expand(3, -1, -1).contiguous(), resize=None)
            crop.lg({'image0': query, 'image1': reference})
            torch.cuda.synchronize()
        timings['superpoint_lightglue_s'] = time.monotonic() - started
    if track is not None:
        started = time.monotonic()
        pair = dict(query_rgb=random.randint(0, 255, (160, 288, 3)).astype(np.uint8),
                    map_rgb=random.randint(0, 255, (220, 348, 3)).astype(np.uint8))
        track.model.correspondences(pair)
        torch.cuda.synchronize()
        timings['aliked_lightglue_s'] = time.monotonic() - started
    return timings


def serve(conn, settings):
    """Matcher process: ``settings`` holds surface, calibration, flight_height_m, search_radius_m, device,
    out (folder for seed_matches.jsonl), preload (bool) and matcher_settings (dict for build_matchers)."""
    stop = threading.Event()
    threading.Thread(target=_watch_memory, args=(stop,), daemon=True).start()
    track = seed = surface = seed_log = None
    try:
        started = time.monotonic()
        import cv2
        import numpy as np
        from regain.matching import build_matchers
        from regain.surface import SurfaceMap
        cv2.setNumThreads(1)
        out = Path(settings['out'])
        seed_log = (out / 'seed_matches.jsonl').open('x', buffering=1)
        surface = SurfaceMap(settings['surface'])
        track, seed = build_matchers(surface, settings['calibration'], settings['flight_height_m'],
                                     device=settings['device'], settings=settings['matcher_settings'],
                                     seed_log=seed_log, search_radius_m=settings['search_radius_m'])
        info = dict(pid=os.getpid(), load_s=time.monotonic() - started)
        if settings.get('preload'):
            info['warm_up'] = _warm_up(track, seed, settings['calibration'])
        (out / 'matcher_ready.json').write_text(json.dumps(info, indent=2) + '\n')
        conn.send(('ready', None, info))
    except Exception:
        conn.send(('failed', None, traceback.format_exc()))
        stop.set()
        return
    try:
        while True:
            message = conn.recv()
            if message is None:
                break
            index, kind, request, pixels, shape = message
            try:
                bgr = np.frombuffer(pixels, dtype=np.uint8).reshape(shape)
                worker = track if kind == 'track' else seed
                reply = dict(worker(dict(request, bgr=bgr)))
                conn.send(('ok', index, reply))
            except Exception:
                conn.send(('error', index, traceback.format_exc()))
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        stop.set()
        for item in (track, seed, surface, seed_log):
            if item is not None:
                item.close()


class MatcherTimeout(RuntimeError):
    """The matcher process did not answer in time."""


class MatcherClient(object):
    """Host-side callables for ``regain.host.Host`` (``track`` and ``seed``)."""

    def __init__(self, conn, timeout_s, record):
        self.conn = conn
        self.timeout_s = float(timeout_s)
        self.record = record
        self.lock = threading.Lock()
        self.index = 0
        self.failures = 0

    def call(self, kind, job):
        bgr = job['bgr']
        request = {key: value for key, value in job.items() if key not in ('bgr', 'gray')}
        with self.lock:
            self.index += 1
            index = self.index
            self.conn.send((index, kind, request, bgr.tobytes(), bgr.shape))
            deadline = time.monotonic() + self.timeout_s
            while True:
                left = deadline - time.monotonic()
                if left <= 0 or not self.conn.poll(left):
                    raise MatcherTimeout('matcher reply exceeded {:.0f} s'.format(self.timeout_s))
                status, reply_index, payload = self.conn.recv()
                if reply_index != index:
                    continue   # late reply of a request that timed out
                if status != 'ok':
                    raise RuntimeError(payload)
                return payload

    def _failed(self, kind, job, error):
        self.failures += 1
        self.record(dict(type='matcher_error', mode=job.get('mode'), capture_s=job.get('capture_s'),
                         frame=job.get('frame'), kind=kind, error=str(error)[-2000:]))

    def track(self, job):
        try:
            return self.call('track', job)
        except Exception as error:
            self._failed('track', job, error)
            return dict(status='error', reason='matcher_error', candidates=[], num_matches=0)

    def seed(self, job):
        try:
            return self.call('seed', job)
        except Exception as error:
            self._failed('seed', job, error)
            return dict(frame=job['frame'], time=job['time'], mode=job.get('mode'), accepted=False,
                        reason='matcher_error')

    def close(self, process, wait_s=30.):
        try:
            self.conn.send(None)
        except (OSError, EOFError):
            pass
        process.join(wait_s)
        if process.is_alive():
            process.terminate()
            process.join(5)
