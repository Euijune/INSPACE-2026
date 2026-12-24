#!/usr/bin/env python3
"""JPEG decoding on the Jetson for the C270's MJPEG frames: CPU (OpenCV/libjpeg-turbo), GPU (torchvision/nvJPEG) and
the Jetson hardware JPEG engine through GStreamer (nvjpegdec, nvv4l2decoder). Python 3.6 compatible.

Modes (each needs a different interpreter on the board):
  capture  save N MJPEG frames of the camera as files (board env36 Python, OpenCV V4L2)
  cpu      cv2.imdecode of the saved frames: color, gray, half-size color, half-size gray (env36)
  torch    torchvision.io.decode_jpeg on the GPU, with and without the copy back to the CPU (sp_lg_py36)
  gst      saved frames through appsrc -> {nvjpegdec | nvv4l2decoder mjpeg=1} -> nvvidconv -> appsink, as BGRx and
           GRAY8 (system python3 with python3-gi)
  live     the camera through v4l2src -> hardware decoder -> nvvidconv -> appsink: frame rate, time from the buffer's
           capture time to the application, process CPU time (system python3)
Every mode prints JSON (and writes it with --out). Times are per frame, in ms.

Usage: bench_jpeg_decode.py MODE [--frames DIR] [--count 300] [--seconds 30] [--out FILE]
"""
import argparse
import glob
import json
import os
import time

import numpy as np


def stats(values):
    a = np.asarray(values, float)
    return dict(n=int(len(a)), mean=float(a.mean()), p50=float(np.percentile(a, 50)),
                p95=float(np.percentile(a, 95)), max=float(a.max())) if len(a) else None


def frames(directory):
    names = sorted(glob.glob(os.path.join(directory, '*.jpg')))
    if not names:
        raise SystemExit('no frames in ' + directory)
    return [open(n, 'rb').read() for n in names]


def capture(args):
    import cv2
    os.makedirs(args.frames, exist_ok=True)
    cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
    saved = 0
    while saved < args.count:
        ok, raw = cap.read()
        if ok and raw is not None:
            with open(os.path.join(args.frames, '%04d.jpg' % saved), 'wb') as stream:
                stream.write(np.asarray(raw).tobytes())
            saved += 1
    cap.release()
    return dict(saved=saved, directory=args.frames)


def cpu(args):
    import cv2
    data = [np.frombuffer(b, np.uint8) for b in frames(args.frames)]
    out = dict(opencv=cv2.__version__, threads=cv2.getNumThreads())
    for name, flag in (('color', cv2.IMREAD_COLOR), ('gray', cv2.IMREAD_GRAYSCALE),
                       ('half_color', cv2.IMREAD_REDUCED_COLOR_2), ('half_gray', cv2.IMREAD_REDUCED_GRAYSCALE_2)):
        times, shape = [], None
        for buf in data:
            tic = time.perf_counter()
            image = cv2.imdecode(buf, flag)
            times.append((time.perf_counter() - tic) * 1e3)
            shape = list(image.shape)
        out[name] = dict(ms=stats(times[5:]), shape=shape)
    return out


def torch_mode(args):
    import torch
    from torchvision.io import decode_jpeg
    data = [torch.frombuffer(bytearray(b), dtype=torch.uint8) for b in frames(args.frames)]
    out = dict(torch=torch.__version__)
    try:
        decode_jpeg(data[0], device='cuda')
    except Exception as error:   # the Jetson torchvision wheel may lack nvJPEG
        out['error'] = repr(error)[:300]
        return out
    for name, to_cpu in (('gpu_only', False), ('to_cpu', True)):
        times = []
        for buf in data:
            torch.cuda.synchronize()
            tic = time.perf_counter()
            image = decode_jpeg(buf, device='cuda')
            if to_cpu:
                image = image.cpu().numpy()
            torch.cuda.synchronize()
            times.append((time.perf_counter() - tic) * 1e3)
        out[name] = dict(ms=stats(times[5:]))
    return out


def gst_pipeline(decoder, fmt, source, props=''):
    if decoder == 'jpegdec':   # CPU (libjpeg) reference with the same pipeline and timing
        return ('%s ! jpegparse ! jpegdec ! videoconvert ! video/x-raw,format=%s ! appsink name=sink '
                'emit-signals=false sync=false max-buffers=4 drop=false' % (source, fmt))
    dec = 'nvjpegdec' if decoder == 'nvjpegdec' else 'nvv4l2decoder mjpeg=1 ' + props
    return ('%s ! jpegparse ! %s ! nvvidconv ! video/x-raw,format=%s ! appsink name=sink emit-signals=false '
            'sync=false max-buffers=4 drop=false' % (source, dec, fmt))


def pull_array(sample, fmt):
    from gi.repository import Gst
    buf = sample.get_buffer()
    caps = sample.get_caps().get_structure(0)
    width, height = caps.get_value('width'), caps.get_value('height')
    ok, info = buf.map(Gst.MapFlags.READ)
    channels = 4 if fmt == 'BGRx' else 1
    array = np.frombuffer(info.data, np.uint8)
    stride = len(array) // height
    image = array.reshape(height, stride)[:, :width * channels].reshape(height, width, channels).copy()
    buf.unmap(info)
    return image


def gst_mode(args):
    import gi
    gi.require_version('Gst', '1.0')
    from gi.repository import Gst
    Gst.init(None)
    data = frames(args.frames)
    out = dict(gstreamer=Gst.version_string())
    for decoder in ('nvjpegdec', 'nvv4l2decoder'):
        for fmt in ('BGRx', 'GRAY8'):
            key = '%s_%s' % (decoder, fmt)
            source = 'appsrc name=src is-live=false format=time caps=image/jpeg,width=1280,height=720,framerate=30/1'
            try:
                pipe = Gst.parse_launch(gst_pipeline(decoder, fmt, source))
            except Exception as error:
                out[key] = dict(error=repr(error)[:200])
                continue
            src, sink = pipe.get_by_name('src'), pipe.get_by_name('sink')
            pipe.set_state(Gst.State.PLAYING)
            times, shape = [], None
            for i, blob in enumerate(data):
                buf = Gst.Buffer.new_wrapped(blob)
                buf.pts = i * 33333333
                tic = time.perf_counter()
                src.emit('push-buffer', buf)
                sample = sink.emit('try-pull-sample', 2 * Gst.SECOND)
                if sample is None:
                    message = pipe.get_bus().pop_filtered(Gst.MessageType.ERROR)
                    out[key] = dict(error=message.parse_error()[1][:300] if message else 'no sample')
                    break
                image = pull_array(sample, fmt)
                times.append((time.perf_counter() - tic) * 1e3)
                shape = list(image.shape)
            src.emit('end-of-stream')
            pipe.set_state(Gst.State.NULL)
            if key not in out:
                out[key] = dict(ms=stats(times[5:]), shape=shape)
    return out


def live_mode(args):
    import gi
    gi.require_version('Gst', '1.0')
    from gi.repository import Gst
    Gst.init(None)
    out = {}
    for decoder, fmt in (('nvv4l2decoder', 'BGRx'), ('nvv4l2decoder', 'GRAY8'), ('jpegdec', 'BGRx'), ('jpegdec', 'GRAY8')):
        key = '%s_%s' % (decoder, fmt)
        source = ('v4l2src device=%s do-timestamp=true ! image/jpeg,width=1280,height=720,framerate=30/1'
                  % args.device)
        pipe = Gst.parse_launch(gst_pipeline(decoder, fmt, source, args.props))
        sink = pipe.get_by_name('sink')
        clock_ok = pipe.set_state(Gst.State.PLAYING)
        delays, stamps, count = [], [], 0
        cpu0, wall0 = time.process_time(), time.monotonic()
        while time.monotonic() - wall0 < args.seconds:
            sample = sink.emit('try-pull-sample', 500 * Gst.MSECOND)
            if sample is None:
                continue
            arrive = pipe.get_clock().get_time() - pipe.get_base_time()
            buf = sample.get_buffer()
            pull_array(sample, fmt)
            if buf.pts != Gst.CLOCK_TIME_NONE:
                delays.append((arrive - buf.pts) / 1e6)
                stamps.append(buf.pts / 1e9)
            count += 1
        cpu_s, wall_s = time.process_time() - cpu0, time.monotonic() - wall0
        pipe.set_state(Gst.State.NULL)
        intervals = np.diff(stamps) * 1e3 if len(stamps) > 1 else []
        out[key] = dict(frames=count, rate_hz=count / wall_s, capture_to_app_ms=stats(delays[5:]),
                        interval_ms=stats(intervals), process_cpu_percent=100. * cpu_s / wall_s,
                        state=str(clock_ok))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('mode', choices=['capture', 'cpu', 'torch', 'gst', 'live'])
    ap.add_argument('--frames', default='runs/decode_bench/frames')
    ap.add_argument('--device', default='/dev/video0')
    ap.add_argument('--count', type=int, default=300)
    ap.add_argument('--seconds', type=float, default=30.)
    ap.add_argument('--props', default='', help='extra nvv4l2decoder properties (live mode)')
    ap.add_argument('--out')
    args = ap.parse_args()
    result = dict(capture=capture, cpu=cpu, torch=torch_mode, gst=gst_mode, live=live_mode)[args.mode](args)
    text = json.dumps(result, indent=2)
    if args.out:
        with open(args.out, 'w') as stream:
            stream.write(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
