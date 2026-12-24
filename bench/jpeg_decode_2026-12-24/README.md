# JPEG decoding of the C270's MJPEG frames on the Xavier, 2026-12-24

`scripts/camera/bench_jpeg_decode.py`; 300 C270 frames (1280x720 MJPG) for the decode-only modes, 20 s of the live
camera per pipeline. Board in MODE_20W_6CORE.

Decode only (per frame):

| Path | p50 | p95 |
|---|---:|---:|
| OpenCV `imdecode` (libjpeg-turbo 2.1.2), color | 18.0 ms | 19.4 ms |
| OpenCV, grayscale | 8.1 ms | 9.3 ms |
| OpenCV, half-size color | 9.8 ms | 10.9 ms |
| OpenCV, half-size grayscale | 5.9 ms | 6.9 ms |
| Hardware `nvv4l2decoder mjpeg=1` + `nvvidconv`, BGRx, push to pull | 9.2 ms | 10.0 ms |
| same, GRAY8 | 7.6 ms | 8.6 ms |
| `nvjpegdec` | failed to negotiate from appsrc | |
| torchvision `decode_jpeg(device='cuda')` | not available (torchvision built without nvJPEG) | |

Live camera through GStreamer (time from the buffer's capture time to the application, same method for all):

| Pipeline | p50 | CPU of the process |
|---|---:|---:|
| `nvv4l2decoder`, BGRx | 101 ms | 17 % |
| `nvv4l2decoder`, GRAY8 | 101 ms | 11 % |
| `jpegdec` (CPU), BGRx | 78 ms | 58 % |
| `jpegdec` (CPU), GRAY8 | 68 ms | 25 % |

`disable-dpb` and `enable-full-frame` did not change the hardware path (100 ms). The hardware decoder saves CPU but,
in a live GStreamer pipeline, delivers each frame about 23–33 ms later than CPU decoding; both GStreamer paths add a
common offset over the direct OpenCV capture (about 28 ms from the V4L2 buffer time to the application, plus the decode).

Conclusion for latency: capture with OpenCV/V4L2 and decode on the CPU; decode every frame in grayscale (8 ms) for the
visual-inertial front end and decode in color (18 ms) only the frames sent to map matching. The estimator hosts decode
every frame in color today and convert to gray (`geovins/board_flight.py`, `drivers/closedloop/board/host.py`).
