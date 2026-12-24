# C270 on the Xavier, 2026-12-24

`scripts/camera/bench_c270.py`, MJPG 1280x720 at 30 fps, 60 s each, indoor lighting, OpenCV 4.5.5 (V4L2) on the board.
`default_60s.json`: camera as found (`exposure_auto` 3, `exposure_auto_priority` 1). `exposure_priority_off_60s.json`:
`exposure_auto_priority` 0 for the run.

| | default | exposure priority off |
|---|---:|---:|
| Frames / rate | 1,791 / 29.99 Hz | 1,791 / 30.00 Hz |
| Frame interval p50 / p95 / max | 32.0 / 36.0 / 36.0 ms | 32.0 / 36.0 / 36.0 ms |
| Intervals over 1.5x nominal | 0 | 0 |
| V4L2 buffer time to application, p50 / max | 28.1 / 51.6 ms | 28.1 / 58.0 ms |
| JPEG decode (OpenCV, CPU) p50 / p95 | 18.9 / 23.5 ms | 18.9 / 21.9 ms |
| JPEG size p50 | 89 KiB | 89 KiB |

Notes: frame intervals alternate 32 and 36 ms (mean 33.3 ms). The V4L2 buffer time comes about 28 ms (almost a frame)
before the application gets the frame, which fits a timestamp taken when the frame starts arriving; the exposure itself
is earlier still and needs an external reference (light or screen clock) to measure. Indoors the exposure priority made
no difference; with `exposure_auto_priority` 1 the camera may lower its frame rate in dim light, so flights should set it
to 0. JPEG decode on the CPU takes about 19 ms per frame.
