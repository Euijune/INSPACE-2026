"""REGAIN: geographic pose measurements for an OpenVINS-based filter with rejection-triggered
inflation of the shared global-translation covariance.

Modules (import what you need; heavy dependencies load lazily):

- ``paths``: repository, data, run and board locations (environment variables with defaults).
- ``config``: observation noise R, comparison methods, delay schedules, routes, joint-initialization settings.
- ``rasters``, ``surface``: orthophoto/DSM access (GeoTIFF or array-backed copies).
- ``matching``: ALIKED tracking matcher, SuperPoint crop matcher, patch matcher, seed matcher.
- ``filter``: native filter session and protocol, measurement packets, front end, estimator.
- ``joint_init``: joint geographic initialization solver interface.
- ``host``: sensor-event host that schedules map requests and applies responses.
- ``catchup``: tracking requests while a new session catches up.
- ``recording``: recording bundle I/O and the recorded mission phases.
- ``replay``: logical and real-time replay loops, recorded initialization responses.
- ``scoring``: per-run error, consistency, update-gap and gate-decision metrics.
"""
__version__ = '1.0.0'
