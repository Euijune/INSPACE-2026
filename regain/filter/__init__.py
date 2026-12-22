"""Native filter interface.

- ``session.NativeSession``: one ``native_regain`` process and its line protocol.
- ``packets``: geographic pose packets (``YB``/``YE``) built from ranked matcher candidates.
- ``frontend``: FAST + KLT front end and map-track bearings.
- ``bootstrap``: stationary start state and native configuration files.
- ``estimator.Estimator``: bootstrap, map keyframes, joint initialization, catch-up and swap.
"""
