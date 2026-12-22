#!/usr/bin/env python3
"""Route-estimator hook that estimates nothing (smoke tests and GNSS-only recordings).

Usage (started by launch_route.py): ``stub_estimator.py RUN_DIR``. It writes the
readiness marker ``RUN_DIR/estimator_ready.json`` at once and then idles until
SIGINT/SIGTERM. It never publishes on the estimator topics, so a closed-loop
flight with this stub ends at the initialization timeout of the hold.
"""
import argparse
import json
from pathlib import Path
import signal
import time

READY_MARKER = "estimator_ready.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    stopping = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stopping.append(True))
    started = time.time()
    staged = args.run_dir / (READY_MARKER + ".tmp")
    staged.write_text(json.dumps({"estimator": "stub", "ready_unix_s": started}) + "\n")
    staged.replace(args.run_dir / READY_MARKER)
    while not stopping:
        time.sleep(0.2)
    (args.run_dir / "stub_estimator_stopped.json").write_text(
        json.dumps({"estimator": "stub", "ran_s": time.time() - started}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
