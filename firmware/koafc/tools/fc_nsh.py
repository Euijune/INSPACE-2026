#!/usr/bin/env python3
"""Run PX4 NSH commands over MAVLink SERIAL_CONTROL without an interactive shell.

Usage: fc_nsh.py [--port PORT] [--baud B] [--timeout S] CMD [CMD ...]
Prints "### <cmd>" followed by the console output for each command.
The default port is the KOA FC by-id path, not a fixed ttyACM number.
"""
import argparse
import sys
import time

from pymavlink import mavutil

DEFAULT_PORT = "/dev/serial/by-id/usb-Koadrone_KoaFC_0-if00"
DEV_SHELL = mavutil.mavlink.SERIAL_CONTROL_DEV_SHELL
FLAGS = (mavutil.mavlink.SERIAL_CONTROL_FLAG_EXCLUSIVE
         | mavutil.mavlink.SERIAL_CONTROL_FLAG_RESPOND
         | mavutil.mavlink.SERIAL_CONTROL_FLAG_MULTI)


def send_text(mav, text):
    data = text.encode()
    while data:
        chunk, data = data[:70], data[70:]
        buf = list(chunk) + [0] * (70 - len(chunk))
        mav.mav.serial_control_send(DEV_SHELL, FLAGS, 0, 0, len(chunk), buf)


def poll(mav):
    # An empty SERIAL_CONTROL keeps the shell attached and asks for output.
    mav.mav.serial_control_send(DEV_SHELL, FLAGS, 0, 0, 0, [0] * 70)


def read_until_idle(mav, idle_s, max_s):
    out = []
    start = last = time.time()
    while time.time() - start < max_s:
        msg = mav.recv_match(type="SERIAL_CONTROL", blocking=True, timeout=0.05)
        if msg is not None and msg.count > 0:
            out.append(bytes(msg.data[: msg.count]).decode("utf-8", "replace"))
            last = time.time()
            continue
        if time.time() - last > idle_s:
            break
        poll(mav)
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=DEFAULT_PORT)
    ap.add_argument("--baud", type=int, default=57600)
    ap.add_argument("--timeout", type=float, default=8.0)
    ap.add_argument("--idle", type=float, default=0.6)
    ap.add_argument("cmds", nargs="+")
    a = ap.parse_args()

    mav = mavutil.mavlink_connection(a.port, baud=a.baud, source_system=255, source_component=190)
    hb = mav.wait_heartbeat(timeout=10)
    if hb is None:
        sys.exit("no heartbeat on " + a.port)
    print(f"# heartbeat sys={mav.target_system} comp={mav.target_component} "
          f"autopilot={hb.autopilot} type={hb.type} base_mode={hb.base_mode}", flush=True)
    send_text(mav, "\n")
    read_until_idle(mav, 0.5, 2.0)  # drain banner / prompt
    for cmd in a.cmds:
        send_text(mav, cmd + "\n")
        text = read_until_idle(mav, a.idle, a.timeout)
        text = text.replace("\r", "")
        print(f"### {cmd}\n{text}", flush=True)
    # release the shell
    mav.mav.serial_control_send(DEV_SHELL, 0, 0, 0, 0, [0] * 70)
    mav.close()


if __name__ == "__main__":
    main()
