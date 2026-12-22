#!/usr/bin/env python3
"""Dump or set PX4 parameters over MAVLink (QGC .params text format).

  fc_params.py dump OUT.params
  fc_params.py set NAME VALUE [NAME VALUE ...]   (type taken from the FC's current value)
  fc_params.py get NAME [NAME ...]
"""
import argparse
import struct
import sys
import time

from pymavlink import mavutil

DEFAULT_PORT = "/dev/serial/by-id/usb-Koadrone_KoaFC_0-if00"
M = mavutil.mavlink
INT_TYPES = {M.MAV_PARAM_TYPE_INT8, M.MAV_PARAM_TYPE_UINT8, M.MAV_PARAM_TYPE_INT16,
             M.MAV_PARAM_TYPE_UINT16, M.MAV_PARAM_TYPE_INT32, M.MAV_PARAM_TYPE_UINT32}


def decode(msg):
    # PX4 sends integers bytewise-packed in the float field.
    if msg.param_type in INT_TYPES:
        return struct.unpack("<i", struct.pack("<f", msg.param_value))[0]
    return msg.param_value


def encode(value, ptype):
    if ptype in INT_TYPES:
        return struct.unpack("<f", struct.pack("<i", int(value)))[0]
    return float(value)


def connect(port):
    mav = mavutil.mavlink_connection(port, baud=57600, source_system=255, source_component=190)
    if mav.wait_heartbeat(timeout=10) is None:
        sys.exit("no heartbeat")
    return mav


def dump(mav, out):
    mav.mav.param_request_list_send(mav.target_system, mav.target_component)
    params, total, last = {}, None, time.time()
    while time.time() - last < 3.0:
        msg = mav.recv_match(type="PARAM_VALUE", blocking=True, timeout=0.5)
        if msg is None:
            continue
        last = time.time()
        total = msg.param_count
        params[msg.param_id] = (msg.param_index, decode(msg), msg.param_type)
        if total and len(params) >= total:
            break
    # re-request any missing indices
    if total:
        for idx in sorted(set(range(total)) - {v[0] for v in params.values()}):
            mav.mav.param_request_read_send(mav.target_system, mav.target_component, b"", idx)
            msg = mav.recv_match(type="PARAM_VALUE", blocking=True, timeout=1.0)
            if msg:
                params[msg.param_id] = (msg.param_index, decode(msg), msg.param_type)
    with open(out, "w") as f:
        f.write(f"# Onboard parameters for Vehicle {mav.target_system}\n#\n")
        f.write("# Vehicle-Id Component-Id Name Value Type\n")
        for name in sorted(params):
            _, val, ptype = params[name]
            sval = f"{val:.18g}" if ptype not in INT_TYPES else str(val)
            f.write(f"{mav.target_system}\t{mav.target_component}\t{name}\t{sval}\t{ptype}\n")
    print(f"dumped {len(params)} / {total} params -> {out}")
    return 0 if total and len(params) == total else 1


def get(mav, name):
    for _ in range(3):
        mav.mav.param_request_read_send(mav.target_system, mav.target_component, name.encode(), -1)
        t0 = time.time()
        while time.time() - t0 < 1.5:
            msg = mav.recv_match(type="PARAM_VALUE", blocking=True, timeout=0.5)
            if msg and msg.param_id == name:
                return decode(msg), msg.param_type
    raise SystemExit(f"param {name} not found")


def set_(mav, name, value):
    old, ptype = get(mav, name)
    for _ in range(3):
        mav.mav.param_set_send(mav.target_system, mav.target_component, name.encode(),
                               encode(value, ptype), ptype)
        t0 = time.time()
        while time.time() - t0 < 1.5:
            msg = mav.recv_match(type="PARAM_VALUE", blocking=True, timeout=0.5)
            if msg and msg.param_id == name:
                new = decode(msg)
                print(f"{name}: {old} -> {new}")
                return new
    raise SystemExit(f"set {name} not acknowledged")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=DEFAULT_PORT)
    ap.add_argument("cmd", choices=["dump", "get", "set"])
    ap.add_argument("args", nargs="*")
    a = ap.parse_args()
    mav = connect(a.port)
    if a.cmd == "dump":
        sys.exit(dump(mav, a.args[0]))
    if a.cmd == "get":
        for n in a.args:
            v, t = get(mav, n)
            print(f"{n}\t{v}\t(type {t})")
    if a.cmd == "set":
        if len(a.args) % 2:
            sys.exit("set needs NAME VALUE pairs")
        for n, v in zip(a.args[::2], a.args[1::2]):
            set_(mav, n, v)


if __name__ == "__main__":
    main()
