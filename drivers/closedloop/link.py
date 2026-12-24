"""Wire format between the desktop relay and the board host of a closed-loop flight.

The desktop opens two TCP connections to the board:

- control: small messages in both directions, each ``<kind: 1 byte><length: uint32 LE><payload>``;
- image: desktop to board only, C270-style JPEG frames (``send_frame``/``receive_frame``). The desktop
  sends the newest frame not yet sent whenever the connection is free (keep-last-1 across the link).

Control messages:

========  =========  ==============================================================================
kind      direction  payload
========  =========  ==============================================================================
``C``     d -> b     JSON flight configuration (calibration, launch pose, route, method)
``I``     d -> b     ``IMU`` struct: desktop simulation clock at send, sample stamp (us), gyro, accel
``P``     d -> b     mission event JSON (``/regain/mission/events``)
``S``     d -> b     known-start JSON (``/regain/mission/known_start``)
``E``     d -> b     end of the flight
``R``     b -> d     JSON, once: the host and its matchers are ready
``V``     b -> d     JSON external-vision output ``{'ev': ..., 'board_now_us': ...}``
``Q``     b -> d     JSON host status (after events and at least every 0.1 s)
``X``     b -> d     JSON host failure
``M``     b -> d     mission event JSON of the board's supervisor (GeoVINS† MAVLink flights)
``G``     b -> d     JSON ``remaining_wall_s`` of a landing after an abort (board supervisor)
``D``     b -> d     JSON mission result (board supervisor), once
========  =========  ==============================================================================

``I``, ``P``, ``S`` and ``V`` belong to the 2D-rigid REGAIN closed loop (``drivers/closedloop``), whose desktop relay
still forwards the IMU and publishes the external vision. GeoVINS† flights use ``C``, ``R``, ``Q``, ``X``, ``M``,
``G``, ``D`` and ``E``: the board talks to PX4 itself over MAVLink.

Python 3.6 compatible (the board side runs on JetPack 4.6).
"""
import json
import struct
import time

HEAD = struct.Struct('<cI')
IMU = struct.Struct('<qq6d')            # desktop sim clock at send (us), sample stamp (us), wx wy wz ax ay az
FRAME = struct.Struct('<4sqqIQ')        # magic, capture stamp (us), desktop sim clock at send (us), JPEG bytes, encode ns
FRAME_TRAILER = struct.Struct('<Q')     # desktop send duration (ns)
FRAME_MAGIC = b'RGJ1'
MAX_JPEG_BYTES = 4 * 1024 * 1024
IMAGE_CODEC = 'regain-c270-jpeg-v1'


def send(sock, kind, payload=b''):
    sock.sendall(HEAD.pack(kind, len(payload)) + payload)


def send_json(sock, kind, value):
    send(sock, kind, json.dumps(value, allow_nan=False, default=float).encode())


def recv_exact(sock, count):
    data = bytearray(count)
    view = memoryview(data)
    got = 0
    while got < count:
        n = sock.recv_into(view[got:], count - got)
        if n == 0:
            raise ConnectionError('peer closed the connection')
        got += n
    return bytes(data)


def recv(sock):
    kind, count = HEAD.unpack(recv_exact(sock, HEAD.size))
    return kind, recv_exact(sock, count) if count else b''


def send_frame(sock, jpeg, capture_us, sim_now_us, encode_s):
    """One JPEG frame on the image connection."""
    if not 0 < len(jpeg) <= MAX_JPEG_BYTES:
        raise ValueError('invalid JPEG length')
    started = time.perf_counter()
    sock.sendall(FRAME.pack(FRAME_MAGIC, int(capture_us), int(sim_now_us), len(jpeg), int(round(encode_s * 1e9))))
    sock.sendall(jpeg)
    sock.sendall(FRAME_TRAILER.pack(int(round((time.perf_counter() - started) * 1e9))))


def receive_frame(sock):
    """``(capture_us, desktop_send_sim_us, jpeg bytes, timing)`` of the next frame on the image connection."""
    magic, capture_us, sent_us, size, encode_ns = FRAME.unpack(recv_exact(sock, FRAME.size))
    if magic != FRAME_MAGIC or not 0 < size <= MAX_JPEG_BYTES:
        raise ValueError('unexpected image framing')
    started = time.perf_counter()
    jpeg = recv_exact(sock, size)
    received = time.perf_counter()
    send_ns, = FRAME_TRAILER.unpack(recv_exact(sock, FRAME_TRAILER.size))
    return capture_us, sent_us, jpeg, dict(jpeg_bytes=size, jpeg_encode_s=encode_ns / 1e9,
                                           jpeg_send_s=send_ns / 1e9, jpeg_receive_s=received - started)
