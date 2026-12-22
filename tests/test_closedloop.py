"""Closed-loop link format and board host helpers (no board, no simulator)."""
import json
from pathlib import Path
import socket
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'drivers' / 'closedloop' / 'board'))
sys.path.insert(0, str(ROOT / 'drivers' / 'closedloop'))
sys.path.insert(0, str(ROOT))

import link  # noqa: E402


def test_control_and_image_framing():
    a, b = socket.socketpair()
    try:
        link.send_json(a, b'C', dict(tag='x', image_codec=link.IMAGE_CODEC))
        link.send(a, b'I', link.IMU.pack(5, 4, 1., 2., 3., 4., 5., 6.))
        kind, payload = link.recv(b)
        assert kind == b'C' and json.loads(payload.decode())['tag'] == 'x'
        kind, payload = link.recv(b)
        assert kind == b'I' and link.IMU.unpack(payload)[:3] == (5, 4, 1.)
        jpeg = b'\xff\xd8' + bytes(1000) + b'\xff\xd9'
        sender = threading.Thread(target=link.send_frame, args=(a, jpeg, 123, 456, .01))
        sender.start()
        capture, sent, data, timing = link.receive_frame(b)
        sender.join()
        assert (capture, sent, data) == (123, 456, jpeg) and timing['jpeg_bytes'] == len(jpeg)
    finally:
        a.close()
        b.close()


def test_sim_clock_and_imu_intake():
    import host
    clock = host.SimClock()
    assert clock() == 0 and clock.origin_s() is None
    clock.sync(10000000)
    assert abs(clock() - 10000000) < 50000
    intake = host.ImuIntake(max_age_s=1.)
    for t in (0., .5, 1.2, 2.):
        intake.put([t, 0, 0, 0, 0, 0, 9.8])
    assert [row[0] for row in intake.drain()] == [1.2, 2.]
    assert intake.stats()['discarded'] == 2


def test_closedloop_config_and_board_table():
    settings = json.loads((ROOT / 'configs' / 'closedloop' / 'flight.json').read_text())
    from regain import config
    config.method_operator(settings['method'])
    for key in ('control_port', 'image_port', 'initialization_timeout_s', 'output_max_age_ms', 'stop_phases'):
        assert key in settings['link']
    rows = [line.split('\t') for line in (ROOT / 'scripts' / 'data_links' / 'board.tsv').read_text().splitlines()
            if line and not line.startswith('#')]
    assert all(len(row) == 2 and row[1].startswith('~/') for row in rows)
    regions = {Path(row[0]).parts[1] for row in rows if row[0].startswith('maps/')}
    surfaces = {path.stem for path in (ROOT / 'configs' / 'regain' / 'surfaces').glob('*.json')}
    assert surfaces <= regions
