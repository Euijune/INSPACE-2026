"""GeoVINS† desktop–board link format and board data layout (no board, no simulator)."""
import json
from pathlib import Path
import socket
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from geovins import link  # noqa: E402


def test_control_and_image_framing():
    a, b = socket.socketpair()
    try:
        link.send_json(a, b'C', dict(tag='x', image_codec=link.IMAGE_CODEC))
        link.send(a, b'E')
        kind, payload = link.recv(b)
        assert kind == b'C' and json.loads(payload.decode())['tag'] == 'x'
        kind, payload = link.recv(b)
        assert kind == b'E' and payload == b''
        jpeg = b'\xff\xd8' + bytes(1000) + b'\xff\xd9'
        sender = threading.Thread(target=link.send_frame, args=(a, jpeg, 123, 456, .01))
        sender.start()
        capture, sent, data, timing = link.receive_frame(b)
        sender.join()
        assert (capture, sent, data) == (123, 456, jpeg) and timing['jpeg_bytes'] == len(jpeg)
    finally:
        a.close()
        b.close()


def test_board_data_layout():
    sync = (ROOT / 'scripts' / 'board' / 'sync_data.sh').read_text()
    for part in ('/maps/*/*.tif.data.npy', '/weights/***', '/geovins/tiles/***'):
        assert part in sync
    for surface in (ROOT / 'configs' / 'regain' / 'surfaces').glob('*.json'):
        assert json.loads(surface.read_text())['dop_path'].startswith('maps/')
