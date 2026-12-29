"""Board camera frames: decoded on the main thread (``decode_frame``), keyframes in color from the JPEG on the request thread."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_match_request_decodes_color_only_from_jpeg():
    import cv2
    from geovins.host import GeovinsHost
    bgr = np.zeros((72, 128, 3), np.uint8)
    bgr[:, :64] = (0, 0, 255)
    ok, jpeg = cv2.imencode('.jpg', bgr)
    assert ok
    seen = []
    host = GeovinsHost.__new__(GeovinsHost)          # only match_request is exercised
    host.client = lambda request, image: seen.append(image.shape) or 'reply'
    assert host.match_request({}, None, jpeg.tobytes()) == 'reply'
    assert host.match_request({}, bgr, None) == 'reply'
    assert seen == [(72, 128, 3), (72, 128, 3)]
    gray = cv2.imdecode(np.frombuffer(jpeg.tobytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    color_then_gray = cv2.cvtColor(cv2.imdecode(np.frombuffer(jpeg.tobytes(), np.uint8), cv2.IMREAD_COLOR),
                                   cv2.COLOR_BGR2GRAY)
    # equal to within rounding except at sharp chroma edges (camera frames: mean |diff| 0.000, max 6)
    assert np.abs(gray.astype(int) - color_then_gray.astype(int)).mean() < 0.5


def test_decode_frame_grayscale_or_color_and_checks_size():
    import cv2
    import pytest
    from geovins.host import decode_frame
    ok, jpeg = cv2.imencode('.jpg', np.full((72, 128, 3), 90, np.uint8))
    assert ok
    assert decode_frame(jpeg.tobytes(), True, (72, 128)).shape == (72, 128)
    assert decode_frame(jpeg.tobytes(), False, (72, 128)).shape == (72, 128, 3)
    with pytest.raises(ValueError):
        decode_frame(jpeg.tobytes(), True, (720, 1280))
    with pytest.raises(ValueError):
        decode_frame(b'not a jpeg', True, (72, 128))
