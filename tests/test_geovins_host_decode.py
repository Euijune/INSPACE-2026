"""The board host decodes keyframes in color from the JPEG on the request thread (grayscale frames elsewhere)."""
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
