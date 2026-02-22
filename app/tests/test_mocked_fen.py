import base64

import cv2
import numpy as np
from fastapi.testclient import TestClient

import app.main as main


client = TestClient(main.app)


def _tiny_png_b64() -> str:
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    ok, buf = cv2.imencode('.png', img)
    assert ok
    return base64.b64encode(buf.tobytes()).decode('utf-8')


def test_fen_base64_mock(monkeypatch):
    def fake(_img):
        return {
            'fen': '8/8/8/8/8/8/8/8',
            'orientation': 'black',
            'board_bbox': [0, 0, 10, 10],
            'confidence_summary': {'mean_square_confidence': 0.9},
            'warnings': [],
            'piece_counts': {'empty': 64},
        }

    monkeypatch.setattr(main, 'infer_fen_from_image', fake)
    r = client.post('/fen/base64', json={'image_base64': _tiny_png_b64()})
    assert r.status_code == 200
    assert r.json()['fen'] == '8/8/8/8/8/8/8/8'
