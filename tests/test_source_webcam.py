import cv2
import numpy as np
import pytest

from vcount import source


@pytest.mark.parametrize("value,kind", [
    (0, "webcam"), ("0", "webcam"), ("/dev/video1", "webcam"),
    ("./0", "video"), ("0.mp4", "video"), ("rtsp://localhost/live", "rtsp"),
])
def test_source_type(value, kind):
    assert source.source_type(value) == kind


def test_webcam_capture_and_release(monkeypatch):
    frame = np.zeros((32, 32, 3), np.uint8)

    class Capture:
        def __init__(self, index, backend):
            assert type(index) is int and index == 0
            self.items = iter([(True, frame), (True, frame), (False, None)])
            self.opened = True

        def isOpened(self):
            return self.opened

        def read(self):
            return next(self.items)

        def release(self):
            self.opened = False

    monkeypatch.setattr(cv2, "VideoCapture", Capture)
    monkeypatch.setattr(source.os.path, "exists", lambda path: True)
    monkeypatch.setattr(source.os, "access", lambda path, mode: True)
    camera = source.open_source("0")
    try:
        assert camera.is_live
        assert camera.read()[1] == 0
        assert camera.read()[1] >= 0
        assert camera.read() is None
        assert camera.ended and camera.error
        assert camera.frames_read == 2
    finally:
        camera.close()
    assert not camera.cap.isOpened()
