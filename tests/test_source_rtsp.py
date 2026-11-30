import time
import numpy as np
import pytest

from vcount.source import LiveSource


class MockCapture:
    def __init__(self, frames_to_yield=5, fail_after=None):
        self.frames_to_yield = frames_to_yield
        self.fail_after = fail_after
        self.count = 0
        self.released = False

    def isOpened(self):
        return True

    def read(self):
        if self.count >= self.frames_to_yield or (self.fail_after and self.count >= self.fail_after):
            return False, None
        self.count += 1
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        return True, frame

    def get(self, prop):
        return float(self.count * 40)  # 40 ms per frame (25 fps)

    def release(self):
        self.released = True


def test_live_source_read_and_reconnect():
    caps_created = []

    def mock_open(url):
        # First capture yields 3 frames then drops, second yields 5 frames
        c = MockCapture(frames_to_yield=3 if len(caps_created) == 0 else 5)
        caps_created.append(c)
        return c

    source = LiveSource("rtsp://mock/stream", open_capture=mock_open, reconnect_s=0.1)
    try:
        # Read first batch of frames
        f1 = source.read(timeout=1.0)
        assert f1 is not None
        assert f1[0].shape == (100, 100, 3)

        # Allow reconnection to happen
        time.sleep(0.3)
        # Verify subsequent frames arrive
        f2 = source.read(timeout=1.0)
        assert f2 is not None
        # Monotonic timestamp
        assert f2[1] >= f1[1]
    finally:
        source.close()

    assert len(caps_created) >= 2
    assert all(c.released for c in caps_created)
