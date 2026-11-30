import numpy as np
import pytest

from vcount.detector import Detection
from vcount.tracker import Tracker, Track, iou


def test_iou_computation():
    a = np.array([[0, 0, 10, 10]], dtype=float)
    b = np.array([[0, 0, 10, 10], [5, 5, 15, 15], [20, 20, 30, 30]], dtype=float)
    m = iou(a, b)
    assert m.shape == (1, 3)
    assert m[0, 0] == pytest.approx(1.0, abs=1e-4)
    assert 0.1 < m[0, 1] < 0.2
    assert m[0, 2] == pytest.approx(0.0, abs=1e-4)


def test_tracker_lifecycle():
    tracker = Tracker(max_age_s=1.0, iou_threshold=0.3)
    det1 = Detection(np.array([100, 100, 200, 200], dtype=float), 0.9, np.zeros((5, 2)))
    
    # Frame 1: New detection creates a track
    matched, new, removed = tracker.update([det1], t=1.0)
    assert len(new) == 1
    assert len(matched) == 0
    assert len(removed) == 0
    tr = new[0]
    assert tr.track_id == 1

    # Frame 2: Overlapping detection matches existing track
    det2 = Detection(np.array([105, 105, 205, 205], dtype=float), 0.9, np.zeros((5, 2)))
    matched, new, removed = tracker.update([det2], t=1.2)
    assert len(matched) == 1
    assert len(new) == 0
    assert matched[0].track_id == 1
    assert matched[0].last_t == 1.2

    # Frame 3: Missing detection for 0.5s -> track kept
    matched, new, removed = tracker.update([], t=1.7)
    assert len(tracker.tracks) == 1
    assert len(removed) == 0

    # Frame 4: Missing detection for > 1.0s -> track removed
    matched, new, removed = tracker.update([], t=2.5)
    assert len(removed) == 1
    assert removed[0].track_id == 1
    assert len(tracker.tracks) == 0
