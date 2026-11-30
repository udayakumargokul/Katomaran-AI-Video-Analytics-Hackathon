import numpy as np
import pytest

from vcount.detector import Detection
from vcount.pipeline import unmirror
from vcount.align import ARCFACE_DST, similarity_transform, frontalness, sharpness, face_quality


def test_detection_dataclass():
    box = np.array([10.0, 20.0, 50.0, 80.0], dtype=np.float32)
    kps = np.zeros((5, 2), dtype=np.float32)
    det = Detection(bbox=box, score=0.85, kps=kps)
    assert det.size == min(40.0, 60.0) == 40.0
    assert det.score == 0.85


def test_unmirror():
    box = np.array([10.0, 20.0, 60.0, 90.0], dtype=np.float32)
    # kps: left eye, right eye, nose, left mouth, right mouth
    kps = np.array([
        [20.0, 30.0],
        [50.0, 30.0],
        [35.0, 50.0],
        [25.0, 70.0],
        [45.0, 70.0]
    ], dtype=np.float32)
    det = Detection(bbox=box, score=0.9, kps=kps)
    width = 100
    unmirrored = unmirror([det], width)
    assert len(unmirrored) == 1
    u = unmirrored[0]
    # width - x2, y1, width - x1, y2
    assert u.bbox[0] == 100 - 60
    assert u.bbox[2] == 100 - 10
    assert u.bbox[1] == 20.0
    assert u.bbox[3] == 90.0
    # Left eye and right eye swap
    assert u.kps[0, 0] == 100 - 50.0  # swapped from right eye


def test_similarity_transform():
    src = np.array([[10, 10], [20, 10], [15, 20], [12, 25], [18, 25]], dtype=np.float32)
    dst = ARCFACE_DST
    m = similarity_transform(src, dst)
    assert m.shape == (2, 3)
    # Check transformed points
    pts = np.hstack([src, np.ones((len(src), 1))])
    warped = (m @ pts.T).T
    assert warped.shape == (5, 2)


def test_frontalness_and_quality():
    # Symmetric frontal face landmarks
    kps = np.array([
        [30.0, 50.0],  # left eye
        [70.0, 50.0],  # right eye
        [50.0, 65.0],  # nose exactly midway
        [35.0, 80.0],
        [65.0, 80.0]
    ], dtype=np.float32)
    f_score = frontalness(kps)
    assert f_score == pytest.approx(1.0, abs=1e-3)

    # Extreme profile face
    profile_kps = np.array([
        [30.0, 50.0],
        [70.0, 50.0],
        [31.0, 65.0],  # nose right on eye
        [31.0, 80.0],
        [32.0, 80.0]
    ], dtype=np.float32)
    assert frontalness(profile_kps) < 0.2

    # Quality check
    dummy_aligned = np.ones((112, 112, 3), dtype=np.uint8) * 128
    det = Detection(bbox=np.array([0, 0, 100, 100]), score=0.9, kps=kps)
    q = face_quality(det, dummy_aligned)
    assert 0.0 <= q <= 1.0
