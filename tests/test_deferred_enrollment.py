from unittest.mock import Mock

import numpy as np

from vcount import pipeline as module
from vcount.detector import Detection
from vcount.pipeline import Pipeline
from vcount.tracker import Track


def test_conflicting_evidence_restarts_candidate_and_preserves_confirmed_sighting(monkeypatch):
    """Two people can occupy the same box. Only compatible embeddings confirm enrollment."""
    known, fleeting, newcomer = np.eye(3, dtype=np.float32)
    store = Mock()
    store.load_faces.return_value = [(1, known)]
    store.add_face.return_value = 2
    embedder = Mock()
    embedder.embed.side_effect = [fleeting, newcomer, newcomer]
    cfg = dict(experimental_deferred_enrollment=True, min_face_px=32,
               registration_min_quality=0.5, match_threshold=0.4,
               track_max_age_s=1.0, exit_grace_s=2.0)
    pipe = Pipeline(cfg, Mock(), embedder, store)
    box = np.array([20, 20, 180, 180], dtype=np.float32)
    det = Detection(box, 1.0, np.zeros((5, 2)))
    track = Track(1, det, 0.0, 0.0, box.copy())
    frame = np.zeros((220, 220, 3), dtype=np.uint8)
    track.first_crop = module.crop_face(frame, box)
    monkeypatch.setattr(module, 'align_face', lambda frame, det: frame)
    monkeypatch.setattr(module, 'face_quality', lambda det, aligned: 1.0)
    monkeypatch.setattr('vcount.align.frontalness', lambda kps: 1.0)
    pipe._recognise(track, frame, 0.0)
    frame.fill(1)
    pipe._recognise(track, frame, 0.1)
    store.add_face.assert_not_called()
    track.det = Detection(box + 5, 1.0, det.kps)
    frame.fill(2)
    pipe._recognise(track, frame, 0.2)
    assert track.face_id == 2 and track.pending_embedding is None
    assert store.add_face.call_count == 1 and embedder.embed.call_count == 3
    assert store.add_face.call_args.args[1] == track.first_t == 0.1
    np.testing.assert_array_equal(track.first_bbox, box)
    assert np.all(track.first_crop == 1)
