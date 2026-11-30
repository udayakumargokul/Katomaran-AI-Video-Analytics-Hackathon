import numpy as np
import pytest

from vcount.visits import Visits, Event, Visit


def test_visit_entry_and_exit_lifecycle():
    visits = Visits(exit_grace_s=2.0)
    bbox = np.array([10, 20, 50, 60])
    crop = np.zeros((40, 40, 3), dtype=np.uint8)

    # First sighting -> triggers entry event
    ev = visits.seen(face_id=1, t=10.0, bbox=bbox, crop=crop,
                     entry_t=10.0, entry_bbox=bbox, entry_crop=crop)
    assert ev is not None
    assert ev.event == "entry"
    assert ev.face_id == 1
    assert ev.video_time_s == 10.0

    # Continued sighting within grace -> returns None (no duplicate entry)
    ev2 = visits.seen(face_id=1, t=11.0, bbox=bbox, crop=crop,
                      entry_t=10.0, entry_bbox=bbox, entry_crop=crop)
    assert ev2 is None

    # Check expire before grace period -> nothing expired
    expired = visits.expire(t=12.5)
    assert len(expired) == 0

    # Check expire after grace period (last seen 11.0, current 13.5 > 11.0 + 2.0)
    expired = visits.expire(t=13.5)
    assert len(expired) == 1
    ex_ev = expired[0]
    assert ex_ev.event == "exit"
    assert ex_ev.face_id == 1
    assert ex_ev.video_time_s == 11.0  # exit stamped at last sighting


def test_visit_close_all():
    visits = Visits(exit_grace_s=2.0)
    bbox = np.array([10, 20, 50, 60])
    crop = np.zeros((40, 40, 3), dtype=np.uint8)

    visits.seen(face_id=1, t=5.0, bbox=bbox, crop=crop, entry_t=5.0, entry_bbox=bbox, entry_crop=crop)
    visits.seen(face_id=2, t=6.0, bbox=bbox, crop=crop, entry_t=6.0, entry_bbox=bbox, entry_crop=crop)

    closed = visits.close_all()
    assert len(closed) == 2
    fids = {ev.face_id for ev in closed}
    assert fids == {1, 2}
    assert all(ev.event == "exit" for ev in closed)
    assert len(visits.open) == 0
