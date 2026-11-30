import json
import sqlite3
import numpy as np
import pytest

from vcount.store import Store
from vcount.visits import Event


def test_store_face_and_event(tmp_path):
    out_dir = tmp_path / "out"
    store = Store(str(out_dir))

    # Add face
    emb = np.random.randn(512).astype(np.float32)
    fid = store.add_face(emb, video_s=1.23)
    assert fid == 1

    # Verify loaded faces
    faces = store.load_faces()
    assert len(faces) == 1
    assert faces[0][0] == 1
    assert np.allclose(faces[0][1], emb)

    # Add entry and exit events
    crop = np.zeros((40, 40, 3), dtype=np.uint8)
    ev_entry = Event(face_id=1, event="entry", video_time_s=1.23, bbox=np.array([10, 20, 50, 60]), crop=crop)
    store.add_event(ev_entry)

    ev_exit = Event(face_id=1, event="exit", video_time_s=5.67, bbox=np.array([10, 20, 50, 60]), crop=crop)
    store.add_event(ev_exit)
    store.close()

    # Verify database
    db = sqlite3.connect(out_dir / "visitors.db")
    rows = db.execute("SELECT face_id, event, video_time_s, crop FROM events ORDER BY id").fetchall()
    assert len(rows) == 2
    assert rows[0][0] == 1 and rows[0][1] == "entry"
    assert rows[1][0] == 1 and rows[1][1] == "exit"

    # Verify crops exist on disk
    assert (out_dir / rows[0][3]).exists()
    assert (out_dir / rows[1][3]).exists()

    # Verify events.jsonl
    lines = (out_dir / "events.jsonl").read_text().splitlines()
    assert len(lines) == 2
    j1 = json.loads(lines[0])
    assert j1["face_id"] == 1
    assert j1["event"] == "entry"
    assert j1["video_time_s"] == 1.23
    assert j1["bbox"] == [10, 20, 50, 60]


def test_store_startup_reconciliation_heals_log_and_jsonl(tmp_path):
    out_dir = tmp_path / "out"
    store = Store(str(out_dir))

    emb = np.random.randn(512).astype(np.float32)
    fid = store.add_face(emb, video_s=1.0)
    crop = np.zeros((40, 40, 3), dtype=np.uint8)
    ev_entry = Event(face_id=fid, event="entry", video_time_s=1.0, bbox=np.array([10, 20, 50, 60]), crop=crop)
    store.add_event(ev_entry)
    store.close()

    # Now intentionally truncate events.jsonl and events.log to simulate partial fsync failure
    jsonl_path = out_dir / "events.jsonl"
    log_path = out_dir / "events.log"
    assert jsonl_path.exists()
    assert log_path.exists()

    # Clear both text files while leaving visitors.db intact
    jsonl_path.write_text("")
    log_path.write_text("")

    # Reopen Store into same directory: startup reconciliation should heal both
    store2 = Store(str(out_dir))
    store2.close()

    # Verify healed events.jsonl
    healed_jsonl = jsonl_path.read_text().strip().splitlines()
    assert len(healed_jsonl) == 1
    rec = json.loads(healed_jsonl[0])
    assert rec["face_id"] == fid
    assert rec["event"] == "entry"

    # Verify healed events.log
    healed_log = log_path.read_text().strip().splitlines()
    assert len(healed_log) >= 1
    assert any("entry" in line and f"face_id={fid}" in line for line in healed_log)

