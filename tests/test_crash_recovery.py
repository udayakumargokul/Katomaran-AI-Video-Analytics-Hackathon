import cv2
import json
import signal
import sqlite3
import subprocess
import sys
import numpy as np
import pytest

from vcount.store import Store
from vcount.visits import Event
from eval import check_output, check_after_kill


def test_crash_recovery_atomicity(tmp_path):
    out_dir = tmp_path / "out"
    store = Store(str(out_dir))

    # Add 1 face
    emb = np.random.randn(512).astype(np.float32)
    fid = store.add_face(emb, 1.0)

    # Add entry event
    crop = np.zeros((50, 50, 3), dtype=np.uint8)
    ev = Event(face_id=fid, event="entry", video_time_s=1.0, bbox=np.array([10, 10, 60, 60]), crop=crop)
    store.add_event(ev)

    # Simulate sudden process termination (no store.close(), no normal shutdown)
    # Check with check_after_kill
    problems, open_faces = check_after_kill(out_dir)
    assert not problems, f"Integrity problems found right after simulated kill: {problems}"
    assert fid in open_faces

    # Startup reconciliation: create a new Store into the same directory and finish visit
    store2 = Store(str(out_dir))
    ev_exit = Event(face_id=fid, event="exit", video_time_s=5.0, bbox=np.array([10, 10, 60, 60]), crop=crop)
    store2.add_event(ev_exit)
    store2.close()

    # Verify output check passes completely
    problems2, summary = check_output(out_dir, open_at_kill=frozenset({fid}))
    assert not problems2, f"Integrity problems after startup reconciliation: {problems2}"


@pytest.mark.parametrize(("stage", "committed"), [
    ("crop", 0), ("published", 0), ("jsonl", 1), ("audit", 1),
    ("torn_audit", 1), ("complete", 1),
])
def test_sigkill_during_event_publication(tmp_path, stage, committed):
    script = """
import os
import signal
import sys
from unittest.mock import patch

import numpy as np
from vcount.store import Store
from vcount.visits import Event

store = Store(sys.argv[1])
stage = sys.argv[2]
event = Event(1, "entry", 1.0, np.array([0, 0, 10, 10]), np.zeros((10, 10, 3), np.uint8))
store.add_face(np.ones(512, np.float32), 1.0)

def kill(*args):
    os.kill(os.getpid(), signal.SIGKILL)

def tear(*args):
    os.write(store.jsonl.fileno(), b'{"face_id":')
    kill()

def after_publish(*args):
    original_replace(*args)
    kill()

def tear_audit(*args):
    os.write(store._handler.stream.fileno(), b"partial audit")
    kill()

original_replace = os.replace
if stage == "complete":
    store.add_event(event)
    kill()
if stage == "crop":
    injection = patch("vcount.store.os.replace", kill)
elif stage == "published":
    injection = patch("vcount.store.os.replace", after_publish)
elif stage == "torn_audit":
    injection = patch.object(store.log, "info", tear_audit)
elif stage == "jsonl":
    injection = patch.object(store.jsonl, "write", tear)
else:
    injection = patch.object(store.log, "info", kill)
with injection:
    store.add_event(event)
"""
    proc = subprocess.run([sys.executable, "-c", script, str(tmp_path), stage], check=False)
    assert proc.returncode == -signal.SIGKILL
    assert check_after_kill(tmp_path)[0] == []

    with sqlite3.connect(f"file:{tmp_path}/visitors.db?mode=ro", uri=True) as db:
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert db.execute("SELECT COUNT(*) FROM events").fetchone()[0] == committed

    jsonl_path = tmp_path / "events.jsonl"
    log_path = tmp_path / "events.log"
    jsonl_before, audit_before = jsonl_path.read_bytes(), log_path.read_bytes()
    if stage in ("crop", "published"):
        assert jsonl_before == audit_before == b""
    elif stage == "jsonl":
        assert jsonl_before == b'{"face_id":' and audit_before == b""
    else:
        record = json.loads(jsonl_before)
        assert record["face_id"] == 1 and record["event"] == "entry"
        if stage == "complete":
            assert audit_before.decode().endswith(f"crop={record['crop']}\n")
        else:
            assert audit_before == (b"partial audit" if stage == "torn_audit" else b"")
    published = list(tmp_path.glob("logs/entries/*/*.jpg"))
    assert len(published) == int(stage != "crop")
    crop_before = {p: p.read_bytes() for p in published}
    recovered = None
    for _ in range(2):
        reopened = Store(tmp_path)
        assert reopened.db.execute("SELECT COUNT(*) FROM events").fetchone()[0] == committed
        reopened.close()
        jsonl = (tmp_path / "events.jsonl").read_text().splitlines()
        log = (tmp_path / "events.log").read_text().splitlines()
        assert len(jsonl) == len(log) == committed
        if committed:
            crop = json.loads(jsonl[0])["crop"]
            assert log[0].endswith(f"crop={crop}")
            assert cv2.imread(str(tmp_path / crop)) is not None
        snapshot = (jsonl_path.read_bytes(), log_path.read_bytes())
        if recovered is not None:
            assert snapshot == recovered
        recovered = snapshot
        assert all(p.read_bytes() == data for p, data in crop_before.items())
