"""Everything written to --out: visitors.db, events.jsonl, events.log and the face crops."""
import json
import logging
import os
import queue
import sqlite3
import tempfile
import threading
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS faces(face_id INTEGER PRIMARY KEY, created_video_s REAL, created_at TEXT, embedding BLOB);
CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, face_id INTEGER, event TEXT, video_time_s REAL,
    x1 INTEGER, y1 INTEGER, x2 INTEGER, y2 INTEGER, crop TEXT, created_at TEXT);
"""


def now_iso():
    return datetime.now().isoformat(timespec="seconds")


def _sync_directory(path):
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _replace_file(path, content):
    temp = tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False)
    staged = Path(temp.name)
    try:
        with temp:
            temp.write(content)
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(staged, path)
        _sync_directory(path.parent)
    finally:
        staged.unlink(missing_ok=True)


def _event_line(face_id, event, video_time_s, bbox, crop):
    return json.dumps({
        "face_id": face_id, "event": event, "video_time_s": video_time_s, "bbox": bbox, "crop": crop,
    }) + "\n"


def _event_message(face_id, event, video_time_s, bbox, crop):
    return f"t={video_time_s:.2f} {event} face_id={face_id} bbox={bbox} crop={crop}"


class Store:
    def __init__(self, out_dir):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.out / "visitors.db", timeout=10.0)
        self.db.execute("PRAGMA journal_mode = WAL;")
        self.db.execute("PRAGMA synchronous = FULL;")
        self.db.executescript(SCHEMA)
        self._reconcile_jsonl()
        self.jsonl = open(self.out / "events.jsonl", "a", encoding="utf-8")

        self.log = logging.getLogger(f"vcount.{self.out.resolve()}")
        self.log.setLevel(logging.INFO)
        self.log.propagate = False
        self._handler = logging.FileHandler(self.out / "events.log", encoding="utf-8")
        self._handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        self.log.addHandler(self._handler)

        # Background worker for optional heavy full-frame PNG writes
        self._frame_queue = queue.Queue(maxsize=16)
        self._frame_worker = threading.Thread(target=self._save_frame_worker, daemon=True)
        self._frame_worker.start()

    def _save_frame_worker(self):
        while True:
            item = self._frame_queue.get()
            if item is None:
                break
            path, frame = item
            try:
                cv2.imwrite(str(path), frame)
            except Exception:
                pass
            self._frame_queue.task_done()

    def _reconcile_jsonl(self):
        """Recover both file logs from committed rows, retaining complete diagnostic messages."""
        rows = [
            (face_id, event, t, [x1, y1, x2, y2], crop)
            for face_id, event, t, x1, y1, x2, y2, crop in self.db.execute(
                "SELECT face_id, event, video_time_s, x1, y1, x2, y2, crop FROM events ORDER BY id"
            )
        ]
        jsonl_path = self.out / "events.jsonl"
        jsonl = "".join(_event_line(*row) for row in rows).encode("utf-8")
        old_jsonl = jsonl_path.read_bytes() if jsonl_path.exists() else b""
        if old_jsonl != jsonl:
            _replace_file(jsonl_path, jsonl)

        log_path = self.out / "events.log"
        old_log = log_path.read_bytes() if log_path.exists() else b""
        log_text = old_log.decode("utf-8", errors="replace")
        expected = Counter(_event_message(*row) for row in rows)
        lines = []
        for line in log_text.splitlines(keepends=True):
            if not line.endswith("\n"):
                continue
            message = line.rstrip("\n").split(" ", 2)[-1]
            fields = message.split(" ", 3)
            if len(fields) == 4 and fields[0].startswith("t=") and fields[1] in ("entry", "exit"):
                if not expected[message]:
                    continue
                expected[message] -= 1
            lines.append(line)
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S,%f")[:-3]
        lines.extend(f"{stamp} {message}\n" for message in expected.elements())
        log = "".join(lines).encode("utf-8")
        if log != old_log:
            _replace_file(log_path, log)

    def load_faces(self):
        rows = self.db.execute("SELECT face_id, embedding FROM faces ORDER BY face_id").fetchall()
        return [(fid, np.frombuffer(blob, dtype=np.float32).copy()) for fid, blob in rows]

    def add_face(self, emb, video_s):
        cur = self.db.execute(
            "INSERT INTO faces(created_video_s, created_at, embedding) VALUES (?, ?, ?)",
            (round(video_s, 2), now_iso(), emb.astype(np.float32).tobytes()),
        )
        self.db.commit()
        return cur.lastrowid

    def add_event(self, ev):
        t = round(float(ev.video_time_s), 2)
        bbox = [int(round(v)) for v in ev.bbox]
        folder = "entries" if ev.event == "entry" else "exits"
        stem = f"{ev.face_id}_{ev.event}_{t:.2f}"
        directory = self.out
        for part in ("logs", folder, f"{datetime.now():%Y-%m-%d}"):
            directory = directory / part
            if not directory.is_dir():
                directory.mkdir(exist_ok=True)
                _sync_directory(directory.parent)
        ok, jpeg = cv2.imencode(".jpg", ev.crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise OSError(f"Could not encode JPEG for {stem}")
        with self.db:
            # Reserve the destination while publishing the crop. A replay or rounded
            # timestamp collision must never overwrite a crop referenced by SQLite.
            self.db.execute("BEGIN IMMEDIATE")
            path = directory / f"{stem}.jpg"
            suffix = 1
            while path.exists():
                path = directory / f"{stem}_{suffix}.jpg"
                suffix += 1
            _replace_file(path, jpeg)
            rel = path.relative_to(self.out).as_posix()
            self.db.execute(
                "INSERT INTO events(face_id, event, video_time_s, x1, y1, x2, y2, crop, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (ev.face_id, ev.event, t, *bbox, rel, now_iso()),
            )
        event = (ev.face_id, ev.event, t, bbox, rel)
        self.jsonl.write(_event_line(*event))
        self.jsonl.flush()
        os.fsync(self.jsonl.fileno())
        self.log.info(_event_message(*event))
        os.fsync(self._handler.stream.fileno())

    def flush(self):
        """Commit this frame's rows and sync outputs."""
        if self.db.in_transaction:
            self.db.commit()
        self.jsonl.flush()

    def close(self):
        self.flush()
        self.db.close()
        self.jsonl.close()
        self.log.removeHandler(self._handler)
        self._handler.close()
        if hasattr(self, "_frame_queue"):
            self._frame_queue.put(None)
            self._frame_worker.join(timeout=2)

    def save_frame(self, frame, ev):
        path = self.out / f"logs/frames/{datetime.now():%Y-%m-%d}/{ev.face_id}_{ev.event}_{ev.video_time_s:.2f}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        if hasattr(self, "_frame_queue"):
            try:
                self._frame_queue.put_nowait((path, frame.copy()))
            except queue.Full:
                pass
        else:
            cv2.imwrite(str(path), frame)
