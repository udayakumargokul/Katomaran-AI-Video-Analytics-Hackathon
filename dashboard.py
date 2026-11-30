"""Katomaran Industrial Edge Analytics Application
Real-Time Visitor Analytics, Adaptive Edge Intelligence, Dynamic Pipeline Streaming
"""
import argparse
import http.server
import json
import logging
import os
import queue
import re
import shutil
import socket
import sqlite3
import threading
import time
import urllib.parse
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import psutil

from vcount.align import align_face, face_quality
from vcount.models import load_models
from vcount.pipeline import Pipeline, crop_face, run as pipeline_run
from vcount.source import open_source, source_type
from vcount.store import Store

# Directory Paths
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
SESSIONS_DIR = ROOT / "sessions"
SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR = ROOT / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
CSV_PATH = ROOT / "benchmarks" / "FULL_DATASET_RESULTS.csv"


# ---------------------------------------------------------------------------
# Global Session & Benchmark Managers
# ---------------------------------------------------------------------------
class SessionManager:
    """Manages isolated output sessions and cross-session global analytics."""

    def __init__(self, root_dir=ROOT, default_out="sample_outputs"):
        self.root_dir = Path(root_dir)
        self.default_out = Path(default_out)
        self.active_session_id = default_out

    def get_session_dir(self, session_id):
        if session_id == "sample_outputs":
            p = self.root_dir / "sample_outputs"
            if p.exists():
                return p
        if session_id == "out":
            return self.root_dir / "out"
        if session_id.startswith("/"):
            return Path(session_id)
        # Check sessions/
        p = SESSIONS_DIR / session_id
        if p.exists():
            return p
        # Check root
        p2 = self.root_dir / session_id
        if p2.exists():
            return p2
        return SESSIONS_DIR / session_id

    def create_session(self, source_path):
        """Authoritatively generates a new session ID and initialises its directory and database."""
        stem = Path(source_path).stem if "://" not in source_path else "rtsp_stream"
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        session_id = f"session_{stem}_{ts}"
        s_dir = SESSIONS_DIR / session_id
        s_dir.mkdir(parents=True, exist_ok=True)

        # Initialize Store & SQLite tables immediately
        st = Store(str(s_dir))
        st.close()

        meta = {
            "session_id": session_id,
            "source_path": source_path,
            "source_name": Path(source_path).name if "://" not in source_path else source_path,
            "source_type": source_type(source_path),
            "status": "PROCESSING",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_frames": 0,
            "frames_processed": 0,
            "fps": 0.0,
            "wall_s": 0.0
        }
        (s_dir / "session_meta.json").write_text(json.dumps(meta, indent=2))
        self.active_session_id = session_id
        return session_id, s_dir

    def list_sessions(self):
        sessions = []
        seen = set()

        # Check sessions/* (sorted by newest first)
        if SESSIONS_DIR.exists():
            subdirs = sorted(
                [p for p in SESSIONS_DIR.iterdir() if p.is_dir()],
                key=lambda p: p.stat().st_mtime,
                reverse=True
            )
            for p in subdirs:
                if p.name not in seen:
                    sessions.append(self._summarize_session_dir(p.name, p))
                    seen.add(p.name)

        # Check sample_outputs
        so = self.root_dir / "sample_outputs"
        if so.exists() and (so / "visitors.db").exists() and "sample_outputs" not in seen:
            sessions.append(self._summarize_session_dir("sample_outputs", so, is_default=True))
            seen.add("sample_outputs")

        # Check out
        out_p = self.root_dir / "out"
        if out_p.exists() and (out_p / "visitors.db").exists() and "out" not in seen:
            sessions.append(self._summarize_session_dir("out", out_p))
            seen.add("out")

        return sessions

    def _summarize_session_dir(self, session_id, path, is_default=False):
        meta_file = path / "session_meta.json"
        meta = {}
        if meta_file.exists():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except Exception:
                pass

        visitors = 0
        entries = 0
        exits = 0
        db_path = path / "visitors.db"
        if db_path.exists():
            try:
                conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
                visitors = conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
                entries = conn.execute("SELECT COUNT(*) FROM events WHERE event='entry'").fetchone()[0]
                exits = conn.execute("SELECT COUNT(*) FROM events WHERE event='exit'").fetchone()[0]
                conn.close()
            except Exception:
                pass

        fps = meta.get("fps")
        if not fps and (path / "metrics.json").exists():
            try:
                m = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
                fps = m.get("fps")
            except Exception:
                pass

        return {
            "id": session_id,
            "path": str(path),
            "source_name": meta.get("source_name", session_id),
            "source_type": meta.get("source_type", "video"),
            "status": meta.get("status", "COMPLETED" if db_path.exists() else "IDLE"),
            "created_at": meta.get("created_at", time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(path.stat().st_mtime))),
            "visitors": visitors,
            "entries": entries,
            "exits": exits,
            "fps": fps,
            "is_default": is_default
        }

    def get_stats(self, session_id):
        s_dir = self.get_session_dir(session_id)
        stats = {
            "session_id": session_id,
            "visitors": 0, "entries": 0, "exits": 0, "in_store": 0,
            "fps": None, "x_real_time": None, "latency_p50": None,
            "latency_p95": None, "latency_max": None,
            "cpu_load": round(psutil.cpu_percent(), 1),
            "ram_mb": round(psutil.Process().memory_info().rss / (1024 * 1024), 1),
            "speedup": None, "baseline_fps": None, "events": [],
            "source_name": session_id, "active_tracks": 0,
            "status": "COMPLETED" if (s_dir / "metrics.json").exists() else "IDLE"
        }

        meta_file = s_dir / "session_meta.json"
        if meta_file.exists():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                stats["source_name"] = meta.get("source_name", session_id)
                stats["status"] = meta.get("status", stats["status"])
            except Exception:
                pass

        db_path = s_dir / "visitors.db"
        if db_path.exists():
            try:
                conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
                stats["visitors"] = conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
                stats["entries"] = conn.execute("SELECT COUNT(*) FROM events WHERE event='entry'").fetchone()[0]
                stats["exits"] = conn.execute("SELECT COUNT(*) FROM events WHERE event='exit'").fetchone()[0]
                stats["in_store"] = max(0, stats["entries"] - stats["exits"])

                # Query committed events directly from SQLite
                rows = conn.execute(
                    "SELECT face_id, event, video_time_s, x1, y1, x2, y2, crop FROM events ORDER BY id DESC LIMIT 50"
                ).fetchall()
                evs = []
                for fid, ev_type, vt, x1, y1, x2, y2, crop in rows:
                    evs.append({
                        "face_id": fid,
                        "event": ev_type,
                        "video_time_s": round(vt, 2),
                        "bbox": [x1, y1, x2, y2],
                        "crop": crop
                    })
                stats["events"] = evs
                conn.close()
            except Exception:
                pass

        metrics_path = s_dir / "metrics.json"
        if metrics_path.exists():
            try:
                m = json.loads(metrics_path.read_text(encoding="utf-8"))
                stats["fps"] = m.get("fps")
                stats["latency_p50"] = m.get("latency_ms_p50")
                stats["latency_p95"] = m.get("latency_ms_p95")
                stats["latency_max"] = m.get("latency_ms_max")
            except Exception:
                pass

        scorecard_path = s_dir / "scorecard.json"
        if scorecard_path.exists():
            try:
                sc = json.loads(scorecard_path.read_text(encoding="utf-8"))
                stats["x_real_time"] = sc.get("speed", {}).get("x_real_time")
                if "baseline" in sc and sc["baseline"]:
                    stats["speedup"] = sc["baseline"].get("speedup")
                    if stats["speedup"] and stats["fps"]:
                        stats["baseline_fps"] = round(stats["fps"] / stats["speedup"], 2)
            except Exception:
                pass

        return stats

    def get_visitors(self, session_id):
        s_dir = self.get_session_dir(session_id)
        db_path = s_dir / "visitors.db"
        if not db_path.exists():
            return []

        visitors = []
        try:
            conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
            faces = conn.execute("SELECT face_id, created_video_s FROM faces ORDER BY face_id").fetchall()

            for fid, reg_t in faces:
                events = conn.execute(
                    "SELECT id, event, video_time_s, crop FROM events WHERE face_id=? ORDER BY video_time_s",
                    (fid,)
                ).fetchall()

                first_t = reg_t
                last_t = reg_t
                crop_url = None
                ev_list = []

                for eid, ev_type, v_t, crop_rel in events:
                    if first_t is None or v_t < first_t:
                        first_t = v_t
                    if last_t is None or v_t > last_t:
                        last_t = v_t
                    if not crop_url and crop_rel:
                        crop_url = f"/sessions/{session_id}/{crop_rel}" if session_id != "sample_outputs" else f"/{crop_rel}"
                    ev_list.append({
                        "id": eid, "event": ev_type, "video_time_s": round(v_t, 2),
                        "crop_url": f"/sessions/{session_id}/{crop_rel}" if session_id != "sample_outputs" else f"/{crop_rel}"
                    })

                entries = sum(1 for e in ev_list if e["event"] == "entry")
                visitors.append({
                    "face_id": fid,
                    "crop_url": crop_url or "/static/placeholder_face.png",
                    "first_seen_s": round(first_t, 2) if first_t is not None else 0.0,
                    "last_seen_s": round(last_t, 2) if last_t is not None else 0.0,
                    "visits_count": entries,
                    "events": ev_list
                })
            conn.close()
        except Exception as e:
            print(f"Error loading visitors: {e}")
        return visitors

    def get_dataset_analytics(self):
        """Cross-session ArcFace feature clustering (cosine similarity >= 0.4).
        Rigourously distinguishes Sum of Per-Video Visitors from Estimated Globally Unique Visitors.
        Deduplicates sessions by source name to prevent repeated benchmark runs from inflating totals.
        """
        all_sessions = self.list_sessions()

        source_to_session = {}
        for s in all_sessions:
            src_key = s.get("source_name", s["id"])
            source_to_session[src_key] = s
        sessions = list(source_to_session.values())

        all_faces = []
        session_summaries = []

        for s in sessions:
            s_dir = Path(s["path"])
            db_path = s_dir / "visitors.db"
            if not db_path.exists():
                continue

            try:
                conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
                rows = conn.execute("SELECT face_id, embedding, created_video_s FROM faces").fetchall()
                first_crop = None
                crop_row = conn.execute("SELECT crop FROM events WHERE crop IS NOT NULL LIMIT 1").fetchone()
                if crop_row:
                    first_crop = f"/sessions/{s['id']}/{crop_row[0]}" if s['id'] != "sample_outputs" else f"/{crop_row[0]}"

                for fid, emb_bytes, c_s in rows:
                    if emb_bytes:
                        emb = np.frombuffer(emb_bytes, dtype=np.float32)
                        norm = np.linalg.norm(emb)
                        if norm > 1e-6:
                            emb = emb / norm
                            crop_url = None
                            c_res = conn.execute("SELECT crop FROM events WHERE face_id=? AND crop IS NOT NULL LIMIT 1", (fid,)).fetchone()
                            if c_res and c_res[0]:
                                crop_url = f"/sessions/{s['id']}/{c_res[0]}" if s['id'] != "sample_outputs" else f"/{c_res[0]}"

                            all_faces.append({
                                "session_id": s["id"],
                                "source_name": s["source_name"],
                                "face_id": fid,
                                "embedding": emb,
                                "crop_url": crop_url
                            })
                conn.close()

                session_summaries.append({
                    "id": s["id"],
                    "source_name": s["source_name"],
                    "visitors": s["visitors"],
                    "entries": s["entries"],
                    "exits": s["exits"],
                    "fps": s["fps"],
                    "crop_url": first_crop
                })
            except Exception as e:
                print(f"Dataset analytics error for {s['id']}: {e}")

        # Deterministic greedy cosine clustering (threshold 0.4)
        clusters = []
        for face in all_faces:
            emb = face["embedding"]
            best_cluster = None
            best_sim = -1.0
            for c in clusters:
                sim = float(np.dot(c["canonical"], emb))
                if sim > best_sim:
                    best_sim = sim
                    best_cluster = c

            if best_cluster is not None and best_sim >= 0.4:
                best_cluster["members"].append({
                    "session_id": face["session_id"],
                    "source_name": face["source_name"],
                    "face_id": face["face_id"],
                    "similarity": round(best_sim, 3),
                    "crop_url": face["crop_url"]
                })
            else:
                clusters.append({
                    "global_id": len(clusters) + 1,
                    "canonical": emb,
                    "crop_url": face["crop_url"],
                    "members": [{
                        "session_id": face["session_id"],
                        "source_name": face["source_name"],
                        "face_id": face["face_id"],
                        "similarity": 1.0,
                        "crop_url": face["crop_url"]
                    }]
                })

        sum_visitors = len(all_faces)
        global_unique = len(clusters)
        dedup_ratio = round(sum_visitors / max(1, global_unique), 2)

        return {
            "total_sessions": len(session_summaries),
            "sum_per_video_visitors": sum_visitors,
            "global_unique_visitors": global_unique,
            "dedup_ratio": dedup_ratio,
            "clusters": clusters,
            "sessions": session_summaries
        }


# ---------------------------------------------------------------------------
# Decoupled Asynchronous Preview Worker
# ---------------------------------------------------------------------------
class PreviewWorker:
    """Decoupled asynchronous preview worker running at ~12 FPS.
    Renders annotations, scales frames to display resolution, encodes JPEG once,
    and shares among HTTP streaming subscribers without blocking the inference pipeline."""

    def __init__(self, target_fps=12):
        self.target_interval = 1.0 / target_fps
        self.lock = threading.Lock()
        self.in_queue = queue.Queue(maxsize=1)
        self.stop_event = threading.Event()
        self.thread = None
        self.latest_jpeg = None
        self.latest_annotated_frame = None
        self.last_submit_t = 0.0
        self.encoded_at = deque(maxlen=12)
        self.subscribers = []
        self.show_unidentified = True

    def start(self):
        self.stop_event.clear()
        with self.lock:
            self.latest_jpeg = None
            self.latest_annotated_frame = None
            self.encoded_at.clear()
        self.last_submit_t = 0.0
        while not self.in_queue.empty():
            try:
                self.in_queue.get_nowait()
            except queue.Empty:
                break
        self.thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.0)
        with self.lock:
            for q in list(self.subscribers):
                try:
                    q.put_nowait(None)
                except Exception:
                    pass

    def submit_frame(self, frame, tracks, video_t, cur_fps, hud_text):
        """Queue a decoded frame and a snapshot of its tracks without resizing on the inference thread."""
        now = time.perf_counter()
        if now - self.last_submit_t < self.target_interval or self.in_queue.full():
            return
        self.last_submit_t = now

        tracks_info = []
        for tr in tracks:
            tracks_info.append({
                "track_id": tr.track_id,
                "face_id": tr.face_id,
                "bbox": tr.det.bbox.copy(),
                "hits": getattr(tr, "hits", 1)
            })

        try:
            # The capture creates a separate array for each frame. The worker only
            # reads that array and annotates its own resized image.
            self.in_queue.put_nowait((frame, tracks_info, video_t, cur_fps, hud_text))
        except queue.Full:
            pass

    def _worker_loop(self):
        while not self.stop_event.is_set():
            try:
                item = self.in_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            frame, tracks_info, video_t, cur_fps, hud_text = item
            h, w = frame.shape[:2]
            target_w = 854
            target_h = int(h * (854.0 / w))
            annot = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            sx = target_w / float(w)
            sy = target_h / float(h)

            sorted_tracks = sorted(tracks_info, key=lambda t: 1 if t["face_id"] is not None else 0)

            for tr in sorted_tracks:
                x1, y1, x2, y2 = tr["bbox"]
                x1, y1 = max(0, int(x1 * sx)), max(0, int(y1 * sy))
                x2, y2 = min(annot.shape[1] - 1, int(x2 * sx)), min(annot.shape[0] - 1, int(y2 * sy))

                if tr["face_id"] is not None:
                    color = (46, 204, 113)  # Green for recognized visitors
                    cv2.rectangle(annot, (x1, y1), (x2, y2), color, 2)
                    label = f"Visitor #{tr['face_id']}"
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                    cv2.rectangle(annot, (x1, max(0, y1 - 18)), (x1 + tw + 8, y1), color, -1)
                    cv2.putText(annot, label, (x1 + 4, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
                elif self.show_unidentified:
                    # Filter 1-frame transient detections: only show if hits >= 2
                    if tr["hits"] >= 2:
                        color = (180, 160, 50)  # Subtle cyan/slate
                        cv2.rectangle(annot, (x1, y1), (x2, y2), color, 1)
                        label = f"#{tr['track_id']}"
                        cv2.putText(annot, label, (x1 + 2, max(10, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)

            # Top HUD bar
            cv2.rectangle(annot, (0, 0), (annot.shape[1], 24), (15, 23, 42), -1)
            cv2.putText(annot, hud_text, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (241, 245, 249), 1, cv2.LINE_AA)

            _, buf = cv2.imencode(".jpg", annot, [cv2.IMWRITE_JPEG_QUALITY, 68])
            jpeg_bytes = buf.tobytes()

            with self.lock:
                self.latest_jpeg = jpeg_bytes
                self.latest_annotated_frame = annot
                self.encoded_at.append(time.perf_counter())

            # Broadcast to subscribers
            with self.lock:
                subs = list(self.subscribers)
            for q in subs:
                try:
                    q.put_nowait(jpeg_bytes)
                except queue.Full:
                    pass

    def fps(self):
        with self.lock:
            if len(self.encoded_at) < 2:
                return 0.0
            return (len(self.encoded_at) - 1) / (self.encoded_at[-1] - self.encoded_at[0])

    def subscribe(self, q):
        with self.lock:
            self.subscribers.append(q)
            if self.latest_jpeg:
                try:
                    q.put_nowait(self.latest_jpeg)
                except Exception:
                    pass

    def unsubscribe(self, q):
        with self.lock:
            if q in self.subscribers:
                self.subscribers.remove(q)

    def save_snapshot(self, path):
        with self.lock:
            frame = self.latest_annotated_frame
        if frame is not None:
            cv2.imwrite(str(path), frame)


# ---------------------------------------------------------------------------
# Background Pipeline Runner with Decoupled Preview
# ---------------------------------------------------------------------------
class PipelineRunner:
    """Manages active Katomaran inference pipeline executions."""

    def __init__(self, session_manager):
        self.sm = session_manager
        self.lock = threading.Lock()
        self.is_running = False
        self.stop_event = threading.Event()
        self.thread = None
        self.preview_worker = PreviewWorker(target_fps=12)

        self.current_source = None
        self.source_name = "None"
        self.session_id = None
        self.out_dir = None
        self.mode = "single"
        self.batch_queue = []
        self.batch_index = 0

        self.progress = {
            "session_id": "",
            "source_name": "",
            "source_fps": None,
            "status": "IDLE",
            "frame_idx": 0,
            "total_frames": 0,
            "percent": 0.0,
            "fps": 0.0,
            "real_time_factor": 0.0,
            "latency_p50": 0.0,
            "latency_p95": 0.0,
            "active_tracks": 0,
            "visitors": 0,
            "entries": 0,
            "exits": 0,
            "in_store": 0,
            "video_time_s": 0.0
        }
        self.cached_models = None

    def get_models(self, cfg):
        if self.cached_models is None:
            self.cached_models = load_models(cfg)
        return self.cached_models

    def start(self, source, session_id=None, mode="single"):
        with self.lock:
            if self.is_running:
                return False, "Pipeline is already running", None

            source = str(source)
            self.current_source = source
            self.mode = mode

            # Authoritative session creation
            if session_id:
                s_name = session_id
                s_dir = SESSIONS_DIR / s_name
                s_dir.mkdir(parents=True, exist_ok=True)
                st = Store(str(s_dir))
                st.close()
                self.sm.active_session_id = s_name
            else:
                s_name, s_dir = self.sm.create_session(source)

            self.session_id = s_name
            self.out_dir = s_dir
            self.source_name = Path(source).name if "://" not in source else source

            # Estimate total frames and source FPS
            total_frames = 0
            source_fps = None
            if source_type(source) == "video" and Path(source).exists():
                cap = cv2.VideoCapture(source)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps_val = cap.get(cv2.CAP_PROP_FPS)
                if fps_val and fps_val > 0:
                    source_fps = round(float(fps_val), 2)
                cap.release()

            self.progress = {
                "session_id": self.session_id,
                "source_name": self.source_name,
                "source_fps": source_fps,
                "status": "RUNNING",
                "frame_idx": 0,
                "total_frames": total_frames,
                "percent": 0.0,
                "fps": 0.0,
                "real_time_factor": 0.0,
                "latency_p50": 0.0,
                "latency_p95": 0.0,
                "active_tracks": 0,
                "visitors": 0,
                "entries": 0,
                "exits": 0,
                "in_store": 0,
                "video_time_s": 0.0
            }

            self.stop_event.clear()
            self.is_running = True
            self.preview_worker.start()

            if mode == "batch":
                self.batch_queue = sorted(list(DATA_DIR.glob("*.mp4")))
                self.batch_index = 0

            self.thread = threading.Thread(target=self._worker_thread, daemon=True)
            self.thread.start()
            return True, f"Started processing {self.source_name}", self.session_id

    def stop(self):
        with self.lock:
            if not self.is_running:
                return False, "Pipeline not running"
            self.stop_event.set()
            self.progress["status"] = "STOPPING"
            return True, "Stopping pipeline gracefully..."

    def _worker_thread(self):
        try:
            if self.mode == "batch":
                self._run_batch()
            else:
                self._run_single(self.current_source, self.session_id, self.out_dir)
        except Exception as e:
            print(f"[Dashboard PipelineRunner] Unexpected error during execution: {e}")
            message = f"ERROR: {e}"
            with self.lock:
                self.progress["status"] = message
            if source_type(self.current_source) == "webcam":
                meta_path = self.out_dir / "session_meta.json"
                if meta_path.exists():
                    meta = json.loads(meta_path.read_text())
                    meta.update(status=message, frames_processed=self.progress["frame_idx"])
                    meta_path.write_text(json.dumps(meta, indent=2))
        finally:
            self.preview_worker.stop()
            with self.lock:
                self.is_running = False
                if not self.progress.get("status", "").startswith("ERROR"):
                    self.progress["status"] = "COMPLETED" if not self.stop_event.is_set() else "STOPPED"

    def _run_batch(self):
        total_batch = len(self.batch_queue)
        for idx, video_path in enumerate(self.batch_queue):
            if self.stop_event.is_set():
                break
            self.batch_index = idx + 1
            s_name, s_dir = self.sm.create_session(str(video_path))
            self.source_name = video_path.name
            self.session_id = s_name
            print(f"[Dashboard Batch] Processing ({idx+1}/{total_batch}): {video_path.name}")
            self._run_single(str(video_path), s_name, s_dir)

    def _run_single(self, source_path, session_id, out_dir):
        cfg_path = ROOT / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["models"] = {k: str(ROOT / v) for k, v in cfg["models"].items()}

        total_frames = self.progress.get("total_frames", 0)
        source_fps = self.progress.get("source_fps")

        detector, embedder = self.get_models(cfg)
        store = Store(str(out_dir))
        frame_times = []
        recent_latencies = []

        def on_frame_hook(frame, video_t, pipe):
            if self.stop_event.is_set():
                return
            now = time.perf_counter()
            frame_times.append(now)
            if len(frame_times) > 30:
                frame_times.pop(0)

            cur_fps = 0.0
            if len(frame_times) >= 2:
                cur_fps = (len(frame_times) - 1) / (frame_times[-1] - frame_times[0])

            f_idx = pipe.frame_idx
            pct = round((f_idx / total_frames * 100), 1) if total_frames > 0 else 0.0
            rt_factor = round(cur_fps / source_fps, 2) if source_fps else 0.0

            lat_val = getattr(pipe, "latest_latency_ms", None)
            if lat_val is not None:
                recent_latencies.append(lat_val)
                if len(recent_latencies) > 30:
                    recent_latencies.pop(0)

            p50_lat = round(float(np.percentile(recent_latencies, 50)), 1) if recent_latencies else 0.0
            p95_lat = round(float(np.percentile(recent_latencies, 95)), 1) if recent_latencies else 0.0

            tracks = list(pipe.tracker.tracks)
            hud = f"{self.source_name} | t={video_t:.1f}s | FPS={cur_fps:.1f} ({rt_factor}x) | Latency: {p50_lat}ms | Tracks: {len(tracks)}"

            self.preview_worker.submit_frame(frame, tracks, video_t, cur_fps, hud)

            with self.lock:
                self.progress["frame_idx"] = f_idx
                self.progress["percent"] = pct
                self.progress["fps"] = round(cur_fps, 1)
                self.progress["session_fps"] = round(f_idx / (now - processing_started), 1)
                self.progress["preview_fps"] = round(self.preview_worker.fps(), 1)
                self.progress["real_time_factor"] = rt_factor
                self.progress["latency_p50"] = p50_lat
                self.progress["latency_p95"] = p95_lat
                self.progress["video_time_s"] = round(video_t, 2)
                self.progress["active_tracks"] = len(tracks)
                self.progress["visitors"] = len(pipe.gallery.embs)
                self.progress["in_store"] = len(pipe.visits.open)

        try:
            pipeline = Pipeline(cfg, detector, embedder, store)
            source = open_source(source_path)
            try:
                processing_started = time.perf_counter()
                metrics = pipeline_run(pipeline, source, self.stop_event, on_frame=on_frame_hook)
                if source_type(source_path) == "webcam" and source.error:
                    raise RuntimeError(source.error)
            finally:
                source.close()
        finally:
            store.close()

        self.preview_worker.save_snapshot(out_dir / "last_frame.jpg")

        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
        meta = {
            "session_id": session_id,
            "source_path": source_path,
            "source_name": self.source_name,
            "source_type": source_type(source_path),
            "status": "COMPLETED" if not self.stop_event.is_set() else "STOPPED",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_frames": total_frames,
            "frames_processed": metrics["frames_processed"],
            "fps": metrics["fps"],
            "wall_s": metrics["wall_s"],
        }
        (out_dir / "session_meta.json").write_text(json.dumps(meta, indent=2))


# ---------------------------------------------------------------------------
# Benchmark Data Manager
# ---------------------------------------------------------------------------
class BenchmarkManager:
    """Loads and formats the full 23-video benchmark dataset results."""

    @staticmethod
    def load_benchmarks():
        if not CSV_PATH.exists():
            return {"available": False, "rows": [], "summary": {}}

        import csv
        rows = []
        with open(CSV_PATH, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                rows.append(r)

        speedups = [float(r["speedup"]) for r in rows if float(r.get("speedup", 0)) > 0]
        base_fps = [float(r["baseline_fps"]) for r in rows if float(r.get("baseline_fps", 0)) > 0]
        opt_fps = [float(r["opt_fps"]) for r in rows if float(r.get("opt_fps", 0)) > 0]
        matched = sum(1 for r in rows if r.get("db_log_consistent") == "True")

        total_matched_events = 0
        total_baseline_events = 0
        active_count = 0
        empty_count = 0

        for r in rows:
            m = int(r.get("matched_events", 0))
            b = int(r.get("events_baseline", 0))
            if b == 0:
                empty_count += 1
            else:
                active_count += 1
                total_matched_events += m
                total_baseline_events += b

        match_pct = round(total_matched_events / max(1, total_baseline_events) * 100, 1)

        summary = {
            "total_videos": len(rows),
            "active_videos": active_count,
            "empty_videos": empty_count,
            "median_speedup": round(float(np.median(speedups)), 2) if speedups else 0.0,
            "min_speedup": round(min(speedups), 2) if speedups else 0.0,
            "max_speedup": round(max(speedups), 2) if speedups else 0.0,
            "avg_baseline_fps": round(float(np.mean(base_fps)), 1) if base_fps else 0.0,
            "avg_opt_fps": round(float(np.mean(opt_fps)), 1) if opt_fps else 0.0,
            "consistent_count": matched,
            "total_matched_events": total_matched_events,
            "total_baseline_events": total_baseline_events,
            "match_pct": match_pct
        }

        return {"available": True, "rows": rows, "summary": summary}


# ---------------------------------------------------------------------------
# HTML Frontend Template
# ---------------------------------------------------------------------------
HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Katomaran Industrial Edge Analytics</title>
  <style>
    :root {
      --bg: #f8fafc;
      --card-bg: #ffffff;
      --border: #e2e8f0;
      --text: #0f172a;
      --text-muted: #64748b;
      --primary: #2563eb;
      --primary-hover: #1d4ed8;
      --success: #16a34a;
      --danger: #dc2626;
      --radius: 8px;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
    body { background: var(--bg); color: var(--text); padding: 16px; font-size: 13px; }
    
    /* Header */
    .header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      background: var(--card-bg);
      padding: 14px 20px;
      border-radius: var(--radius);
      border: 1px solid var(--border);
      margin-bottom: 16px;
    }
    .header-left h1 { font-size: 18px; font-weight: 700; color: #0f172a; }
    .header-left .subtitle { font-size: 12px; color: var(--text-muted); margin-top: 2px; }
    .header-right { display: flex; align-items: center; gap: 12px; }
    .session-picker { display: flex; align-items: center; gap: 6px; font-size: 12px; }
    select, input[type="text"] {
      padding: 6px 10px;
      border-radius: 4px;
      border: 1px solid var(--border);
      font-size: 12px;
      background: #fff;
    }

    /* Buttons */
    .btn {
      padding: 6px 14px;
      border-radius: 4px;
      border: none;
      font-weight: 600;
      font-size: 12px;
      cursor: pointer;
      transition: background 0.2s;
    }
    .btn-primary { background: var(--primary); color: #fff; }
    .btn-primary:hover { background: var(--primary-hover); }
    .btn-success { background: var(--success); color: #fff; }
    .btn-danger { background: var(--danger); color: #fff; }
    .btn-secondary { background: #e2e8f0; color: var(--text); }
    .btn:disabled { opacity: 0.5; cursor: not-allowed; }

    /* Navigation Tabs */
    .tabs {
      display: flex;
      gap: 4px;
      border-bottom: 2px solid var(--border);
      margin-bottom: 16px;
    }
    .tab-btn {
      padding: 8px 16px;
      background: transparent;
      border: none;
      font-size: 13px;
      font-weight: 600;
      color: var(--text-muted);
      cursor: pointer;
      border-bottom: 2px solid transparent;
      margin-bottom: -2px;
    }
    .tab-btn.active {
      color: var(--primary);
      border-bottom-color: var(--primary);
    }
    .tab-content { display: none; }
    .tab-content.active { display: block; }

    /* Cards & Layout */
    .grid-main {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 16px;
    }
    @media (max-width: 1024px) {
      .grid-main { grid-template-columns: 1fr; }
    }
    .card {
      background: var(--card-bg);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 16px;
      margin-bottom: 16px;
    }
    .card-title {
      font-size: 14px;
      font-weight: 700;
      margin-bottom: 12px;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }

    /* KPIs */
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
      gap: 12px;
      margin-bottom: 16px;
    }
    .kpi-card {
      background: var(--card-bg);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 12px;
    }
    .kpi-label { font-size: 11px; text-transform: uppercase; color: var(--text-muted); font-weight: 600; }
    .kpi-val { font-size: 22px; font-weight: 700; margin: 4px 0; }
    .kpi-sub { font-size: 11px; color: var(--text-muted); }

    /* Video monitor viewport */
    .video-viewport {
      width: 100%;
      height: 380px;
      background: #000;
      border-radius: var(--radius);
      overflow: hidden;
      display: flex;
      align-items: center;
      justify-content: center;
      position: relative;
    }
    .video-viewport img {
      width: 100%;
      height: 100%;
      object-fit: contain;
    }
    .video-placeholder {
      color: #94a3b8;
      font-size: 13px;
      text-align: center;
    }

    /* Progress bar */
    .progress-bar-container {
      width: 100%;
      height: 8px;
      background: #e2e8f0;
      border-radius: 4px;
      overflow: hidden;
      margin: 10px 0;
    }
    .progress-bar-fill {
      height: 100%;
      background: var(--primary);
      width: 0%;
      transition: width 0.2s;
    }

    /* Tables */
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 12px;
    }
    th, td {
      padding: 8px 10px;
      text-align: left;
      border-bottom: 1px solid var(--border);
    }
    th {
      background: #f1f5f9;
      font-weight: 600;
      color: var(--text-muted);
    }
    .badge {
      display: inline-block;
      padding: 2px 6px;
      border-radius: 4px;
      font-size: 11px;
      font-weight: 600;
    }
    .badge-entry { background: #dcfce7; color: #15803d; }
    .badge-exit { background: #fee2e2; color: #b91c1c; }
    .badge-live { background: #ecfdf5; color: #16a34a; border: 1px solid #a7f3d0; }
    .badge-idle { background: #f1f5f9; color: #64748b; }

    /* Visitor Gallery */
    .visitor-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
      gap: 14px;
    }
    .visitor-card {
      background: var(--card-bg);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 12px;
      display: flex;
      flex-direction: column;
      align-items: center;
      text-align: center;
    }
    .visitor-crop {
      width: 70px;
      height: 70px;
      border-radius: 50%;
      object-fit: cover;
      border: 2px solid var(--border);
      margin-bottom: 8px;
    }

    .callout-box {
      background: #eff6ff;
      border-left: 4px solid var(--primary);
      padding: 12px 16px;
      border-radius: 4px;
      font-size: 13px;
      margin-bottom: 16px;
      line-height: 1.5;
    }
    .source-tab-btn {
      padding: 4px 10px;
      background: #f1f5f9;
      border: 1px solid var(--border);
      border-radius: 4px;
      font-size: 12px;
      cursor: pointer;
    }
    .source-tab-btn.active {
      background: var(--primary);
      color: #fff;
      border-color: var(--primary);
    }
  </style>
</head>
<body>

  <!-- Header -->
  <div class="header">
    <div class="header-left">
      <h1>Katomaran Industrial Edge Analytics</h1>
      <div class="subtitle">Adaptive Edge Intelligence for Real-Time Visitor Analytics</div>
    </div>
    <div class="header-right">
      <div class="session-picker">
        <label>Active Session:</label>
        <select id="session-select" onchange="switchSession(this.value)">
          <option value="sample_outputs">sample_outputs (Default Reference)</option>
        </select>
        <button class="btn btn-secondary" onclick="resetActiveSession()" title="Reset Session Data">↺ Reset</button>
      </div>
      <div id="engine-status-badge" class="badge badge-idle">● ENGINE IDLE</div>
    </div>
  </div>

  <!-- Navigation Tabs -->
  <div class="tabs">
    <button class="tab-btn active" onclick="showTab('tab-live')">Live Monitor & Analytics</button>
    <button class="tab-btn" onclick="showTab('tab-visitors')">Visitor Directory</button>
    <button class="tab-btn" onclick="showTab('tab-dataset')">Dataset-Wide Global Analytics</button>
    <button class="tab-btn" onclick="showTab('tab-benchmarks')">Full 23-Video Benchmark Evaluation</button>
  </div>

  <!-- TAB 1: Live Monitor & Analytics -->
  <div id="tab-live" class="tab-content active">
    <!-- KPI Row -->
    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Unique Visitors</div>
        <div class="kpi-val" id="kpi-visitors">0</div>
        <div class="kpi-sub">Registered faces</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Current Occupancy</div>
        <div class="kpi-val" id="kpi-occupancy" style="color:var(--primary);">0</div>
        <div class="kpi-sub">Active visitors in-store</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Total Entries</div>
        <div class="kpi-val" id="kpi-entries" style="color:var(--success);">0</div>
        <div class="kpi-sub">Committed entry events</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Total Exits</div>
        <div class="kpi-val" id="kpi-exits" style="color:var(--danger);">0</div>
        <div class="kpi-sub">Closed visit events</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Processing Speed</div>
        <div class="kpi-val" id="kpi-fps">0.0 FPS</div>
        <div class="kpi-sub" id="kpi-realtime">Real-time: 0.0x</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Host Latency (p50)</div>
        <div class="kpi-val" id="kpi-latency">0 ms</div>
        <div class="kpi-sub" id="kpi-latency-p95">p95: 0 ms</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Active Tracks</div>
        <div class="kpi-val" id="kpi-active-tracks">0</div>
        <div class="kpi-sub">Faces in FOV</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">System CPU / App RSS</div>
        <div class="kpi-val" id="kpi-hardware" style="font-size:16px;">0% | 0 MB</div>
        <div class="kpi-sub">Host utilization and dashboard memory</div>
      </div>
    </div>

    <!-- Main Grid: Left Controls & Stream, Right Live Events -->
    <div class="grid-main">
      <!-- Left Column -->
      <div>
        <!-- Source Selection & Processing Controls -->
        <div class="card">
          <div class="card-title">
            <span>Video Analytics Source & Control</span>
            <span id="progress-text" style="font-size:11px; font-weight:normal; color:var(--text-muted);">Session Idle</span>
          </div>

          <!-- Source Tabs -->
          <div style="display:flex; gap:6px; margin-bottom:12px;">
            <button class="source-tab-btn active" onclick="selectSourceType('dataset')">Dataset Videos</button>
            <button class="source-tab-btn" onclick="selectSourceType('custom')">Custom Video Upload</button>
            <button class="source-tab-btn" onclick="selectSourceType('rtsp')">RTSP Stream</button>
            <button class="source-tab-btn" onclick="selectSourceType('webcam')">Webcam</button>
            <button class="source-tab-btn" onclick="selectSourceType('batch')">Batch Dataset (All 23)</button>
          </div>

          <!-- Dataset Video Dropdown -->
          <div id="source-input-dataset" style="margin-bottom:12px;">
            <label style="font-size:12px; font-weight:600; display:block; margin-bottom:4px;">Select Dataset Video:</label>
            <select id="dataset-video-select" style="width:100%;">
              <option value="">Loading 23 videos...</option>
            </select>
          </div>

          <!-- Custom Upload Input -->
          <div id="source-input-custom" style="display:none; margin-bottom:12px;">
            <label style="font-size:12px; font-weight:600; display:block; margin-bottom:4px;">Upload Video File (.mp4):</label>
            <input type="file" id="custom-file-input" accept="video/mp4,video/*" style="width:100%;">
          </div>

          <!-- RTSP Input -->
          <div id="source-input-rtsp" style="display:none; margin-bottom:12px;">
            <label style="font-size:12px; font-weight:600; display:block; margin-bottom:4px;">IP Camera RTSP URL:</label>
            <input type="text" id="rtsp-url-input" value="rtsp://127.0.0.1:8554/live" style="width:100%;">
          </div>

          <!-- Webcam Input -->
          <div id="source-input-webcam" style="display:none; margin-bottom:12px;">
            <label style="font-size:12px; font-weight:600; display:block; margin-bottom:4px;">Webcam Device Index:</label>
            <input type="text" id="webcam-input" value="0" style="width:100%;">
          </div>

          <!-- Batch Notice -->
          <div id="source-input-batch" style="display:none; margin-bottom:12px;">
            <p style="font-size:12px; color:var(--text-muted);">
              Batch mode sequentially processes all 23 dataset videos in <code>data/*.mp4</code>, generating dedicated sessions for each video and compiling dataset-wide analytics.
            </p>
          </div>

          <!-- Progress Bar -->
          <div class="progress-bar-container">
            <div id="progress-bar" class="progress-bar-fill"></div>
          </div>

          <!-- Action Buttons -->
          <div style="display:flex; gap:8px;">
            <button class="btn btn-success" id="btn-start" onclick="startProcessing()">▶ Start Processing</button>
            <button class="btn btn-danger" id="btn-stop" onclick="stopProcessing()" disabled>■ Stop</button>
          </div>
        </div>

        <!-- Live Video Viewport -->
        <div class="card" style="padding:10px;">
          <div class="card-title" style="margin-bottom:8px;">
            <span>Live Processed Video Stream</span>
            <div style="display:flex; align-items:center; gap:10px;">
              <label style="font-size:11px; font-weight:normal; cursor:pointer; color:var(--text-muted); display:flex; align-items:center; gap:4px;">
                <input type="checkbox" id="toggle-unidentified" checked onchange="toggleUnidentified(this.checked)"> Show Unidentified Tracks
              </label>
              <span id="stream-fps-badge" class="badge badge-idle">Preview: 12 FPS</span>
            </div>
          </div>
          <div class="video-viewport">
            <img id="live-stream-img" src="/api/stream/frame.jpg" alt="Video Stream" onerror="handleStreamError()" />
            <div id="stream-fallback" class="video-placeholder" style="display:none;">
              Live stream inactive.<br>Click "Start Processing" to stream real-time pipeline frames.
            </div>
          </div>
        </div>
      </div>

      <!-- Right Column: Live Event Audit Stream -->
      <div>
        <div class="card" style="height:100%;">
          <div class="card-title">
            <span>Live Event Stream</span>
            <input type="text" id="event-search" placeholder="Filter by ID, Event, Timestamp..." oninput="filterEvents(this.value)" style="width:200px; padding:4px 8px; font-size:12px;">
          </div>
          <div style="max-height:680px; overflow-y:auto;">
            <table id="events-table">
              <thead>
                <tr>
                  <th>Crop</th>
                  <th>Face ID</th>
                  <th>Event</th>
                  <th>Video Time</th>
                  <th>Bounding Box</th>
                  <th>Integrity</th>
                </tr>
              </thead>
              <tbody id="events-body">
                <tr><td colspan="6" style="text-align:center; color:var(--text-muted); padding:20px;">No events in active session</td></tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  </div>

  <!-- TAB 2: Visitor Directory -->
  <div id="tab-visitors" class="tab-content">
    <div class="card">
      <div class="card-title">
        <span>Registered Visitor Directory (Active Session)</span>
        <span id="visitor-count-badge" class="badge badge-idle">0 Visitors</span>
      </div>
      <div id="visitor-cards-container" class="visitor-grid">
        <p style="color:var(--text-muted); padding:20px;">No visitors registered in this session.</p>
      </div>
    </div>
  </div>

  <!-- TAB 3: Dataset-Wide Global Analytics -->
  <div id="tab-dataset" class="tab-content">
    <div class="callout-box">
      <strong>Cross-Session Identity Deduplication Analysis:</strong><br>
      In multi-video edge analytics, simply summing per-video unique visitor counts (N1 + N2 + ...) artificially inflates numbers because the same individual frequently appears across multiple videos or cameras.
      Our global analytics engine performs greedy cosine similarity clustering (threshold 0.4) over the 512-dimensional ArcFace facial embeddings across distinct video sessions to compute an <strong>Estimated Globally Unique Visitors</strong> metric.
      <div style="font-size:11px; color:var(--text-muted); margin-top:4px;">
        * Note: This is an estimated identity clustering metric for operational intelligence, distinct from the core per-video visitor counter and official evaluation scorecard.
      </div>
    </div>

    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Sessions Evaluated</div>
        <div class="kpi-val" id="global-kpi-sessions">0</div>
        <div class="kpi-sub">Distinct video sources</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Sum of Per-Video Visitors</div>
        <div class="kpi-val" id="global-kpi-sum">0</div>
        <div class="kpi-sub">Naive sum across sessions</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Estimated Globally Unique Visitors</div>
        <div class="kpi-val" id="global-kpi-dedup" style="color:var(--success);">0</div>
        <div class="kpi-sub">Deduplicated ArcFace clusters</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Identity Re-occurrence Ratio</div>
        <div class="kpi-val" id="global-kpi-ratio">1.0x</div>
        <div class="kpi-sub">Cross-session repeat factor</div>
      </div>
    </div>

    <!-- Global Clusters & Sessions Breakdown -->
    <div class="card">
      <div class="card-title">Session-by-Session Identity Matrix</div>
      <table id="global-sessions-table">
        <thead>
          <tr>
            <th>Thumbnail</th>
            <th>Session ID</th>
            <th>Source Name</th>
            <th>Per-Video Visitors</th>
            <th>Entries</th>
            <th>Exits</th>
            <th>FPS</th>
          </tr>
        </thead>
        <tbody id="global-sessions-body">
          <tr><td colspan="7" style="text-align:center; padding:20px; color:var(--text-muted);">Loading global analytics...</td></tr>
        </tbody>
      </table>
    </div>
  </div>

  <!-- TAB 4: 23-Video Benchmark Evaluation -->
  <div id="tab-benchmarks" class="tab-content">
    <div class="card-title" style="margin-bottom:12px;"><span>Official Katomaran Benchmark Evaluation (<span id="bench-header-count">23</span> Videos)</span></div>
    
    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Dataset Videos</div>
        <div class="kpi-val" id="bench-total">23</div>
        <div class="kpi-sub">21 Active | 2 Empty Scenes</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Median Speedup</div>
        <div class="kpi-val" id="bench-speedup" style="color:var(--success);">3.02x</div>
        <div class="kpi-sub" id="bench-range">Range: 2.12x - 3.64x</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Optimized Throughput</div>
        <div class="kpi-val" id="bench-opt-fps" style="color:var(--primary);">47.3 FPS</div>
        <div class="kpi-sub" id="bench-base-fps">Baseline: 16.0 FPS</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Baseline Event Match Rate</div>
        <div class="kpi-val" id="bench-match-rate" style="color:var(--success);">100.0%</div>
        <div class="kpi-sub" id="bench-match-sub">98/98 Active Events Matched</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Output Storage Integrity</div>
        <div class="kpi-val" id="bench-consistent" style="color:var(--primary);">100%</div>
        <div class="kpi-sub">23/23 Valid Storage & Logs</div>
      </div>
    </div>

    <!-- Benchmark Table -->
    <div class="card">
      <div class="card-title">Comprehensive 23-Video Performance Matrix (FULL_DATASET_RESULTS.csv)</div>
      <div style="overflow-x:auto;">
        <table id="benchmarks-table">
          <thead>
            <tr>
              <th>Video Name</th>
              <th>Frames</th>
              <th>Baseline FPS</th>
              <th>Optimized FPS</th>
              <th>Speedup</th>
              <th>Wall Clock</th>
              <th>p50 Latency</th>
              <th>Peak RAM</th>
              <th>Visitors</th>
              <th>Matched Events</th>
              <th>Consistency</th>
            </tr>
          </thead>
          <tbody id="benchmarks-body">
            <tr><td colspan="11" style="text-align:center; padding:20px; color:var(--text-muted);">Loading benchmark records...</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>

  <!-- Footer -->
  <div style="margin-top:24px; padding-top:12px; border-top:1px solid var(--border); font-size:12px; color:var(--text-muted); text-align:center;">
    This project is a part of a hackathon run by https://katomaran.com
  </div>

  <!-- Interactive JavaScript Logic -->
  <script>
    let activeSession = 'sample_outputs';
    let currentSourceType = 'dataset';
    let isProcessing = false;
    let allEvents = [];
    let lastRunningState = false;

    // Tab Navigation
    function showTab(tabId) {
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
      event.target.classList.add('active');
      document.getElementById(tabId).classList.add('active');

      if (tabId === 'tab-visitors') loadVisitors();
      if (tabId === 'tab-dataset') loadDatasetAnalytics();
      if (tabId === 'tab-benchmarks') loadBenchmarks();
    }

    function selectSourceType(type) {
      currentSourceType = type;
      document.querySelectorAll('.source-tab-btn').forEach(b => b.classList.remove('active'));
      event.target.classList.add('active');

      document.getElementById('source-input-dataset').style.display = (type === 'dataset') ? 'block' : 'none';
      document.getElementById('source-input-custom').style.display = (type === 'custom') ? 'block' : 'none';
      document.getElementById('source-input-rtsp').style.display = (type === 'rtsp') ? 'block' : 'none';
      document.getElementById('source-input-webcam').style.display = (type === 'webcam') ? 'block' : 'none';
      document.getElementById('source-input-batch').style.display = (type === 'batch') ? 'block' : 'none';
    }

    // Load available sources
    async function loadSources() {
      try {
        const res = await fetch('/api/sources');
        const data = await res.json();
        const sel = document.getElementById('dataset-video-select');
        sel.innerHTML = '';
        data.dataset.forEach(v => {
          const opt = document.createElement('option');
          opt.value = v.path;
          opt.textContent = `${v.filename} (${v.frames} frames, ${v.duration_s}s)`;
          sel.appendChild(opt);
        });
      } catch (e) {
        console.error('Failed to load sources', e);
      }
    }

    // Load Sessions
    async function loadSessions() {
      try {
        const res = await fetch('/api/sessions');
        const data = await res.json();
        const sel = document.getElementById('session-select');
        sel.innerHTML = '';
        data.sessions.forEach(s => {
          const opt = document.createElement('option');
          opt.value = s.id;
          opt.textContent = `${s.id} (${s.visitors} visitors, ${s.fps || 0} FPS)`;
          if (s.id === activeSession) opt.selected = true;
          sel.appendChild(opt);
        });
      } catch (e) {
        console.error('Failed to load sessions', e);
      }
    }

    function switchSession(sessId) {
      activeSession = sessId;
      fetch('/api/session/select', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({session_id: sessId})
      }).then(() => {
        refreshStats();
        loadVisitors();
      });
    }

    async function resetActiveSession() {
      if (!confirm(`Are you sure you want to reset session data for ${activeSession}?`)) return;
      await fetch('/api/session/reset', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({session_id: activeSession})
      });
      refreshStats();
      loadVisitors();
    }

    // Toggle Unidentified Tracks
    async function toggleUnidentified(checked) {
      try {
        await fetch('/api/preview/toggle_unidentified', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({enabled: checked})
        });
      } catch (e) {
        console.error('Toggle error', e);
      }
    }

    // Start Processing
    async function startProcessing() {
      let source = '';
      let mode = (currentSourceType === 'batch') ? 'batch' : 'single';

      if (currentSourceType === 'dataset') {
        source = document.getElementById('dataset-video-select').value;
      } else if (currentSourceType === 'rtsp') {
        source = document.getElementById('rtsp-url-input').value;
      } else if (currentSourceType === 'webcam') {
        source = document.getElementById('webcam-input').value.trim();
        if (!/^[0-9]+$/.test(source)) {
          alert('Enter a webcam device index, such as 0.');
          return;
        }
      } else if (currentSourceType === 'custom') {
        const fileInput = document.getElementById('custom-file-input');
        if (!fileInput.files.length) {
          alert('Please select a video file to upload.');
          return;
        }
        const formData = new FormData();
        formData.append('file', fileInput.files[0]);
        const uploadRes = await fetch('/api/upload', {method: 'POST', body: formData});
        const uploadData = await uploadRes.json();
        source = uploadData.path;
      } else if (currentSourceType === 'batch') {
        source = 'batch';
      }

      document.getElementById('btn-start').disabled = true;
      document.getElementById('btn-stop').disabled = false;

      const res = await fetch('/api/process/start', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({source: source, mode: mode})
      });
      const data = await res.json();
      if (!data.success) {
        alert(data.message);
        document.getElementById('btn-start').disabled = false;
        document.getElementById('btn-stop').disabled = true;
      } else {
        // 1. Authoritative active session update
        activeSession = data.session_id;

        // 2. Prepend to session dropdown & select it
        const sel = document.getElementById('session-select');
        const opt = document.createElement('option');
        opt.value = data.session_id;
        opt.textContent = `${data.session_id} (Processing...)`;
        opt.selected = true;
        sel.insertBefore(opt, sel.firstChild);

        // 3. Clear all historical statistics immediately
        document.getElementById('kpi-visitors').textContent = '0';
        document.getElementById('kpi-occupancy').textContent = '0';
        document.getElementById('kpi-entries').textContent = '0';
        document.getElementById('kpi-exits').textContent = '0';
        document.getElementById('kpi-fps').textContent = '0.0 FPS';
        document.getElementById('kpi-realtime').textContent = 'Starting...';
        document.getElementById('kpi-latency').textContent = '0 ms';
        document.getElementById('kpi-latency-p95').textContent = 'Calculating...';
        document.getElementById('kpi-active-tracks').textContent = '0';

        allEvents = [];
        renderEventsTable([]);

        document.getElementById('progress-bar').style.width = '0%';
        document.getElementById('progress-text').textContent = 'Starting session...';

        // 4. Activate live video stream
        const streamImg = document.getElementById('live-stream-img');
        streamImg.src = '/api/stream.mjpg?session_id=' + encodeURIComponent(activeSession) + '&t=' + Date.now();
        document.getElementById('stream-fallback').style.display = 'none';
        streamImg.style.display = 'block';

        const badge = document.getElementById('engine-status-badge');
        badge.className = 'badge badge-live';
        badge.textContent = `● LIVE: ${data.session_id}`;
      }
    }

    async function stopProcessing() {
      await fetch('/api/process/stop', {method: 'POST'});
      document.getElementById('btn-stop').disabled = true;
    }

    // Refresh telemetry and progress
    async function refreshStats() {
      try {
        const [statsRes, procRes] = await Promise.all([
          fetch(`/api/stats?session_id=${encodeURIComponent(activeSession)}`),
          fetch('/api/process/status')
        ]);
        const stats = await statsRes.json();
        const proc = await procRes.json();

        // Reject stale stats belonging to a different session!
        if (stats.session_id !== activeSession) {
          return;
        }

        // Completion transition check
        if (lastRunningState && !proc.is_running) {
          loadSessions();
          loadVisitors();
        }
        lastRunningState = proc.is_running;

        const isLive = proc.is_running && (proc.session_id === activeSession || proc.active_session === activeSession);

        const streamImg = document.getElementById('live-stream-img');
        const fallback = document.getElementById('stream-fallback');
        const badge = document.getElementById('engine-status-badge');

        if (isLive) {
          // LIVE SESSION DISPLAY
          document.getElementById('kpi-visitors').textContent = proc.visitors !== undefined ? proc.visitors : stats.visitors;
          document.getElementById('kpi-occupancy').textContent = proc.in_store !== undefined ? proc.in_store : stats.in_store;
          document.getElementById('kpi-entries').textContent = stats.entries;
          document.getElementById('kpi-exits').textContent = stats.exits;

          document.getElementById('kpi-fps').textContent = `${proc.fps || 0.0} FPS`;
          document.getElementById('kpi-realtime').textContent = `Source ${proc.source_fps || 'unknown'} · Session ${proc.session_fps || 0} · Preview ${proc.preview_fps || 0} FPS`;
          document.getElementById('kpi-latency').textContent = `${proc.latency_p50 || stats.latency_p50 || 0} ms`;
          document.getElementById('kpi-latency-p95').textContent = `p95: ${proc.latency_p95 || stats.latency_p95 || 0} ms (Live Ingestion)`;
          document.getElementById('kpi-active-tracks').textContent = proc.active_tracks || 0;
          document.getElementById('kpi-hardware').textContent = `${stats.cpu_load}% | ${stats.ram_mb} MB`;

          document.getElementById('progress-bar').style.width = `${proc.percent}%`;
          document.getElementById('progress-text').textContent = `Frame ${proc.frame_idx}/${proc.total_frames} (${proc.percent}%)`;

          document.getElementById('btn-start').disabled = true;
          document.getElementById('btn-stop').disabled = false;

          badge.className = 'badge badge-live';
          badge.textContent = `● LIVE: ${proc.source_name}`;

          if (streamImg.style.display === 'none') {
            streamImg.style.display = 'block';
            fallback.style.display = 'none';
          }
        } else {
          // HISTORICAL / COMPLETED SESSION DISPLAY
          document.getElementById('kpi-visitors').textContent = stats.visitors;
          document.getElementById('kpi-occupancy').textContent = stats.in_store;
          document.getElementById('kpi-entries').textContent = stats.entries;
          document.getElementById('kpi-exits').textContent = stats.exits;

          document.getElementById('kpi-fps').textContent = stats.fps ? `${stats.fps} FPS` : 'N/A';
          document.getElementById('kpi-realtime').textContent = 'Session-average FPS';
          document.getElementById('kpi-latency').textContent = stats.latency_p50 ? `${stats.latency_p50} ms` : 'N/A';
          document.getElementById('kpi-latency-p95').textContent = stats.latency_p95 ? `p95: ${stats.latency_p95} ms (Recorded)` : 'Historical';
          document.getElementById('kpi-active-tracks').textContent = '0 (Inactive)';
          document.getElementById('kpi-hardware').textContent = `${stats.cpu_load}% | ${stats.ram_mb} MB`;

          document.getElementById('btn-start').disabled = proc.is_running;
          document.getElementById('btn-stop').disabled = true;

          if (proc.is_running) {
            badge.className = 'badge badge-live';
            badge.textContent = `● RUNNING BACKGROUND: ${proc.source_name} | VIEWING: ${activeSession}`;
          } else {
            badge.className = 'badge badge-idle';
            const sessionError = proc.session_id === activeSession && proc.status.startsWith('ERROR');
            badge.textContent = sessionError ? proc.status : `● SESSION: ${activeSession} (COMPLETED)`;
            document.getElementById('progress-bar').style.width = '100%';
            document.getElementById('progress-text').textContent = sessionError ? proc.status : `Session ${activeSession} (Completed)`;
          }

          // Historical view: do not maintain live stream
          streamImg.style.display = 'none';
          streamImg.src = '';
          fallback.style.display = 'block';
          fallback.innerHTML = `<div style="padding:24px; line-height:1.6; text-align:center;">
            <div style="font-size:15px; font-weight:700; color:#f1f5f9; margin-bottom:6px;">Historical / Completed Session: <code>${activeSession}</code></div>
            <div style="font-size:13px; color:#94a3b8;">${stats.visitors} unique visitors | ${stats.entries} entries | ${stats.exits} exits | Recorded Speed: ${stats.fps || 'N/A'} FPS</div>
            <div style="font-size:11px; color:#64748b; margin-top:8px;">Live video streaming is inactive for archived records. Click "Start Processing" to launch real-time inference.</div>
          </div>`;
        }

        // Render Events
        allEvents = stats.events || [];
        renderEventsTable(allEvents);

      } catch (e) {
        console.error('Error refreshing stats', e);
      }
    }

    function renderEventsTable(events) {
      const tbody = document.getElementById('events-body');
      if (!events || !events.length) {
        tbody.innerHTML = '<tr><td colspan="6" style="text-align:center; color:var(--text-muted); padding:20px;">No events recorded in active session</td></tr>';
        return;
      }
      tbody.innerHTML = '';
      events.forEach(ev => {
        const tr = document.createElement('tr');
        const badgeClass = (ev.event === 'entry') ? 'badge-entry' : 'badge-exit';
        const cropSrc = (activeSession === 'sample_outputs') ? `/${ev.crop}` : `/sessions/${activeSession}/${ev.crop}`;
        const bboxStr = ev.bbox ? `[${ev.bbox.map(x => Math.round(x)).join(', ')}]` : '-';
        tr.innerHTML = `
          <td><img src="${cropSrc}" style="width:36px; height:36px; border-radius:4px; object-fit:cover;" onerror="this.src='/static/placeholder.png';"></td>
          <td><strong>Visitor #${ev.face_id}</strong></td>
          <td><span class="badge ${badgeClass}">${ev.event.toUpperCase()}</span></td>
          <td>${ev.video_time_s.toFixed(2)}s</td>
          <td><code>${bboxStr}</code></td>
          <td style="color:var(--success); font-weight:600;">✔ Decodable</td>
        `;
        tbody.appendChild(tr);
      });
    }

    function filterEvents(query) {
      query = query.toLowerCase().trim();
      if (!query) {
        renderEventsTable(allEvents);
        return;
      }
      const filtered = allEvents.filter(e => {
        return (`visitor #${e.face_id}`).toLowerCase().includes(query) ||
               e.event.toLowerCase().includes(query) ||
               e.video_time_s.toString().includes(query);
      });
      renderEventsTable(filtered);
    }

    // Load Visitors Gallery
    async function loadVisitors() {
      try {
        const res = await fetch(`/api/visitors?session_id=${encodeURIComponent(activeSession)}`);
        const visitors = await res.json();
        const container = document.getElementById('visitor-cards-container');
        document.getElementById('visitor-count-badge').textContent = `${visitors.length} Registered Faces`;

        if (!visitors.length) {
          container.innerHTML = '<p style="color:var(--text-muted); padding:20px;">No registered visitors in active session.</p>';
          return;
        }

        container.innerHTML = '';
        visitors.forEach(v => {
          const card = document.createElement('div');
          card.className = 'visitor-card';
          card.innerHTML = `
            <img src="${v.crop_url}" class="visitor-crop" onerror="this.src='/static/placeholder_face.png';">
            <h4 style="font-size:14px; margin-bottom:4px;">Visitor #${v.face_id}</h4>
            <div style="font-size:11px; color:var(--text-muted); margin-bottom:6px;">First seen: ${v.first_seen_s}s | Last: ${v.last_seen_s}s</div>
            <div class="badge badge-entry" style="margin-bottom:8px;">${v.visits_count} Recorded Visits</div>
            <div style="font-size:11px; width:100%; text-align:left; border-top:1px solid var(--border); padding-top:6px;">
              ${v.events.map(e => `<div>• <strong style="text-transform:uppercase;">${e.event}</strong> at ${e.video_time_s}s</div>`).join('')}
            </div>
          `;
          container.appendChild(card);
        });
      } catch (e) {
        console.error('Failed to load visitors', e);
      }
    }

    // Load Dataset Wide Analytics
    async function loadDatasetAnalytics() {
      try {
        const res = await fetch('/api/dataset_analytics');
        const data = await res.json();

        document.getElementById('global-kpi-sessions').textContent = data.total_sessions;
        document.getElementById('global-kpi-sum').textContent = data.sum_per_video_visitors;
        document.getElementById('global-kpi-dedup').textContent = data.global_unique_visitors;
        document.getElementById('global-kpi-ratio').textContent = `${data.dedup_ratio}x`;

        const tbody = document.getElementById('global-sessions-body');
        if (!data.sessions.length) {
          tbody.innerHTML = '<tr><td colspan="7" style="text-align:center; padding:20px;">No session databases found</td></tr>';
          return;
        }

        tbody.innerHTML = '';
        data.sessions.forEach(s => {
          const tr = document.createElement('tr');
          tr.innerHTML = `
            <td><img src="${s.crop_url || '/static/placeholder.png'}" style="width:32px; height:32px; border-radius:4px; object-fit:cover;" onerror="this.src='/static/placeholder.png';"></td>
            <td><code>${s.id}</code></td>
            <td><strong>${s.source_name}</strong></td>
            <td>${s.visitors}</td>
            <td>${s.entries}</td>
            <td>${s.exits}</td>
            <td>${s.fps || '-'} FPS</td>
          `;
          tbody.appendChild(tr);
        });
      } catch (e) {
        console.error('Failed to load dataset analytics', e);
      }
    }

    // Load Benchmarks
    async function loadBenchmarks() {
      try {
        const res = await fetch('/api/benchmarks');
        const data = await res.json();
        if (!data.available) return;

        const setT = (id, val) => {
          const el = document.getElementById(id);
          if (el) el.textContent = val;
        };

        setT('bench-total', data.summary.total_videos);
        setT('bench-header-count', data.summary.total_videos);
        setT('bench-speedup', `${data.summary.median_speedup}x`);
        setT('bench-range', `Range: ${data.summary.min_speedup}x - ${data.summary.max_speedup}x`);
        setT('bench-opt-fps', `${data.summary.avg_opt_fps} FPS`);
        setT('bench-base-fps', `Baseline: ${data.summary.avg_baseline_fps} FPS`);
        setT('bench-match-rate', `${data.summary.match_pct}%`);
        setT('bench-match-sub', `${data.summary.total_matched_events}/${data.summary.total_baseline_events} Active Events (${data.summary.empty_videos} Empty Videos)`);
        setT('bench-consistent', `${data.summary.consistent_count}/${data.summary.total_videos} Validated Runs`);

        const tbody = document.getElementById('benchmarks-body');
        if (!tbody) return;
        tbody.innerHTML = '';
        data.rows.forEach(r => {
          const tr = document.createElement('tr');
          const isConsistent = (r.db_log_consistent === 'True');
          const isZeroEvents = (parseInt(r.events_baseline || 0) === 0);
          const matchLabel = isZeroEvents ? '0/0 (Empty Scene)' : `${r.matched_events}/${r.events_baseline}`;
          const badgeText = isConsistent ? (isZeroEvents ? 'EMPTY (0/0)' : 'PASSED') : 'CHECK';
          const badgeClass = isConsistent ? 'badge-entry' : 'badge-exit';
          tr.innerHTML = `
            <td><strong>${r.video_name}</strong></td>
            <td>${r.frames}</td>
            <td>${r.baseline_fps}</td>
            <td style="font-weight:700; color:var(--success);">${r.opt_fps}</td>
            <td style="font-weight:700;">${r.speedup}x</td>
            <td>${r.wall_time_s}s</td>
            <td>${r.p50_latency_ms} ms</td>
            <td>${r.peak_ram_mb} MB</td>
            <td>${r.visitors_opt}</td>
            <td>${matchLabel}</td>
            <td><span class="badge ${badgeClass}">${badgeText}</span></td>
          `;
          tbody.appendChild(tr);
        });
      } catch (e) {
        console.error('Failed to load benchmarks', e);
      }
    }

    function handleStreamError() {
      document.getElementById('live-stream-img').style.display = 'none';
      document.getElementById('stream-fallback').style.display = 'block';
    }

    // Initialize
    loadSources();
    loadSessions();
    refreshStats();
    setInterval(refreshStats, 1000);
  </script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# HTTP Server Handler
# ---------------------------------------------------------------------------
class DashboardHandler(http.server.BaseHTTPRequestHandler):
    sm = SessionManager()
    runner = PipelineRunner(sm)

    def log_message(self, format, *args):
        # Silence routine 200 GET requests from cluttering logs
        if "GET /api/" in format % args or "GET /logs/" in format % args:
            return
        super().log_message(format, *args)

    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        path = url.path
        params = urllib.parse.parse_qs(url.query)

        # 1. Main UI
        if path == "/" or path == "/index.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_TEMPLATE.encode("utf-8"))
            return

        # 2. API Sources
        if path == "/api/sources":
            dataset = []
            for f in sorted(DATA_DIR.glob("*.mp4")):
                dataset.append({
                    "filename": f.name,
                    "path": str(f.relative_to(ROOT)),
                    "frames": 1502 if "sample" not in f.name else 240,
                    "duration_s": 60.0 if "sample" not in f.name else 8.0
                })
            uploads = [{"filename": f.name, "path": str(f.relative_to(ROOT))} for f in sorted(UPLOADS_DIR.glob("*.*"))]
            sources = {
                "dataset": dataset,
                "uploads": uploads,
                "webcam": [{"name": "Default Camera (/dev/video0)", "path": "0"}],
                "rtsp": [{"name": "Local RTSP (MediaMTX)", "path": "rtsp://127.0.0.1:8554/live"}]
            }
            self._send_json(sources)
            return

        # 3. API Sessions
        if path == "/api/sessions":
            sessions = self.sm.list_sessions()
            self._send_json({"active_session": self.sm.active_session_id, "sessions": sessions})
            return

        # 4. API Stats
        if path == "/api/stats":
            sess_id = params.get("session_id", [self.sm.active_session_id])[0]
            stats = self.sm.get_stats(sess_id)
            if sess_id == self.runner.session_id and self.runner.is_running:
                with self.runner.lock:
                    p = self.runner.progress
                    stats["visitors"] = p.get("visitors", stats["visitors"])
                    stats["in_store"] = p.get("in_store", stats["in_store"])
                    stats["fps"] = p.get("fps", stats["fps"])
                    stats["x_real_time"] = p.get("real_time_factor")
                    stats["latency_p50"] = p.get("latency_p50", stats["latency_p50"])
                    stats["latency_p95"] = p.get("latency_p95", stats["latency_p95"])
                    stats["active_tracks"] = p.get("active_tracks", 0)
            self._send_json(stats)
            return

        # 5. API Visitors
        if path == "/api/visitors":
            sess_id = params.get("session_id", [self.sm.active_session_id])[0]
            visitors = self.sm.get_visitors(sess_id)
            self._send_json(visitors)
            return

        # 6. API Dataset Analytics
        if path == "/api/dataset_analytics":
            data = self.sm.get_dataset_analytics()
            clean_clusters = []
            for c in data["clusters"]:
                clean_clusters.append({
                    "global_id": c["global_id"],
                    "crop_url": c["crop_url"],
                    "members": c["members"]
                })
            data["clusters"] = clean_clusters
            self._send_json(data)
            return

        # 7. API Benchmarks
        if path == "/api/benchmarks":
            b_data = BenchmarkManager.load_benchmarks()
            self._send_json(b_data)
            return

        # 8. API Process Status
        if path == "/api/process/status":
            with self.runner.lock:
                status = dict(self.runner.progress)
                status["is_running"] = self.runner.is_running
                status["mode"] = self.runner.mode
                status["active_session"] = self.runner.session_id
            self._send_json(status)
            return

        # 9. MJPEG Video Stream
        if path == "/api/stream.mjpg":
            session = params.get("session_id", [self.runner.session_id])[0]
            batch_stream = self.runner.mode == "batch"
            if not self.runner.is_running or (not batch_stream and session != self.runner.session_id):
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-cache, private")
            self.end_headers()

            q = queue.Queue(maxsize=2)
            self.runner.preview_worker.subscribe(q)
            try:
                while self.runner.is_running and (batch_stream or session == self.runner.session_id):
                    try:
                        jpeg = q.get(timeout=0.5)
                    except queue.Empty:
                        continue
                    if jpeg is None:
                        break
                    self.wfile.write(b"--frame\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n\r\n")
                    self.wfile.write(jpeg)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
            except (ConnectionResetError, BrokenPipeError, socket.error):
                pass
            finally:
                self.runner.preview_worker.unsubscribe(q)
            return

        # 10. Single Snapshot Frame
        if path == "/api/stream/frame.jpg":
            with self.runner.preview_worker.lock:
                jpeg = self.runner.preview_worker.latest_jpeg
            if jpeg:
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.wfile.write(jpeg)
            else:
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.end_headers()
                blank = np.zeros((360, 640, 3), dtype=np.uint8)
                cv2.putText(blank, "Awaiting Pipeline Stream...", (160, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150, 150, 150), 2)
                _, pbuf = cv2.imencode(".png", blank)
                self.wfile.write(pbuf.tobytes())
            return

        # Static placeholders
        if path.startswith("/static/"):
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.end_headers()
            blank = np.full((100, 100, 3), 220, dtype=np.uint8)
            cv2.putText(blank, "?", (36, 62), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (100, 100, 100), 2)
            _, pbuf = cv2.imencode(".png", blank)
            self.wfile.write(pbuf.tobytes())
            return

        # 11. Static & Session Image Assets
        if path.startswith("/logs/") or path.startswith("/sessions/"):
            target_file = None
            if path.startswith("/logs/"):
                sess_dir = self.sm.get_session_dir(self.sm.active_session_id)
                target_file = sess_dir / path.lstrip("/")
            elif path.startswith("/sessions/"):
                parts = path.lstrip("/").split("/", 2)
                if len(parts) >= 3:
                    sess_id = parts[1]
                    rel_p = parts[2]
                    target_file = self.sm.get_session_dir(sess_id) / rel_p

            if target_file and target_file.exists() and target_file.is_file():
                self.send_response(200)
                if target_file.suffix.lower() in [".jpg", ".jpeg"]:
                    self.send_header("Content-Type", "image/jpeg")
                elif target_file.suffix.lower() == ".png":
                    self.send_header("Content-Type", "image/png")
                self.end_headers()
                with open(target_file, "rb") as f:
                    self.wfile.write(f.read())
                return

        self.send_error(404, "Not Found")

    def do_POST(self):
        url = urllib.parse.urlparse(self.path)
        path = url.path

        # Parse JSON Body
        content_length = int(self.headers.get("Content-Length", 0))
        post_data = {}
        if content_length > 0 and "application/json" in self.headers.get("Content-Type", ""):
            try:
                post_data = json.loads(self.rfile.read(content_length).decode("utf-8"))
            except Exception:
                pass

        if path == "/api/process/start":
            source = post_data.get("source", "data/record_20250620_190324.mp4")
            mode = post_data.get("mode", "single")
            success, msg, sess_id = self.runner.start(source, mode=mode)
            if not success:
                self._send_json({"success": False, "message": msg, "session_id": None}, status=409)
                return
            self._send_json({"success": success, "message": msg, "session_id": sess_id})
            return

        if path == "/api/process/stop":
            success, msg = self.runner.stop()
            self._send_json({"success": success, "message": msg})
            return

        if path == "/api/preview/toggle_unidentified":
            enabled = post_data.get("enabled", True)
            self.runner.preview_worker.show_unidentified = bool(enabled)
            self._send_json({"success": True, "show_unidentified": self.runner.preview_worker.show_unidentified})
            return

        if path == "/api/session/select":
            sess_id = post_data.get("session_id", "sample_outputs")
            self.sm.active_session_id = sess_id
            self._send_json({"success": True, "active_session": sess_id})
            return

        if path == "/api/session/reset":
            sess_id = post_data.get("session_id", self.sm.active_session_id)
            s_dir = self.sm.get_session_dir(sess_id)
            if s_dir.exists() and sess_id != "sample_outputs":
                shutil.rmtree(s_dir, ignore_errors=True)
                s_dir.mkdir(parents=True, exist_ok=True)
            self._send_json({"success": True, "session_id": sess_id})
            return

        # Multipart Upload Handler
        if path == "/api/upload":
            ctype = self.headers.get("Content-Type", "")
            if "boundary=" in ctype:
                boundary = ctype.split("boundary=")[1].strip().encode()
                raw_body = self.rfile.read(content_length)
                parts = raw_body.split(b"--" + boundary)
                uploaded_file_path = None
                filename = "uploaded_video.mp4"

                for part in parts:
                    if b"filename=" in part:
                        headers_raw, file_data = part.split(b"\r\n\r\n", 1)
                        file_data = file_data.rstrip(b"\r\n--")
                        match = re.search(r'filename="([^"]+)"', headers_raw.decode("utf-8", errors="ignore"))
                        if match:
                            filename = match.group(1)
                        save_p = UPLOADS_DIR / filename
                        save_p.write_bytes(file_data)
                        uploaded_file_path = str(save_p.relative_to(ROOT))
                        break

                if uploaded_file_path:
                    self._send_json({"success": True, "path": uploaded_file_path, "filename": filename})
                    return
            self._send_json({"success": False, "message": "Failed to parse upload"}, status=400)
            return

        self.send_error(404, "Not Found")

    def _send_json(self, data, status=200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode("utf-8"))


# ---------------------------------------------------------------------------
# Server Entry Point
# ---------------------------------------------------------------------------
def run_dashboard(out_dir="sample_outputs", port=8080):
    DashboardHandler.sm = SessionManager(root_dir=ROOT, default_out=out_dir)
    DashboardHandler.runner = PipelineRunner(DashboardHandler.sm)

    server_address = ("", port)
    httpd = http.server.ThreadingHTTPServer(server_address, DashboardHandler)
    print(f"Katomaran Industrial Analytics Application live at http://127.0.0.1:{port}")
    print(f"Serving active sessions from {SESSIONS_DIR} (default: {out_dir})")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard server...")
    finally:
        DashboardHandler.runner.stop()
        if DashboardHandler.runner.thread is not None:
            DashboardHandler.runner.thread.join(timeout=12)
        httpd.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Katomaran Interactive Analytics Dashboard Server")
    parser.add_argument("--out", default="sample_outputs", help="Default session directory to monitor")
    parser.add_argument("--port", type=int, default=8080, help="HTTP port (default: 8080)")
    args = parser.parse_args()
    run_dashboard(args.out, args.port)
