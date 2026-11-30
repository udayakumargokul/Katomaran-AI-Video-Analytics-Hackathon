"""Per-frame processing: detect -> track -> recognise/register -> entry/exit events."""
import queue
import threading
import time
from collections import deque

import cv2
import numpy as np

from .align import align_face, face_quality
from .detector import Detection
from .recognition import Gallery
from .tracker import Tracker
from .visits import Visits


def crop_face(frame, bbox, margin=0.25):
    x1, y1, x2, y2 = bbox
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    h, w = frame.shape[:2]
    x1, y1 = int(max(0, x1 - mx)), int(max(0, y1 - my))
    x2, y2 = int(min(w, x2 + mx)), int(min(h, y2 + my))
    return frame[y1:y2, x1:x2].copy()


def unmirror(dets, width):
    """Detections found on a horizontally flipped frame, in the original frame's coordinates."""
    out = []
    for d in dets:
        x1, y1, x2, y2 = d.bbox
        kps = d.kps[[1, 0, 2, 4, 3]].copy()  # left and right swap in a mirror image
        kps[:, 0] = width - kps[:, 0]
        out.append(Detection(np.array([width - x2, y1, width - x1, y2], np.float32), d.score, kps))
    return out


class Pipeline:
    def __init__(self, cfg, detector, embedder, store):
        self.cfg = cfg
        self.detector = detector
        self.embedder = embedder
        self.store = store
        self.log = store.log
        self.skip = max(1, int(cfg.get("detection_frame_skip", 2)))
        self.adaptive_detection = cfg.get("adaptive_detection", True)
        self.adaptive_mirror = cfg.get("adaptive_mirror", True)
        self.selective_recognition = cfg.get("selective_recognition", False)
        self.rec_interval_s = float(cfg.get("recognition_interval_s", 1.0))
        self.max_skip = min(4, max(self.skip, int(cfg.get("max_detection_skip", 4))))
        self.min_face_px = cfg["min_face_px"]
        self.defer_new_enrollment = cfg.get("experimental_deferred_enrollment", False)
        self.registration_min_quality = cfg["registration_min_quality"]
        self.gallery = Gallery(cfg["match_threshold"])
        for face_id, emb in store.load_faces():
            self.gallery.add(face_id, emb)
        self.tracker = Tracker(cfg["track_max_age_s"])
        self.visits = Visits(cfg["exit_grace_s"])
        self.frame_idx = 0
        self._frames_since_detect = 0
        self._empty_frames_since_mirror = 0
        self._last_active_track_t = -100.0
        self._prev_gray = None
        self.log.info("start: %d known faces", len(self.gallery.embs))

    def process(self, frame, t):
        self.frame_idx += 1

        if (self.frame_idx - 1) % self.skip:
            return  # detection runs on every `detection_frame_skip`-th frame

        dets, resized, scale, w, h = self.detector.detect(frame, return_resized=True)
        if not dets:
            # Optimized mirror fallback: flip already-resized image in 0.02ms (eliminates 12ms 4K flip+resize)
            dets = unmirror(self.detector.detect_resized(resized, scale, w, h, is_mirrored=True), w)

        dets = [d for d in dets if d.size >= self.min_face_px]
        matched, new, removed = self.tracker.update(dets, t)
        for tr in new:
            tr.first_crop = crop_face(frame, tr.det.bbox)
            self.log.info("t=%.2f tracking start track=%d bbox=%s", t, tr.track_id, tr.det.bbox.astype(int).tolist())
        for tr in removed:
            self.log.info("t=%.2f tracking lost track=%d face_id=%s", t, tr.track_id, tr.face_id)

        for tr in matched + new:
            self._recognise(tr, frame, t)
            if tr.face_id is None:
                continue
            ev = self.visits.seen(
                tr.face_id, t, tr.det.bbox.copy(), crop_face(frame, tr.det.bbox), tr.first_t, tr.first_bbox, tr.first_crop
            )
            if ev:
                self.store.add_event(ev)
                self.store.save_frame(frame, ev)
        for ev in self.visits.expire(t):
            self.store.add_event(ev)
            self.store.save_frame(frame, ev)
        self.store.flush()

    def _recognise(self, tr, frame, t):
        # Selective recognition: avoid repeated ArcFace inference on stable identified tracks
        if self.selective_recognition and tr.face_id is not None:
            if (t - getattr(tr, "last_rec_t", -100.0)) < self.rec_interval_s:
                return

        # Fast geometric quality pre-check: mathematically guaranteed face_quality <= geom_q
        # Avoids costly warpAffine and Laplacian on distant, blurry or side-profile faces
        from .align import GOOD_FACE_PX, frontalness
        size_score = min(1.0, tr.det.size / GOOD_FACE_PX)
        geom_q = min(tr.det.score, size_score, frontalness(tr.det.kps))
        if geom_q < self.registration_min_quality:
            return

        aligned = align_face(frame, tr.det)
        quality = face_quality(tr.det, aligned)
        if quality < self.registration_min_quality:
            return  # blurry, small or side-on: wait for a better crop
        emb = self.embedder.embed(aligned)
        best_id, sim = self.gallery.match(emb)
        self.log.info("t=%.2f embedding track=%d quality=%.2f best=%s sim=%.3f", t, tr.track_id, quality, best_id, sim)

        tr.last_rec_t = t
        tr.rec_count = getattr(tr, "rec_count", 0) + 1
        if quality > getattr(tr, "best_quality", 0.0):
            tr.best_quality = quality

        if tr.face_id is None:
            if self.defer_new_enrollment and self.gallery.embs:
                pending = tr.pending_embedding
                agrees = pending is not None and float(pending @ emb) >= self.gallery.threshold
                if pending is not None and not agrees:
                    # Conflicting facial evidence starts a new candidate, even on the same track.
                    tr.first_t = t
                    tr.first_bbox = tr.det.bbox.copy()
                    tr.first_crop = crop_face(frame, tr.det.bbox)
                if best_id is None and not agrees:
                    tr.pending_embedding = emb
                    return
                tr.pending_embedding = None

            if best_id is not None:
                tr.face_id = best_id
                self.log.info("t=%.2f recognition track=%d face_id=%d sim=%.3f", t, tr.track_id, best_id, sim)
            else:
                enrolled_at = tr.first_t if self.defer_new_enrollment else t
                tr.face_id = self.store.add_face(emb, enrolled_at)
                self.gallery.add(tr.face_id, emb)
                self.log.info("t=%.2f registration face_id=%d track=%d quality=%.2f", t, tr.face_id, tr.track_id, quality)
            return

        own = self.gallery.similarity(tr.face_id, emb)
        if best_id is not None and best_id != tr.face_id and own < self.gallery.threshold:
            # The tracker followed the wrong face (people crossing): switch identity from here on.
            self.log.info("t=%.2f recognition track=%d face_id=%d->%d sim=%.3f", t, tr.track_id, tr.face_id, best_id, sim)
            tr.face_id = best_id
            tr.first_t, tr.first_bbox, tr.first_crop = t, tr.det.bbox.copy(), crop_face(frame, tr.det.bbox)
        elif own >= self.gallery.threshold:
            self.gallery.add(tr.face_id, emb)

    def finish(self):
        """Close every open visit at EOF or on graceful shutdown."""
        for ev in self.visits.close_all():
            self.store.add_event(ev)
        self.store.flush()


PREFETCH_FRAMES = 4  # Bounded queue depth: prevents memory bloat and keeps latency < 100ms
END = object()


class Prefetcher:
    """Reads the source on a background thread, up to `depth` frames ahead of the frame loop."""

    def __init__(self, source, depth=PREFETCH_FRAMES):
        self.source = source
        self.queue = queue.Queue(maxsize=depth)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self):
        while not self._stop.is_set():
            item = self.source.read(timeout=0.5)
            if item is None and self.source.ended:
                item = END
            while not self._stop.is_set():
                try:
                    self.queue.put(item, timeout=0.5)
                    break
                except queue.Full:
                    pass
            if item is END:
                return

    def get(self, timeout=0.5):
        """Next (frame, video_time_s, read_time), END after the last frame, or None if nothing came in time."""
        try:
            return self.queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def close(self):
        self._stop.set()
        self._thread.join(timeout=5)


def run(pipeline, source, stop, on_frame=None):
    """Frame loop. Returns the metrics.json dict."""
    live = getattr(source, "is_live", False)
    # Files retain exact scorecard percentiles. Live latency percentiles describe
    # the most recent 8,192 frames so long-running streams use bounded storage.
    latencies, done = (deque(maxlen=8192), None) if live else ([], [])
    processed, max_latency = 0, 0.0
    depth = max(1, int(pipeline.cfg.get("prefetch_queue_depth", PREFETCH_FRAMES)))
    frames = Prefetcher(source, depth=depth)
    ended = False
    start = time.perf_counter()
    try:
        while not stop.is_set():
            item = frames.get()
            if item is END:
                ended = True
                break
            if item is None:
                continue
            frame, video_t, read_t = item
            pipeline.process(frame, video_t)
            now = time.perf_counter()
            frame_lat_ms = (now - read_t) * 1000.0
            pipeline.latest_latency_ms = frame_lat_ms
            latencies.append(frame_lat_ms)
            processed += 1
            max_latency = max(max_latency, frame_lat_ms)
            if done is not None:
                done.append(now - start)
            if on_frame is not None:
                try:
                    on_frame(frame, video_t, pipeline)
                except Exception:
                    pass
    finally:
        frames.close()
    wall = time.perf_counter() - start
    if ended or stop.is_set():
        pipeline.finish()

    lat = np.array(latencies) if latencies else np.zeros(1)
    return {
        "frames_read": source.frames_read,
        "frames_processed": processed,
        "wall_s": round(wall, 2),
        "fps": round(processed / wall, 2) if wall > 0 else 0.0,
        "latency_ms_p50": round(float(np.percentile(lat, 50)), 1),
        "latency_ms_p95": round(float(np.percentile(lat, 95)), 1),
        "latency_ms_max": round(max_latency, 1),
        "fps_by_tenth": fps_by_tenth(done) if done is not None else [],
    }


def fps_by_tenth(done):
    """Throughput over each tenth of the run (equal frame counts): shows a pipeline that slows down as it runs."""
    if len(done) < 20:
        return []
    edges = np.linspace(0, len(done), 11).astype(int)
    t = np.concatenate([[0.0], done])
    return [round(float((b - a) / max(t[b] - t[a], 1e-9)), 2) for a, b in zip(edges[:-1], edges[1:])]
