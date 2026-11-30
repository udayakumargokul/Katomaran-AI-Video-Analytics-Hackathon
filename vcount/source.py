"""Video input. Every frame comes with its video time in seconds."""
import os
import re
import sys
import threading
import time

import cv2


def source_type(src):
    value = str(src)
    if re.fullmatch(r"(?:/dev/video)?[0-9]+", value):
        return "webcam"
    return "rtsp" if "://" in value else "video"


def open_source(src):
    kind = source_type(src)
    if kind == "webcam":
        return WebcamSource(int(str(src).removeprefix("/dev/video")))
    return LiveSource(src) if kind == "rtsp" else VideoSource(src)


class WebcamSource:
    """Local camera, timestamped from the first captured frame using a monotonic clock."""

    is_live = True

    def __init__(self, index):
        device = f"/dev/video{index}"
        backend = cv2.CAP_ANY
        if sys.platform.startswith("linux"):
            if not os.path.exists(device):
                raise RuntimeError(f"Webcam {device} is unavailable. Check the connection and device index.")
            if not os.access(device, os.R_OK | os.W_OK):
                raise RuntimeError(f"Webcam permission denied. Check read/write access to {device}.")
            backend = cv2.CAP_V4L2
        self.cap = cv2.VideoCapture(index, backend)
        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError(f"Cannot open webcam {index}. Check whether another app is using the camera.")
        self.frames_read = 0
        self.ended = False
        self.error = None
        self._start = None
        self._lock = threading.Lock()

    def read(self, timeout=None):
        with self._lock:
            if self.ended:
                return None
            try:
                ok, frame = self.cap.read()
            except cv2.error:
                ok, frame = False, None
            if not ok or frame is None or not frame.size:
                self.ended = True
                self.error = "Webcam stopped delivering frames. Check its connection and close other camera apps."
                return None
            now = time.perf_counter()
            if self._start is None:
                self._start = now
            self.frames_read += 1
            return frame, now - self._start, now

    def close(self):
        with self._lock:
            self.ended = True
            self.cap.release()


def open_stream(url, timeout_ms=5000):
    params = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, timeout_ms, cv2.CAP_PROP_READ_TIMEOUT_MSEC, timeout_ms]
    return cv2.VideoCapture(url, cv2.CAP_FFMPEG, params)


class VideoSource:
    """Reads every frame of a video in order."""

    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open video {path}")
        self.frames_read = 0
        self.ended = False

    def read(self, timeout=None):
        """(frame, video_time_s, read_time) or None at the end of the file. Video time is the frame's PTS."""
        ok, frame = self.cap.read()
        if not ok:
            self.ended = True
            return None
        self.frames_read += 1
        return frame, self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, time.perf_counter()

    def close(self):
        self.cap.release()


class LiveSource:
    """RTSP (or any live URL). A reader thread decodes continuously and keeps only the latest frame,
    so a slow pipeline skips frames instead of falling behind. Reconnects with exponential backoff when the stream drops."""

    is_live = True

    def __init__(self, url, open_capture=open_stream, reconnect_s=1.0, max_backoff_s=10.0):
        self.url = url
        self.open_capture = open_capture
        self.reconnect_s = max(0.1, float(reconnect_s))
        self.max_backoff_s = max(self.reconnect_s, float(max_backoff_s))
        self.frames_read = 0
        self.ended = False  # a live stream never ends on its own
        self._latest = None
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self):
        offset = 0.0  # keeps video time increasing across reconnects
        last_t = 0.0
        backoff = self.reconnect_s
        while not self._stop.is_set():
            cap = None
            try:
                cap = self.open_capture(self.url)
                if not cap.isOpened():
                    self._stop.wait(backoff)
                    backoff = min(self.max_backoff_s, backoff * 1.5)
                    continue

                first_pts = None
                connected = False
                while not self._stop.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None or frame.size == 0:
                        break

                    if not connected:
                        connected = True
                        backoff = self.reconnect_s  # reset backoff on successful read

                    pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                    if first_pts is None:
                        first_pts = pts
                    last_t = max(last_t, offset + max(0.0, pts - first_pts))
                    with self._cond:
                        self._latest = (frame, last_t, time.perf_counter())
                        self.frames_read += 1
                        self._cond.notify()
            except Exception:
                pass
            finally:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass

            offset = last_t + 1e-3
            self._stop.wait(backoff)
            backoff = min(self.max_backoff_s, backoff * 1.5)

    def read(self, timeout=0.5):
        """Latest frame not yet returned, or None if none arrived within timeout."""
        with self._cond:
            if self._latest is None:
                self._cond.wait(timeout)
            item, self._latest = self._latest, None
            return item

    def close(self):
        self._stop.set()
        self._thread.join(timeout=5)
