"""Measure stages of the production frame loop without changing its decisions."""

import argparse
import contextvars
import functools
import json
import sys
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from threading import Event, Thread
from unittest.mock import patch

import cv2
import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run import load_config
from vcount import align, models, pipeline, store
from vcount.source import open_source


class Profiler:
    def __init__(self):
        self.samples = defaultdict(list)
        self.phase = contextvars.ContextVar("phase", default="all")
        self.detector_pass = contextvars.ContextVar("detector_pass", default="other")

    def timed(self, stage, operation):
        @functools.wraps(operation)
        def wrapped(*args, **kwargs):
            key = stage() if callable(stage) else stage
            start = time.perf_counter_ns()
            cpu_start = time.thread_time_ns()
            try:
                return operation(*args, **kwargs)
            finally:
                self.samples[(self.phase.get(), key)].append(
                    (time.perf_counter_ns() - start, time.thread_time_ns() - cpu_start)
                )
        return wrapped

    def report(self):
        rows = []
        for (phase, stage), durations in sorted(self.samples.items()):
            wall, cpu = np.asarray(durations).T / 1_000_000
            rows.append({
                "phase": phase,
                "stage": stage,
                "calls": len(wall),
                "wall_s": round(float(wall.sum() / 1000), 4),
                "caller_cpu_s": round(float(cpu.sum() / 1000), 4),
                "mean_ms": round(float(wall.mean()), 4),
                "p50_ms": round(float(np.percentile(wall, 50)), 4),
                "p95_ms": round(float(np.percentile(wall, 95)), 4),
            })
        return rows


class ConnectionProbe:
    def __init__(self, connection, profiler):
        self.connection = connection
        self.execute = profiler.timed("sqlite_execute", connection.execute)
        self.commit = profiler.timed("sqlite_commit", connection.commit)
        self.finish_transaction = profiler.timed("sqlite_transaction_end", connection.__exit__)

    def __enter__(self):
        return self.connection.__enter__()

    def __exit__(self, *exc):
        return self.finish_transaction(*exc)

    def __getattr__(self, name):
        return getattr(self.connection, name)


def sample_threads(process, stop, samples):
    previous = {}
    while not stop.wait(0.25):
        current = {t.id: t.user_time + t.system_time for t in process.threads()}
        active = sum(cpu - previous.get(tid, cpu) >= 0.01 for tid, cpu in current.items())
        switches = process.num_ctx_switches()
        samples.append({
            "threads": len(current), "threads_cpu_delta_at_least_10ms": active,
            "rss_mib": round(process.memory_info().rss / 2**20, 1),
            "voluntary_context_switches_main": switches.voluntary,
            "involuntary_context_switches_main": switches.involuntary,
        })
        previous = current


def profile_run(source_path, config_path, output, max_frames=None, num_threads=None,
                recognizer_threads=None, spin=None, spin_us=None, recognizer_spin_us=None):
    output.mkdir(parents=True)
    cfg = load_config(config_path)
    if num_threads is not None:
        cfg["num_threads"] = num_threads
    if recognizer_threads is not None:
        cfg["recognizer_threads"] = recognizer_threads
    if spin is False:
        cfg["ort_spin_duration_us"] = 0
    if spin_us is not None:
        cfg["ort_spin_duration_us"] = spin_us
    if recognizer_spin_us is not None:
        cfg["recognizer_spin_duration_us"] = recognizer_spin_us
    profiler = Profiler()
    process = psutil.Process()
    topology = {"imports": process.num_threads()}
    start_cpu = time.process_time()

    def record_session(path, *args, **kwargs):
        session = original_session(path, *args, **kwargs)
        topology[Path(path).name] = process.num_threads()
        return session

    original_session = models._session
    with patch.object(models, "_session", record_session):
        detector, embedder = models.load_models(cfg)
    output_store = store.Store(output)
    topology["store_open"] = process.num_threads()
    source = open_source(source_path)
    topology["source_open"] = process.num_threads()
    pipe = pipeline.Pipeline(cfg, detector, embedder, output_store)
    stop = Event()
    thread_samples = []
    monitor_stop = Event()
    monitor = Thread(target=sample_threads, args=(process, monitor_stop, thread_samples), daemon=True)

    def stage_for_detector_pass(stage):
        return lambda: f"{profiler.detector_pass.get()}_{stage}"

    def detector_pass(name, detect):
        def tracked(*args, **kwargs):
            token = profiler.detector_pass.set(name)
            try:
                return detect(*args, **kwargs)
            finally:
                profiler.detector_pass.reset(token)
        return profiler.timed(name, tracked)

    def frame_process(frame, timestamp):
        active = pipe.visits.open or pipe.tracker.tracks
        token = profiler.phase.set("with_tracks" if active else "no_tracks")
        try:
            process_frame(frame, timestamp)
        finally:
            profiler.phase.reset(token)
        if max_frames and pipe.frame_idx >= max_frames:
            stop.set()

    process_frame = pipe.process
    output_store.db = ConnectionProbe(output_store.db, profiler)
    monitor.start()
    try:
        with ExitStack() as stack:
            operations = [
                (source, "read", "source_decode"),
                (pipeline.Prefetcher, "get", "prefetch_wait"),
                (detector.session, "run", stage_for_detector_pass("inference")),
                (detector, "_postprocess", stage_for_detector_pass("postprocess")),
                (cv2, "resize", stage_for_detector_pass("resize")),
                (cv2, "flip", stage_for_detector_pass("flip")),
                (cv2.dnn, "blobFromImage", stage_for_detector_pass("blob")),
                (pipeline, "align_face", "alignment"),
                (pipeline, "face_quality", "quality"),
                (align, "sharpness", "sharpness"),
                (embedder.session, "run", "arcface_inference"),
                (pipe.gallery, "match", "gallery_match"),
                (pipe.gallery, "similarity", "gallery_similarity"),
                (pipe.gallery, "add", "gallery_add"),
                (pipe.tracker, "update", "tracker"),
                (pipe.visits, "seen", "visit_seen"),
                (pipe.visits, "expire", "visit_expire"),
                (output_store, "add_event", "store_event_total"),
                (output_store.jsonl, "write", "jsonl_write"),
                (output_store.jsonl, "flush", "jsonl_flush"),
                (output_store.log, "info", "audit_log"),
                (store, "_replace_file", "crop_publication"),
                (store.os, "fsync", "fsync"),
                (cv2, "imencode", "crop_encode"),
                (cv2, "imwrite", "optional_full_frame_write"),
            ]
            for owner, name, stage in operations:
                stack.enter_context(patch.object(owner, name, profiler.timed(stage, getattr(owner, name))))
            stack.enter_context(patch.object(detector, "detect", detector_pass("primary", detector.detect)))
            stack.enter_context(patch.object(detector, "detect_resized", detector_pass("mirror", detector.detect_resized)))
            stack.enter_context(patch.object(pipe, "process", frame_process))
            original_embed = embedder.embed

            def embed(aligned):
                token = profiler.detector_pass.set("arcface")
                try:
                    return original_embed(aligned)
                finally:
                    profiler.detector_pass.reset(token)

            stack.enter_context(patch.object(embedder, "embed", embed))
            metrics = pipeline.run(pipe, source, stop)
    finally:
        source.close()
        output_store.close()
        monitor_stop.set()
        monitor.join()

    report = {
        "metrics": metrics,
        "process_cpu_s_including_setup": round(time.process_time() - start_cpu, 3),
        "thread_counts_at_setup": topology,
        "video_backend": cv2.videoio_registry.getBackendName(cv2.CAP_FFMPEG),
        "opencv_threads": cv2.getNumThreads(),
        "config_num_threads": cfg["num_threads"],
        "config_recognizer_threads": cfg.get("recognizer_threads"),
        "ort_spin_duration_us": cfg.get("ort_spin_duration_us"),
        "recognizer_spin_duration_us": cfg.get("recognizer_spin_duration_us"),
        "thread_samples": thread_samples,
        "stages": profiler.report(),
    }
    (output / "profile.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{metrics['frames_processed']} frames at {metrics['fps']} FPS; {output / 'profile.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=str(ROOT / "data" / "record_20250620_190324.mp4"))
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--out", type=Path, default=ROOT / "out_prof")
    parser.add_argument("--frames", type=int, default=0, help="Stop after this many frames. Zero runs to EOF.")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--recognizer-threads", type=int)
    parser.add_argument("--spin", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--spin-us", type=int)
    parser.add_argument("--recognizer-spin-us", type=int)
    args = parser.parse_args()
    profile_run(args.source, args.config, args.out, args.frames, args.threads, args.recognizer_threads,
                args.spin, args.spin_us, args.recognizer_spin_us)
