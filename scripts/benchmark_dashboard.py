"""Measure the normal dashboard runner with isolated session output."""

import argparse
import json
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from threading import Thread, current_thread
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import psutil

import dashboard
from eval import check_output
from profile_pipeline import Profiler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data/record_20250620_190324.mp4")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("preview", "no-preview", "browser"), required=True)
    parser.add_argument("--port", type=int, default=18088)
    parser.add_argument("--record-preview", action="store_true")
    args = parser.parse_args()

    output = args.out.resolve()
    output.mkdir(parents=True)
    dashboard.SESSIONS_DIR = output
    manager = dashboard.SessionManager()
    runner = dashboard.PipelineRunner(manager)
    preview = runner.preview_worker
    profiler = Profiler()
    process = psutil.Process()
    process_snapshot = process.num_threads()
    preview_dir = output / "preview"
    if args.record_preview:
        preview_dir.mkdir()
    counters = {"encoded": 0, "mjpeg_subscriptions": 0}
    recorded_frames = []
    imencode = cv2.imencode
    encode_preview = profiler.timed("preview_jpeg_encode", imencode)
    submit = preview.submit_frame
    subscribe = preview.subscribe

    def encode(*encode_args, **kwargs):
        if current_thread() is not preview.thread:
            return imencode(*encode_args, **kwargs)
        result = encode_preview(*encode_args, **kwargs)
        if result[0]:
            counters["encoded"] += 1
            if args.record_preview:
                recorded_frames.append((time.perf_counter(), result[1].tobytes()))
        return result

    def on_subscribe(queue):
        counters["mjpeg_subscriptions"] += 1
        subscribe(queue)

    with ExitStack() as stack:
        stack.enter_context(patch.object(cv2, "imencode", encode))
        stack.enter_context(patch.object(preview, "subscribe", on_subscribe))
        if args.mode == "no-preview":
            stack.enter_context(patch.object(preview, "submit_frame", lambda *_: None))
        else:
            stack.enter_context(patch.object(preview, "submit_frame", profiler.timed("preview_submit", submit)))

        if args.mode == "browser":
            dashboard.DashboardHandler.sm = manager
            dashboard.DashboardHandler.runner = runner
            get = dashboard.DashboardHandler.do_GET
            stream = profiler.timed("mjpeg_stream", get)

            def get_with_stream_timing(handler):
                if handler.path.partition("?")[0] == "/api/stream.mjpg":
                    return stream(handler)
                return get(handler)

            stack.enter_context(patch.object(dashboard.DashboardHandler, "do_GET", get_with_stream_timing))
            server = stack.enter_context(dashboard.http.server.ThreadingHTTPServer(
                ("127.0.0.1", args.port), dashboard.DashboardHandler,
            ))
            server_thread = Thread(target=server.serve_forever, daemon=True)
            server_thread.start()
            stack.callback(server.shutdown)
            print(f"Start {args.source.name} in the browser at http://127.0.0.1:{args.port}", flush=True)
            deadline = time.monotonic() + 120
            while not runner.is_running and time.monotonic() < deadline:
                time.sleep(0.05)
            if not runner.is_running:
                raise RuntimeError("No browser session started")
            start_wall = time.perf_counter()
            start_cpu = time.process_time()
        else:
            start_wall = time.perf_counter()
            start_cpu = time.process_time()
            success, message, _ = runner.start(str(args.source.resolve()))
            if not success:
                raise RuntimeError(message)

        samples = []
        while runner.is_running:
            with runner.lock:
                samples.append({**runner.progress, "threads": process.num_threads()})
            time.sleep(0.25)
        runner.thread.join()
        elapsed = time.perf_counter() - start_wall
        cpu_s = time.process_time() - start_cpu

    if runner.progress["status"] != "COMPLETED":
        raise RuntimeError(runner.progress["status"])
    if Path(runner.current_source).name != args.source.name:
        raise RuntimeError(f"Unexpected source {runner.current_source}")
    if args.mode != "no-preview" and not counters["encoded"]:
        raise RuntimeError("Preview worker did not encode any frames")
    if args.mode == "browser" and not counters["mjpeg_subscriptions"]:
        raise RuntimeError("Browser session completed without a preview subscription")
    metrics = json.loads((runner.out_dir / "metrics.json").read_text())
    problems, check = check_output(runner.out_dir)
    for index, (_, image) in enumerate(recorded_frames, 1):
        (preview_dir / f"{index:05d}.jpg").write_bytes(image)
    if len(recorded_frames) > 1:
        counters["recorded_fps"] = round(
            (len(recorded_frames) - 1) / (recorded_frames[-1][0] - recorded_frames[0][0]), 3
        )
    report = {
        "mode": args.mode,
        "wall_s_observed": round(elapsed, 3),
        "dashboard_cpu_s": round(cpu_s, 3),
        "threads_before_start": process_snapshot,
        "max_threads": max((sample["threads"] for sample in samples), default=process_snapshot),
        "preview": counters,
        "stages": profiler.report(),
        "progress_samples": samples,
        "metrics": metrics,
        "output": {"problems": problems, **check},
    }
    (output / "dashboard.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "progress_samples"}, indent=2))
    if problems:
        raise RuntimeError("Dashboard event output did not pass")


if __name__ == "__main__":
    main()
