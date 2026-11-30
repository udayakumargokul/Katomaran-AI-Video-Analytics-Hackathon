#!/usr/bin/env python3
"""Unified Demo Launcher for Katomaran Visitor Counter & Real-Time Analytics Dashboard.
Launches the validated visitor counter pipeline alongside the industrial analytics dashboard.
Handles graceful shutdown of both services on Ctrl+C.

Usage:
    python demo.py
    python demo.py --source data/record_20250620_190324.mp4 --port 8080
    python demo.py --source rtsp://127.0.0.1:8554/live --port 8080
"""
import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable


def main():
    parser = argparse.ArgumentParser(description="Katomaran Unified Demo Launcher")
    parser.add_argument("--source", default=str(ROOT / "data" / "record_20250620_190324.mp4"),
                        help="Path to video file or RTSP stream URL")
    parser.add_argument("--config", default=str(ROOT / "config.json"),
                        help="Path to pipeline configuration JSON")
    parser.add_argument("--out", default=str(ROOT / "out"),
                        help="Output directory for events, database, and crops")
    parser.add_argument("--port", type=int, default=8080,
                        help="Port for analytics dashboard (default: 8080)")
    parser.add_argument("--no-dashboard", action="store_true",
                        help="Run pipeline only without launching dashboard")
    args = parser.parse_args()

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("KATOMARAN VISITOR COUNTER — LIVE DEMO MODE")
    print("=" * 70)
    print(f"Source        : {args.source}")
    print(f"Configuration : {args.config}")
    print(f"Output Directory: {out_dir}")

    dash_proc = None
    if not args.no_dashboard:
        print(f"Dashboard URL : http://127.0.0.1:{args.port}")
        dash_cmd = [
            PYTHON, str(ROOT / "dashboard.py"),
            "--out", str(out_dir),
            "--port", str(args.port)
        ]
        dash_proc = subprocess.Popen(dash_cmd, cwd=ROOT)
        time.sleep(1.0)
        if dash_proc.poll() is not None:
            print("WARNING: Dashboard failed to start. Continuing with pipeline...")
            dash_proc = None
        else:
            print("Analytics dashboard online.")

    print("\nStarting video analytics pipeline...")
    print("Press Ctrl+C at any time for clean shutdown.")
    print("-" * 70)

    run_cmd = [
        PYTHON, str(ROOT / "run.py"),
        "--source", str(args.source),
        "--config", str(args.config),
        "--out", str(out_dir)
    ]

    pipeline_proc = subprocess.Popen(run_cmd, cwd=ROOT)

    def shutdown(signum, frame):
        print("\nInitiating clean demo shutdown...")
        if pipeline_proc.poll() is None:
            pipeline_proc.terminate()
            try:
                pipeline_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pipeline_proc.kill()
        if dash_proc and dash_proc.poll() is None:
            dash_proc.terminate()
            try:
                dash_proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                dash_proc.kill()
        print("Demo services stopped cleanly.")
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    # Wait for pipeline to finish
    rc = pipeline_proc.wait()
    print(f"\nPipeline processing ended with exit code {rc}.")

    if dash_proc and dash_proc.poll() is None:
        print(f"Dashboard remains live at http://127.0.0.1:{args.port} for reviewing outputs.")
        print("Press Ctrl+C to stop dashboard server.")
        try:
            dash_proc.wait()
        except KeyboardInterrupt:
            shutdown(None, None)


if __name__ == "__main__":
    main()
