"""Exercise the normal CLI against a loopback RTSP publisher and a disconnect."""

import argparse
import json
import signal
import socket
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import check_output, read_events


def finish(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def launch(stack, output, name, command):
    log = stack.enter_context((output / f"{name}.txt").open("w"))
    process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    stack.callback(finish, process)
    return process


def wait_until(condition, name, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.2)
    raise RuntimeError(f"Timed out waiting for {name}")


def port_listening(port):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


def exercise_reconnect(args):
    output = args.out.resolve()
    output.mkdir(parents=True)
    stream = output / "live"
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    url = f"rtsp://127.0.0.1:{port}/live"
    config = output / "mediamtx.yml"
    config.write_text(f"""logLevel: info
rtspAddress: 127.0.0.1:{port}
protocols: [tcp]
rtmp: no
hls: no
webrtc: no
srt: no
paths:
  live:
    source: publisher
""")
    publish = [
        args.ffmpeg, "-nostdin", "-re", "-stream_loop", "-1", "-i", str(args.source.resolve()),
        "-an", "-c:v", "copy", "-f", "rtsp", "-rtsp_transport", "tcp", url,
    ]
    with ExitStack() as stack:
        server = launch(stack, output, "mediamtx", [args.mediamtx, str(config)])
        wait_until(lambda: server.poll() is None and port_listening(port), "RTSP server", 5)
        first = launch(stack, output, "publisher-first", publish)
        run = launch(stack, output, "counter", [
            sys.executable, str(ROOT / "run.py"), "--source", url,
            "--config", str(ROOT / "config.json"), "--out", str(stream),
        ])
        wait_until(lambda: any(e["event"] == "entry" for e in read_events(stream)[0]),
                   "an entry before disconnect", 35)
        finish(first)
        time.sleep(4)
        before, _ = read_events(stream)
        second = launch(stack, output, "publisher-reconnected", publish)
        wait_until(lambda: len(read_events(stream)[0]) > len(before), "events after reconnect", 40)
        if second.poll() is not None or run.poll() is not None:
            raise RuntimeError("Publisher or counter stopped unexpectedly")
        run.send_signal(signal.SIGINT)
        run.wait(timeout=12)
        if run.returncode:
            raise RuntimeError(f"Counter exited with {run.returncode}")

    problems, summary = check_output(stream)
    connections = (output / "mediamtx.txt").read_text().count("is reading from path")
    events, _ = read_events(stream)
    report = {
        "publisher": "FFmpeg file replay over localhost RTSP",
        "read_sessions": connections,
        "events_before_reconnect": len(before),
        "events_after_shutdown": len(events),
        "output": summary,
        "problems": problems,
        "metrics": json.loads((stream / "metrics.json").read_text()),
    }
    (output / "rtsp.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if problems or connections < 2:
        raise RuntimeError("RTSP recovery did not pass")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mediamtx", default="mediamtx")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--source", type=Path, default=ROOT / "data/record_20250620_190324.mp4")
    parser.add_argument("--out", type=Path, required=True)
    exercise_reconnect(parser.parse_args())
