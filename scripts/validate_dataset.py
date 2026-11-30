"""Run the unchanged evaluator in fresh directories and audit its raw events."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text())


def event_signature(event):
    return event["face_id"], event["event"], event["video_time_s"]


def compare_ids(baseline, actual):
    signatures = Counter(map(event_signature, baseline))
    if signatures != Counter(map(event_signature, actual)):
        return "Face ID, event type, or time differs"
    baseline_boxes = Counter((event_signature(e), tuple(e["bbox"])) for e in baseline)
    actual_boxes = Counter((event_signature(e), tuple(e["bbox"])) for e in actual)
    box_differences = sum((baseline_boxes - actual_boxes).values())
    if box_differences:
        return f"Exact face IDs and times, {box_differences} box differences"
    return "Exact face IDs, times, and boxes"


def run_evaluator(checkout, source, output, flag, baseline):
    command = [
        sys.executable, str(checkout / "eval.py"), "--source", str(source),
        "--config", str(checkout / "config.json"), "--out", str(output),
        flag, str(baseline),
    ]
    with output.with_suffix(".txt").open("x") as log:
        result = subprocess.run(command, cwd=checkout, stdout=log, stderr=subprocess.STDOUT)
    scorecard = output / "scorecard.json"
    if not scorecard.exists():
        result.check_returncode()
    card = read_json(scorecard)
    if result.returncode != int(not card["output_check"]["passed"]):
        raise RuntimeError(f"Evaluator exited with {result.returncode} for {source.name}")
    return card


def build_row(source, evaluated, baseline, actual, output):
    expected = baseline["events"]
    baseline_card = baseline["scorecard"]
    matched = evaluated["baseline"]["events_matching"]
    speed = evaluated["speed"]
    checks = evaluated["output_check"]
    log_crops = Counter(
        line.rsplit(" crop=", 1)[1]
        for line in (output / "events.log").read_text().splitlines()
        if " crop=" in line
    )
    zero_events = not expected and not actual and checks["problems"] == ["no events in events.jsonl"]
    return {
        "video_name": source.name,
        "duration_s": round(evaluated["video_frames"] / evaluated["video_fps"], 2),
        "input_frames": evaluated["video_frames"],
        "processed_frames": speed["frames_processed"],
        "baseline_fps": baseline_card["speed"]["fps"],
        "final_fps": speed["fps"],
        "speedup": evaluated["baseline"]["speedup"],
        "wall_s": speed["wall_s_end_to_end"],
        "cpu_s": evaluated["cpu"]["cpu_s"],
        "cpu_s_per_input_frame": round(evaluated["cpu"]["cpu_s"] / evaluated["video_frames"], 6),
        "peak_ram_mib": evaluated["memory_mb"]["peak"],
        "p50_latency_ms": evaluated["latency_ms"]["p50"],
        "p95_latency_ms": evaluated["latency_ms"]["p95"],
        "baseline_visitors": baseline_card["output_check"]["visitors"],
        "final_visitors": checks["visitors"],
        "matched_events": matched,
        "unmatched_baseline_events": len(expected) - matched,
        "unmatched_final_events": len(actual) - matched,
        "official_integrity": "PASS" if checks["passed"] else "FAIL",
        "baseline_and_final_empty": zero_events,
        "event_log_matches": log_crops == Counter(event["crop"] for event in actual),
        "identity_comparison": compare_ids(expected, actual),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, required=True, help="A new directory")
    parser.add_argument("--baseline-checkout", type=Path, help="Run fresh baseline measurements here")
    parser.add_argument("--baseline-cards", type=Path, default=ROOT / "benchmarks" / "baseline")
    args = parser.parse_args()
    sources = sorted(args.data.resolve().glob("*.mp4"))
    if not sources:
        parser.error("No MP4 inputs found")
    destination = args.out.resolve()
    destination.mkdir(parents=True)
    for name in ("baseline", "baseline-runs", "final"):
        (destination / name).mkdir()
    fingerprints = {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (ROOT / "config.json", ROOT / "eval.py", ROOT / "run.py",
                     *sorted((ROOT / "vcount").glob("*.py")), *sorted((ROOT / "models").glob("*.onnx")))
    }
    (destination / "sha256.json").write_text(json.dumps(fingerprints, indent=2) + "\n")
    for source in sources:
        baseline_file = destination / "baseline" / f"{source.stem}.json"
        if args.baseline_checkout:
            run_evaluator(args.baseline_checkout.resolve(), source,
                          destination / "baseline-runs" / source.stem, "--save-baseline", baseline_file)
        else:
            baseline_file.write_bytes((args.baseline_cards / baseline_file.name).read_bytes())
        output = destination / "final" / source.stem
        evaluated = run_evaluator(ROOT, source, output, "--baseline", baseline_file)
        actual = [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]
        row = build_row(source, evaluated, read_json(baseline_file), actual, output)
        csv_path = destination / "dataset.csv"
        first_row = not csv_path.exists()
        with csv_path.open("a", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(row), lineterminator="\n")
            if first_row:
                writer.writeheader()
            writer.writerow(row)
        print(f"{source.name} {row['final_fps']:.2f} FPS, "
              f"{row['matched_events']} events matched, official {row['official_integrity']}", flush=True)


if __name__ == "__main__":
    main()
