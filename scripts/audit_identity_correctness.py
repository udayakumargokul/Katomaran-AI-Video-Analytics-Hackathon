"""Compare recorded identity event signatures with baseline artifacts."""

import argparse
import json
from collections import Counter
from pathlib import Path

from validate_dataset import ROOT, compare_ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=ROOT / "benchmarks/baseline")
    parser.add_argument("--final", type=Path, help="Directory containing fresh per-video runs")
    args = parser.parse_args()
    compared = 0
    for baseline_file in sorted(args.baseline.glob("*.json")):
        source = baseline_file.stem
        output = args.final / source if args.final else ROOT / f"out_eval_{source}"
        event_file = output / "events.jsonl"
        if not event_file.exists():
            print(f"{source} missing {event_file}")
            continue
        baseline = json.loads(baseline_file.read_text())["events"]
        final = [json.loads(line) for line in event_file.read_text().splitlines()]
        entries = Counter(e["face_id"] for e in final if e["event"] == "entry")
        reentries = sum(count - 1 for count in entries.values())
        print(f"{source} | {compare_ids(baseline, final)} | {reentries} re-entry events")
        compared += 1
    print(f"Compared {compared} clips. Face IDs and timestamps do not establish ground-truth identity.")


if __name__ == "__main__":
    main()
