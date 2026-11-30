import json
import subprocess
import sys
from pathlib import Path
import pytest

HERE = Path(__file__).resolve().parents[1]


def test_record_190324_regression(tmp_path):
    baseline_path = HERE / "benchmarks/baseline/record_20250620_190324.json"
    if not baseline_path.exists():
        pytest.skip("Baseline scorecard not yet generated")

    cmd = [
        sys.executable,
        str(HERE / "eval.py"),
        "--source", str(HERE / "data/record_20250620_190324.mp4"),
        "--config", str(HERE / "config.json"),
        "--out", str(tmp_path),
        "--baseline", str(baseline_path),
    ]
    res = subprocess.run(cmd, cwd=str(HERE), capture_output=True, text=True)
    assert res.returncode == 0, f"eval.py failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    scorecard = json.loads((tmp_path / "scorecard.json").read_text())
    assert scorecard["output_check"]["passed"] is True
    # Verify speedup >= 2.0x
    assert scorecard["baseline"]["speedup"] >= 2.0
    # Verify 100% of baseline events matched
    assert scorecard["baseline"]["events_matching"] == scorecard["baseline"]["events_in_baseline"]


def test_record_190727_mirror_regression(tmp_path):
    """Regression test ensuring mirror fallback detects fleeting side-turned faces."""
    baseline_path = HERE / "benchmarks/baseline/record_20250620_190727.json"
    if not baseline_path.exists():
        pytest.skip("Baseline scorecard not yet generated")

    out_dir = tmp_path / "out_190727"
    cmd = [
        sys.executable,
        str(HERE / "eval.py"),
        "--source", str(HERE / "data/record_20250620_190727.mp4"),
        "--config", str(HERE / "config.json"),
        "--out", str(out_dir),
        "--baseline", str(baseline_path),
    ]
    res = subprocess.run(cmd, cwd=str(HERE), capture_output=True, text=True)
    assert res.returncode == 0, f"eval.py failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    scorecard = json.loads((out_dir / "scorecard.json").read_text())
    assert scorecard["output_check"]["passed"] is True
    # Verify exactly 2 visitors and 4 events matched
    assert scorecard["output_check"]["visitors"] == 2
    assert scorecard["output_check"]["events"] == 4
    assert scorecard["baseline"]["events_matching"] == 4


def test_record_184302_identity_preservation_regression(tmp_path):
    """Regression test ensuring continuous gallery enrichment prevents identity splitting during motion."""
    baseline_path = HERE / "benchmarks/baseline/record_20250620_184302.json"
    if not baseline_path.exists():
        pytest.skip("Baseline scorecard not yet generated")

    out_dir = tmp_path / "out_184302"
    cmd = [
        sys.executable,
        str(HERE / "eval.py"),
        "--source", str(HERE / "data/record_20250620_184302.mp4"),
        "--config", str(HERE / "config.json"),
        "--out", str(out_dir),
        "--baseline", str(baseline_path),
    ]
    res = subprocess.run(cmd, cwd=str(HERE), capture_output=True, text=True)
    assert res.returncode == 0, f"eval.py failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    scorecard = json.loads((out_dir / "scorecard.json").read_text())
    assert scorecard["output_check"]["passed"] is True
    # Verify exactly 1 visitor and 2 events matched (no split)
    assert scorecard["output_check"]["visitors"] == 1
    assert scorecard["output_check"]["events"] == 2
    assert scorecard["baseline"]["events_matching"] == 2

