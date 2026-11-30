# Katomaran Visitor Counter

Count unique visitors and record face-based entry and exit events from a video file or an RTSP stream. Detection uses the original YOLOv8n-face model, recognition uses the original ArcFace MobileFaceNet model, and inference runs through the ONNX Runtime CPU execution provider.

## Demonstration Video

[Watch the 3:05 demonstration on YouTube](https://youtu.be/Ry1yMoh-gw0) to see the dashboard count visitors and the official evaluator report six of six reference events matched.

## How counting works

1. The source yields a decoded frame and a timestamp. Files retain presentation times and frame order. RTSP continuously decodes into a latest-frame buffer. A webcam uses elapsed monotonic time.
2. YOLO runs on every second frame. If the primary pass finds no face, a second pass flips the already resized image. Boxes and five landmarks are mapped back to the original image. The tracker associates boxes by overlap.
3. A geometric check rejects faces that cannot pass the quality threshold. The remaining faces are aligned to a 112 × 112 template and checked for sharpness. ArcFace produces unit-length embeddings; the gallery compares these by cosine similarity and maintains a bounded set of views per ID.
4. A recognized sighting opens or updates a visit. A new eligible unmatched face is enrolled immediately. SQLite stores the face identity and event records. The optional dashboard reads session statistics and sends annotated JPEG previews from a separate worker.

Each model has a persistent CPU inference session. ONNX Runtime uses sequential graph execution with bounded intra-operation parallelism. Detector workers spin for up to 1,000 μs; recognizer spinning is disabled. Bounded prefetch, reuse of the resized image, and cached gallery arrays reduce buffering and repeated work. Event crops are published before committing their database rows.

## Setup

The validated host runs Ubuntu 26.04 LTS and Python 3.14.4. In a shell with no ROS or system Python overlay, create a virtual environment and install the pinned dependencies. The CPU build of ONNX Runtime is included in the requirements.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_models.py
```

Place the supplied recordings in `data/`. Keep the original model files in `models/`. The installed weights used in validation have these SHA-256 digests.

| Model | SHA-256 |
|---|---|
| `yolov8n-face.onnx` | `8978e3cf846390a3c00c95a2b5138498b24f9bb274b19f754e0be69f5ad25e1b` |
| `w600k_mbf.onnx` | `9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f` |

## Run

```bash
python run.py --source data/record_20250620_190324.mp4 --config config.json --out out/
python run.py --source rtsp://127.0.0.1:8554/live --config config.json --out out_live/
python dashboard.py --out sample_outputs --port 8080
```

Use a fresh output directory for each independent recording. Reusing a directory carries over the enrolled face embeddings and event history. Press Ctrl+C for a graceful stream shutdown. The optional dashboard serves session stats and a preview at `http://127.0.0.1:8080`.

For a local Ubuntu webcam, select **Webcam** in the dashboard, enter device index `0`, and click **Start Processing**. **Stop** releases the device. The equivalent CLI is `python run.py --source 0 --config config.json --out out_webcam/`. The dashboard server listens on all interfaces; run it on a trusted local machine.

The output directory contains `visitors.db`, `events.jsonl`, `events.log`, and JPEGs under `logs/entries/YYYY-MM-DD/` and `logs/exits/YYYY-MM-DD/`. See [sample_outputs](sample_outputs/) for an archived example with 12 events and six visitor IDs. Its included scorecard belongs to that earlier sample run. Use the final scorecards in RESULTS.md for the submission performance comparison. Stable face IDs refer to the gallery in that output directory.

## Evaluate

To score the reference clip against its packaged baseline, place the supplied clip in `data/` and run:

```bash
python eval.py --source data/record_20250620_190324.mp4 --config config.json --out out_reference --baseline benchmarks/final/reference/baseline-reference-events.json
```

For a fresh baseline measurement, use the supplied unmodified source (baseline revision `2d3b6d7` in the development repository) with the same model weights and interpreter. Run the unchanged evaluator at each revision. Pass `--baseline-checkout /path/to/baseline` to `scripts/validate_dataset.py` to collect fresh baseline measurements for all inputs.

```bash
# In the baseline checkout, use an absolute video path.
python eval.py --source /path/to/record_20250620_190324.mp4 --out out_baseline --save-baseline /tmp/katomaran-baseline.json

# In this checkout.
python eval.py --source data/record_20250620_190324.mp4 --config config.json --out out_evaluation --baseline /tmp/katomaran-baseline.json
python eval.py --source data/record_20250620_190324.mp4 --config config.json --out out_crash --kill-after 5
python scripts/validate_dataset.py --out out_dataset_validation
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/
```

[RESULTS.md](RESULTS.md) contains the scorecards and [the identity audit](docs/IDENTITY_VALIDATION.md) describes observed identity errors. Host latency starts after frame decode and includes time waiting for the pipeline. RTSP latency measurements exclude upstream camera and network delay.

## Performance

On the reference clip, the median of three runs rose from 16.38 to 50.48 FPS. CPU time fell from 571.3 to 187.1 CPU-seconds, peak RSS from 990 to 493 MiB, and p95 host latency from 3,903.2 to 140.9 ms.

The final implementation processed 33,284 frames across 23 videos. All 98 baseline events matched exactly by face ID, event type and timestamp, and visitor counts agreed on 23/23 videos. The official evaluator passed 21 clips. Both implementations recorded zero visitors and zero events on `184605` and `185008`, which failed the nonempty-output check. No correctness regression was observed. Median per-video speedup was 3.39×, median final throughput was 52.18 FPS, and median per-video p95 host latency was 130.8 ms. Total CPU time fell from 13,505.4 to 3,916.4 CPU-seconds (71.0%). Median per-video peak RSS fell from 1,009 to 482 MiB (52.2%). [Scorecards and methodology](RESULTS.md)

## Configuration and hardware

The submitted [config.json](config.json) uses automatic CPU budgeting. The detector uses up to six available physical cores and a bounded spin window. The recognizer uses up to two threads and sleeps between work items. Positive `num_threads` overrides the automatic detector budget. The four-frame queue retains file order, and detection runs on every second frame. Mirror inference follows an empty primary result. Appearance matching and gallery enrichment run on every quality-eligible detection.

```json
{
  "num_threads": 0,
  "max_auto_threads": 6,
  "ort_spin_duration_us": 1000,
  "recognizer_threads": 2,
  "recognizer_spin_duration_us": 0,
  "detection_frame_skip": 2,
  "det_input_size": 640,
  "det_conf": 0.5,
  "min_face_px": 32,
  "track_max_age_s": 1.0,
  "exit_grace_s": 2.0,
  "registration_min_quality": 0.5,
  "match_threshold": 0.4,
  "prefetch_queue_depth": 4,
  "adaptive_mirror": true,
  "selective_recognition": false,
  "models": {
    "detector": "models/yolov8n-face.onnx",
    "recognizer": "models/w600k_mbf.onnx"
  }
}
```

Validation machine. AMD Ryzen 7 7840HS with 8 cores, 16 logical CPUs, and approximately 14.4 GiB usable RAM. The machine has an integrated Radeon 780M and NVIDIA GeForce RTX 4060 Laptop GPU. Both models ran on the CPU.

The detector confidence and registration quality thresholds are both 0.5. Faces below 32 pixels are filtered out. Unmatched tracks expire after one second, and the visit grace period is two seconds. A track number is local to a sequence of detections; the gallery supplies the persistent visitor ID.

SQLite is the authoritative event record. Each crop is staged and synced before its row commits. The JSONL and text audit lines follow the commit. A kill between those writes can leave a committed row temporarily absent from one or both text files. Opening the same output directory repairs both files from SQLite. Use one writer per output directory. Restarting a video starts playback at frame zero and can repeat an entry for a previously open visit.

The unchanged visit rules expire an identified visit after more than two seconds without a sighting. A covered face can therefore generate another visit for someone who stayed in view. A single eligible observation can also enroll an extra ID. Deferred enrollment prevented one such split but missed a brief newcomer and remains disabled. Recognition intervals of 1.0, 0.5 and 0.25 seconds were rejected after event regressions. The measured 98/98 measures agreement with baseline events on the supplied recordings. It does not measure real-world recognition accuracy. [Identity validation](docs/IDENTITY_VALIDATION.md)

This project is a part of a hackathon run by [https://katomaran.com](https://katomaran.com)
