# Katomaran Visitor Counter results

The official evaluator is unchanged from the `baseline` tag. Validation used an AMD Ryzen 7 7840HS (eight physical cores, sixteen logical threads, approximately 14.4 GiB usable RAM) on Ubuntu 26.04 LTS with Python 3.14.4, ONNX Runtime CPU 1.31.1, OpenCV 4.14.0.94 and NumPy 2.3.5. Both models used the CPU execution provider. Runs were sequential and used fresh output directories.

## Reproduced reference comparison

`record_20250620_190324.mp4` contains 1,502 frames at 25.03 source FPS. Each row is the median of three runs, with the observed minimum and maximum in parentheses. Each run emitted six events for three identities and passed the evaluator's output check.

| Version | Processing FPS | End-to-end wall seconds | CPU-seconds | Peak RSS MiB | p50 host latency ms | p95 host latency ms |
|---|---:|---:|---:|---:|---:|---:|
| Baseline `2d3b6d7` | 16.38 (15.87–16.47) | 91.95 (91.48–95.06) | 571.3 (569.7–594.6) | 990 (989–990) | 3491.3 (3470.6–3524.7) | 3903.2 (3880.6–4404.0) |
| Stable `35152f3` | 41.31 (40.13–46.11) | 36.61 (32.83–37.72) | 372.7 (340.1–387.8) | 477 (473–478) | 152.6 (119.9–160.5) | 169.0 (168.9–206.4) |
| Deep `708f252` | 67.33 (64.30–67.94) | 22.65 (22.35–23.61) | 209.7 (207.9–217.3) | 492 (480–493) | 93.6 (93.5–99.5) | 101.4 (101.4–112.2) |
| Recognition restored, before thread tuning | 63.68 (62.79–64.76) | 23.86 (23.51–24.18) | 228.0 (224.3–231.1) | 484 (480–492) | 96.0 (94.2–97.3) | 109.6 (106.8–111.5) |
| Final submission configuration | 50.48 (50.35–58.12) | 30.05 (26.09–30.13) | 187.1 (163.8–187.1) | 493 (481–493) | 124.4 (108.0–124.9) | 140.9 (122.6–142.8) |

The earlier stable and deep revisions each used selective recognition. The reference clip alone passes under those settings. The deep checkpoint regressed on five other clips. See the independent review of archived and recovered event records. [Reference scorecards](benchmarks/final/reference/) · [Identity validation](docs/IDENTITY_VALIDATION.md)

The production-frame-loop profile compares the original migrated thread settings with the selected settings. The selected settings cut instrumented CPU time from 227.8 to 158.2 CPU-seconds and maintained 59.12 FPS. Keep these instrumented metrics separate from the official evaluator scores. [CPU profiling](docs/CPU_PROFILING_REPORT.md)

## Full-dataset validation of the submission

Before evaluation, all 136 then-published files in the demonstration workspace matched the submission manifest. Each of the 23 inputs was evaluated sequentially in a fresh output directory with the unchanged official evaluator and its corresponding archived original baseline. The final implementation processed 33,284 frames across 23 videos. All 98 baseline events matched exactly by face ID, event type and timestamp, and visitor counts agreed on 23/23 videos. The official evaluator passed 21 clips. Both implementations recorded zero visitors and zero events on `184605` and `185008`, which failed the nonempty-output check. No correctness regression was observed.

| Full-dataset metric | Original | Final | Change |
|---|---:|---:|---:|
| Total CPU time | 13,505.4 CPU-s | 3,916.4 CPU-s | 71.0% lower |
| Median per-video peak RSS | 1,009 MiB | 482 MiB | 52.2% lower |

Median paired speedup was **3.39×**. Median final throughput was **52.18 FPS** and median per-video p95 host latency was **130.8 ms**. Each final clip has one measurement. The three-run reference medians above retain their original measurement boundaries. The exact identity comparison preserves event multiplicity; the official evaluator separately matches timestamps by event type within 0.25 seconds. All 98 event boxes also reproduced the previous optimized output, including the one-pixel difference from the original baseline.

[Consolidated per-video CSV](benchmarks/release-validation/results.csv) · [Aggregate measurements](benchmarks/release-validation/summary.json)

## Earlier 23-clip measurement

All 33,284 input frames were processed, all 98 baseline events matched the official 0.25 s comparison, and all 23 visitor counts agreed. A second pass over the event records found exact face IDs, event types, and timestamps for all events. One entry box in `184907` shifted by one pixel. Every run's event log had one corresponding line for each JSONL event. Current performance figures come from the fresh runs. Per-clip speedups use the reproduced baseline reference result for `190324` and the saved baseline scorecards for the other 22 clips.

| Per-clip metric | Median | Range |
|---|---:|---:|
| Processing FPS | 53.93 | 40.41–59.37 |
| Speedup | 3.35× | 2.27–3.60× |
| CPU-seconds per input frame | 0.1154 | 0.1027–0.1483 |
| Peak RSS | 482 MiB | 453–837 MiB |
| Host latency p50 | 113.3 ms | 93.2–142.6 ms |
| Host latency p95 | 123.5 ms | 113.9–329.7 ms |

The unchanged evaluator passed 21 clips. It reports `no events in events.jsonl` on `184605` and `185008` in both versions. The output archives show zero visitors and events for those clips. No dataset score is an independent person-level accuracy estimate. A frame review confirmed that both versions split one continuously visible visitor into two identities in `190828`. [Per-video metrics](benchmarks/final/dataset.csv) · [Final raw scorecards](benchmarks/final/scorecards/) · [Final event export](benchmarks/final/events.json) · [Run fingerprints](benchmarks/final/sha256.json)

## Re-entry and recovery

An uninterrupted two-pass concat of the reference video processed all 3,004 frames, kept the same three IDs, and reported 12 events. Each ID had two entries and two exits. Six SIGKILL injection points were checked before reopening and after two recovery opens. A staged or orphan JPEG can precede a database commit; JSONL and the audit log can lag a committed row until restart repairs them. The official `--kill-after 5` run passed its integrity checks. Inspection found two repeated entry events during the evaluator's replay from the beginning, so the run contains eight events versus six in a clean pass. This limits exactly-once guarantees across replay. [Re-entry scorecard](benchmarks/final/reference/reentry.json) · [Kill scorecard](benchmarks/final/reference/kill-after-5.json) · [Persistence details](docs/EVENT_INTEGRITY.md)

At the dataset-validation checkpoint, all 20 then-existing tests passed. The host's globally installed ROS pytest plugin failed to import its own dependency during automatic discovery, so the suite was run with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`. [Test output](benchmarks/final/pytest.txt)

The loopback RTSP integration recovered after a forced publisher disconnect. MediaMTX observed two read sessions, and the final output had a complete entry and exit for one identity after SIGINT. [RTSP validation](docs/RTSP_VALIDATION.md)

## Dashboard

These single-run comparisons use the reference clip and the final detector/recognizer settings. The dashboard started fresh without a browser. The two preview runs captured JPEGs in memory and wrote them after processing. The preview-disabled comparison bypassed submissions in the test harness. Wall time was measured independently of the displayed FPS.

| Condition | Processing FPS | Observed wall time | CPU-seconds | Host p95 | Preview submission p95 |
|---|---:|---:|---:|---:|---:|
| Official headless reference, median of three | 50.48 | 30.05 s | 187.1 | 140.9 ms | — |
| Dashboard with preview submissions bypassed | 47.82 | 31.79 s | 187.6 | 150.7 ms | — |
| Dashboard with synchronous frame copy before enqueue | 40.01 | 38.06 s | 206.9 | 267.6 ms | 6.125 ms |
| Dashboard with resize wholly in the preview worker | 40.11 | 38.06 s | 213.7 | 311.9 ms | 0.038 ms |

Each dashboard run processed 1,502 frames and passed the output check with six events and three IDs. Moving resize work off the processing thread shortened the submission call substantially. The measured end-to-end wall time stayed effectively the same, and the final run had higher host tail latency. The latest benchmark produced 359 preview frames at about 9.6 preview FPS while processing the video at about 40 FPS. Its median rolling processing speed was 41.9 FPS without active tracks and 54.3 FPS with tracks.

The dashboard labels processing, source, session-average, and preview FPS separately. It labels system CPU utilization separately from dashboard RSS. The dashboard comparison measured server-side processing without a browser client. Subsequent local webcam checks verified frame delivery, changing MJPEG previews, stop, and device release. Browser-connected performance is outside the benchmark comparison. [Final dashboard measurements](benchmarks/final/dashboard-preview-final.json) · [Preview bypass measurements](benchmarks/final/dashboard-no-preview.json)


## Release interpretation

On the reference clip, the final median was 3.08× the original throughput. CPU time fell about 67.2% (approximately 384 CPU-seconds), peak RSS fell 50.2%, and p95 host latency fell 96.4%. All are same-host comparisons. Recognition on every quality-eligible detection and the mirror fallback are active. Interval-based recognition was rejected after event regressions. Adaptive detection skipping changed event agreement, and throttling the mirror fallback could miss a briefly visible visitor. The final pipeline keeps detection on every second frame and mirrors an empty primary result. In a controlled local occlusion test, deferred new-ID enrollment removed a false ID but missed a distinct newcomer visible for one eligible observation. It remains disabled. Returning under the same ID after a prolonged face occlusion can still create another visit. [Identity audit](docs/IDENTITY_VALIDATION.md)

The earlier dataset run preceded webcam routing and the disabled experimental enrollment branch. The full-dataset submission run above includes those changes with deferred enrollment disabled.


The final release audit ran full pytest discovery once in the development workspace: **40 passed, 0 failed, 0 skipped, 9 warnings** in 88.95 seconds. The nine warnings came from a legacy standalone stress script whose functions return diagnostic dictionaries; pytest does not assert their contents. The submission includes the 31 tests under `tests/`, including the assertion-based recovery checks. A fresh Python 3.14.4 environment installed the pinned requirements and passed its dependency check. In that environment the file CLI matched all six reference events, the RTSP reconnect smoke test passed, and the dashboard reported six entries and six exits from the supplied sample.
