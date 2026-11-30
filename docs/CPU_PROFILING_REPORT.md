# CPU profiling

The reference is `record_20250620_190324.mp4`, with 1,502 frames. The profiler wraps the production frame loop and times calls on their calling threads. CPU time for the full process includes worker threads. Nested stage timings and overlapping threads should not be added together. Profile outputs used a temporary filesystem. Compare evaluator scorecards separately from instrumented numbers.

## Runtime configuration

Sequential execution with six detector threads, a 1,000 μs detector spin window, and two recognizer threads with spinning disabled reached 59.12 FPS using 158.2 CPU-seconds. The migrated eight-thread configuration with default spinning reached 63.11 FPS using 227.8 CPU-seconds in the corresponding single-run profile. That is 31% less CPU time at a 6% throughput cost. The default retains a lower budget where CPU affinity or cgroup bandwidth is smaller. Positive `num_threads` overrides the automatic detector budget. ONNX Runtime exposes the spin window and exponential pause backoff as session settings. [ONNX Runtime thread management](https://onnxruntime.ai/docs/performance/tune-performance/threading.html)

| One instrumented pass | FPS | CPU-seconds | Host latency p95 |
|---|---:|---:|---:|
| 8 detector and 8 recognizer, legacy spinning | 63.11 | 227.8 | 108.9 ms |
| 8 detector and 8 recognizer, spinning disabled | 50.52 | 168.7 | 143.5 ms |
| 6 detector and 6 recognizer, spinning disabled | 51.09 | 145.4 | 142.3 ms |
| 4 detector and 4 recognizer, spinning disabled | 46.01 | 131.6 | 154.6 ms |
| 8 detector, 1,000 μs; 2 recognizer, sleeping | 59.15 | 201.8 | 124.9 ms |
| 6 detector, 1,000 μs; 2 recognizer, sleeping | 59.12 | 158.2 | 116.6 ms |

In the original eight-thread profile, import brought the count to 32 threads. The two ORT sessions added seven workers each, the PNG writer added one, and opening the file decoder added 16. The peak of 83 includes another 20 threads created during processing, including sampling, prefetch, and native runtime workers. The sample median was 22 threads accumulating at least 10 ms of CPU over the preceding 250 ms. This count measures activity over an interval and can exceed the 16 hardware threads. The six-thread profile peaked at 75 and recorded 222 involuntary context switches on the main thread by the last sample, versus 5,734 for legacy spinning.

Setting `OPENBLAS_NUM_THREADS=1` and `OPENCV_FFMPEG_THREADS=2` together reduced the process to 19 threads from 77 for the corresponding no-spin comparison. It also raised decoder mean time from roughly 2 ms to 3.91 ms per read and reduced FPS from 49.14 to 48.21. These environment overrides were excluded from the submitted configuration.

## Empty and occupied processing

The selected profile made 448 primary detector calls when no track or visit was open at the beginning of the frame, plus 442 mirror passes. With tracks or open visits it made 303 primary calls and 71 mirror passes. Mirror work raised calls per detection cycle to 1.99 during no-track periods versus 1.23 during tracked periods. This explains a real difference in work across scene types.

| Selected configuration, selected stages | Calls | Total wall | p50 | p95 |
|---|---:|---:|---:|---:|
| Frame reads including EOF | 1,503 | 3.200 s | 1.93 ms | 3.33 ms |
| Prefetch get including EOF | 1,503 | 0.079 s | 0.007 ms | 0.015 ms |
| Primary resize, no tracks | 448 | 1.826 s | 3.99 ms | 5.04 ms |
| Primary model, no tracks | 448 | 7.145 s | 15.62 ms | 18.25 ms |
| Mirror flip, no tracks | 442 | 0.050 s | 0.11 ms | 0.14 ms |
| Mirror model, no tracks | 442 | 6.607 s | 14.81 ms | 15.71 ms |
| Primary model, with tracks | 303 | 5.051 s | 15.83 ms | 22.32 ms |
| Alignment | 64 | 0.017 s | 0.25 ms | 0.34 ms |
| ArcFace | 46 | 0.380 s | 8.03 ms | 9.53 ms |
| Gallery match | 46 | 0.002 s | 0.052 ms | 0.065 ms |
| Complete synchronous event write | 6 | 0.004 s | 0.64 ms | 0.65 ms |
| Optional PNG writes on worker | 6 | 0.519 s | 84.75 ms | 92.47 ms |

The profiler JSON preserves the full table including blob preprocessing, postprocessing, frontal/quality work, SQLite, JSONL, JPEG, visitor lifecycle, and per-sample resident memory. The selected trace has 46 ArcFace calls, confirming that enrichment remains active. [Thread sweep](../benchmarks/final/CPU_THREAD_SWEEP.csv) · [Selected profile](../benchmarks/final/profile-6-spin1000-rec2-sleep.json)

Reproduce the selected runtime profile with a new output directory.

```bash
python scripts/profile_pipeline.py --source data/record_20250620_190324.mp4 --out out_profile
```
