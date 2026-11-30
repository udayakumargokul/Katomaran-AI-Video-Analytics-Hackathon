# RTSP validation

The final `config.json` was tested end to end on 27 November 2026. MediaMTX v1.9.3 listened on a loopback port. FFmpeg v4.4 published the supplied H.265 reference clip over RTSP/TCP. The normal `run.py` CLI enrolled one visitor before the publisher was stopped. The publisher was restarted after four seconds with the counter still running. MediaMTX recorded two reader sessions. The counter then shut down on SIGINT and saved one entry and one exit for the same ID. SQLite, the text logs, and both JPEG crops passed the unchanged output check.

The counter decoded 321 frames and processed 253 over 20.86 seconds, including the forced outage and reconnect. The latest-frame buffer drops frames if frames arrive faster than the consumer can use them. Host latency was 170.2 ms at p50 and 382.3 ms at p95 in this test. Catch-up decoding reported initial H.265 reference-picture warnings, followed by successful decoded frames and a valid event record. The run exercised actual RTSP transport with a prerecorded publisher. Physical-camera behavior, upstream buffering, and network latency remain unmeasured. [RTSP test report](../benchmarks/final/rtsp.json)

```bash
python scripts/test_live_rtsp_integration.py --mediamtx /path/to/mediamtx --ffmpeg /path/to/ffmpeg --out out_rtsp_test
```
