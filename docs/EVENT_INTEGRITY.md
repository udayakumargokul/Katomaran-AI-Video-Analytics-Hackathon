# Event persistence and recovery

SQLite is the source of truth for committed events. Each writer runs with WAL and synchronous FULL on the validation host. The store encodes the crop, writes and syncs a temporary file in the target directory, then publishes it using an atomic rename and syncs the directory. A database write transaction reserves the crop filename. Recording the same ID, kind, and rounded timestamp again uses a new filename, protecting earlier crops.

The store commits the SQLite row after the final JPEG is available. It then appends and syncs the JSONL line and the audit log line. The outputs live in separate files. The process can be killed in the interval after the row commits and before either text line has been synced. An interruption before the database commit can leave an unreferenced crop or a staging file. The intact row is the recovery anchor after commit.

Opening the store regenerates the JSONL from committed rows when needed. It retains complete diagnostic lines in the audit log, removes excess event lines, and writes any missing committed lines. Repairs themselves are synced and published using atomic file replacement. If the OS kills the process between repairs, reopening a second time completes the remaining work. Use one running writer per output directory. Based on the Linux filesystem behavior exercised here, committed events always reference a complete JPEG if the kill occurs during publication of a new event.

On SIGINT and SIGTERM, the processing loop closes open visits using each visitor's last observed bounding box and crop. During RTSP network loss there is no new camera evidence. The visit remains open until a later frame supplies a time past the grace interval or the operator shuts down.

## Failure injection

The focused publication test sends SIGKILL to a child process and inspects the files before constructing another store. Each case checks SQLite integrity. Two subsequent opens preserve the row count and crop bytes and produce byte-identical JSONL and audit logs after repair.

| Kill point | Immediate SQLite events | Immediate face crop | Immediate JSONL / audit event |
|---|---:|---|---|
| Before the crop rename | 0 | Staging file possible | Both absent |
| After rename, before the database commit | 0 | Published, unreferenced JPEG | Both absent |
| After commit, during JSONL append | 1 | Complete | Partial JSONL / absent |
| After JSONL sync, before audit append | 1 | Complete | Complete / absent |
| During audit append | 1 | Complete | Complete / partial audit |
| After event publication returns | 1 | Complete | Both complete |

On recovery the first two cases yield zero event lines and the last four yield one in each text file. A pre-commit JPEG may remain unreferenced. These observations cover abrupt process termination on the validation host.

Restarting `run.py` on a video from the beginning preserves identities already enrolled in that output directory and starts a new pass over the video. It can emit additional visits for frames processed on both passes. Log repair is idempotent for each committed row. Resuming a partially processed video from an exact persisted tracker checkpoint would require a separate recovery design.

The unchanged evaluator's `--kill-after 5` run reported PASS after killing the reference clip just after a database write and then replaying into the same directory. Direct inspection found eight events, compared with six in a clean run. Face IDs 1 and 2 each had a repeated entry at their original timestamp. The replay produced a separate complete crop for each created event, and the mirrored logs agree with SQLite. The official check explicitly allows entry repetition for a visit open at the kill. This result passes the evaluator's crash test. [Kill scorecard](../benchmarks/final/reference/kill-after-5.json)


A separate reference-clip reproduction found one committed entry immediately after SIGKILL (ID 1 at 8.31 s). Opening the store twice left that row and its crop path intact. Replaying the file into the same directory then produced seven rows for three identities. All six clean events matched by ID, type and timestamp. The extra row was another entry for ID 1 at 8.31 s. All seven rows agreed with JSONL and had distinct decodable crop files and matching audit lines. The difference from the earlier eight-row result follows from how far the first pass got before the kill.

The original brief requires complete event artifacts and resilience to unexpected termination. It specifies no persisted video position or automatic resume. The original evaluator checks the interrupted output before recovery, then starts the same video from the beginning; its output check explicitly permits a repeated entry for an ID open when killed. Duplicate suppression would discard evidence from an intentionally repeated pass. The tested behavior warrants no change to event persistence or playback. [Evaluator](../eval.py)
