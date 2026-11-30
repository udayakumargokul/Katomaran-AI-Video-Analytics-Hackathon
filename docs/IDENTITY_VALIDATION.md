# Visitor identity validation

## Recognition interval ablation

The committed deep CPU checkpoint matched 88 of 98 baseline events, emitted 108 events, and agreed with baseline visitor counts on 19 of 23 clips. The archived event records give the following comparison. The clip names below are the final six digits of the timestamps in the source filenames.

| Clip | Baseline events | Deep checkpoint emitted | Deep checkpoint matched | Recognition on every eligible detection matched |
|---|---:|---:|---:|---:|
| 184302 | 2 | 4 | 1 | 2 |
| 184807 | 18 | 22 | 13 | 18 |
| 185109 | 2 | 4 | 1 | 2 |
| 190828 | 4 | 4 | 3 | 4 |
| 191129 | 4 | 6 | 2 | 4 |
| 190727 | 4 | 4 | 4 | 4 |

At 0.25 s and 0.5 s, `184302` produced the same extra visit. The log for the 0.25 s run shows a new track at 40.83 s and a second identity registered against that track. The no-skipping run starts the same track at 40.83 s and matches it to the first identity at 40.91 s with cosine similarity 0.728. The trace and controlled runs support keeping gallery enrichment active through motion and track fragmentation. An exit at 40.75 s and an entry at 40.83 s split the visitor when selective recognition is enabled.

The 23 recovered JSONL files contain the same 98 face IDs, event types, and timestamps as the baseline exports when compared as multisets of event records. One entry box in `184907` differs by one pixel vertically. The unchanged evaluator passes 21 clips and flags `184605` and `185008` for zero events. Both versions produce zero events on those two clips.

## Review against the footage

The review covered paired entry and exit crops from all five former mismatches and the mirror regression clip. Crop comparisons are limited when a face is partly covered or small. They also cannot detect a switch between the two logged endpoints.

- In `190828`, frame review from 45.14 s to 52.01 s shows a continuous path for the person wearing a dark top and light trousers. Face ID 1 ends at 47.54 s and face ID 2 begins at 47.94 s, while the person is covering part of their face. The trace shows a new track with similarity 0.313 against the existing gallery, below the configured 0.4 threshold. Both baseline and recovered outputs contain the split.
- In `190727`, the second visitor generated a single-sighting visit at 39.07 s. The two event crops for that visitor come from the same frame. The exact event records match the baseline. Maintaining the second detector pass protects that case.
- The recovered output and baseline have identical per-ID event associations on the other reviewed clips. A labeled, frame-by-frame audit of crossings, occlusions, re-entry, and false negatives is still needed to quantify real-world identity accuracy.

The official 0.25 s comparison sorts timestamps by event type and pairs them without considering IDs or spatial overlap. Use the event record comparison alongside the official score.

## Component checks

- The original and current quality functions are identical. The geometry precheck takes the minimum of three terms from the original four-term quality score. If that minimum is below threshold, adding the remaining sharpness term cannot make the score pass.
- Reflecting the resized image before applying padding preserves the same coordinate and landmark transform. With seeded 8-bit inputs, horizontal resize/flip order produced a one-level pixel difference at about 0.0024% of channels at 2688×1536 and exact equality at 3840×2160. The resize paths can round differently at some resolutions.
- The tracker agreed with the original on track IDs and times in a synthetic disappearance-and-return comparison. The visit state machine is unchanged. An isolated motion-projection fallback produced the same two identities on `190828` and was discarded.
- The contiguous gallery preserves registration embeddings and the matching threshold. The two implementations differ in gallery eviction. The baseline computes an eviction but fails to write the shortened list back. The migrated gallery really retains the registration embedding and seven recent views. A synthetic test with 12 orthogonal embeddings verified that an early secondary view could match in the baseline and be evicted by the migrated version. This bounds storage per identity and remains a possible source of different re-entry decisions.

## Fresh one-variable ablation

Five clips were evaluated with the final settings, changing only `selective_recognition` from false to true, using its default 1.0 s interval. This independently reproduced all five regressions. Every run passed the structural output check even when its visits changed. [Raw ablation scorecards and events](../benchmarks/final/selective-recognition-ablation.json)

| Clip | Final matches | Selective matches | Event changes with selective recognition |
|---|---:|---:|---|
| 184302 | 2/2 | 1/2 | ID 1 ends at 40.75 s and ID 2 begins at 40.83 s. The final exit belongs to ID 2. |
| 184807 | 18/18 | 13/18 | ID 6 closes at 47.14 s and reopens at 49.61 s. An additional ID opens at 48.58 s and closes at 49.53 s. Later enrollment shifts from ID 9 to 10. |
| 185109 | 2/2 | 1/2 | ID 1 ends at 38.75 s and ID 2 begins at 38.91 s. The final exit belongs to ID 2. |
| 190828 | 4/4 | 3/4 | Entry times stay identical. One exit shifts from 47.54 s to 48.90 s, and both exit IDs differ from their corresponding baseline positions. |
| 191129 | 4/4 | 2/4 | ID 1 ends at 3.52 s and ID 3 begins at 3.68 s. The final exit belongs to ID 3. |

## Deferred enrollment decision

Deferred new-ID enrollment was rejected for production. The validated configuration omits `experimental_deferred_enrollment`, which defaults to false. The experiment required a second compatible observation before enrolling an unmatched visitor when the gallery already contained an ID. It used the existing embeddings and thresholds.

On the same 1,800-frame, one-person webcam recording, both the original and validated builds enrolled a second ID at 29.29 s during recovery from hand occlusion. They recognized the original ID again at 29.39 s. Deferred enrollment prevented the false ID and its entry/exit pair, reducing seven pairs to six. The exit caused by the occlusion itself remained.

In a separate controlled clip, a distinct newcomer with only one quality-eligible observation at 4.00 s was counted by both comparison builds and missed entirely by deferred enrollment. A two-observation control confirmed the newcomer at 4.10 s and retained the 4.00 s entry. This missed visitor ended the experiment before full-dataset evaluation. The verified 98/98 result applies to the validated configuration. Physical two-person substitution and crossing were untested.
