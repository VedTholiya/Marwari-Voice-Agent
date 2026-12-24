# VAANI Marwari audit · 21 December 2026

**Question.** Which recordings can support a claim about a Marwari voice agent? VAANI's image descriptions can test recovery of spoken concepts. The separate mandi pilot tests market and crop decisions. Keep each source label, the listener's language judgment and transcript fidelity in distinct fields.

## Sources and access

| Release pinned on Hugging Face | Publisher's Marwari metadata | Access observed on Ubuntu | Identity and duration |
| --- | --- | --- | --- |
| [Transcribed · 418f8f1](https://huggingface.co/datasets/ARTPARK-IISc/Vaani-transcription-part/blob/418f8f160c6effbb9fd15d3bf54c9d39508e81bc/README.md) | 4,779 rows across three splits, 9.03 h | Gated, authorized reads succeeded | Has `referenceImage`, lacks `speakerID` and duration. Partial decode below. |
| [Full · 1beac5f](https://huggingface.co/datasets/ARTPARK-IISc/Vaani/blob/1beac5fa6a7105d17a3da1995c649a9be0e50c2e/README.md) | 84,485 rows, train only, 158.276 h summed from rounded district values, including transcribed audio | Gated, first Marwari shard returned HTTP 403 `GatedRepo` | Schema lists `speakerID`, `duration` and `referenceImage`. Row checks pending access. |

Both cards list CC BY 4.0 and require accepting access conditions and sharing account information with the publisher. The Hub configuration is `Marwari` and the metadata entry is `audio/Marwari`. The separate Rajasthani label contributes 12.06 transcribed hours. Combining labels would change the target population. The publisher reports 5.927 transcribed Marwari hours in Nagaur, 3.099 in Churu and 0.004 in Gaya.

## Measured on the transcribed release

| Split | Card rows | Rows read | Nagaur | Churu | Gaya | Distinct image references |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 3,161 | 3,161 | 2,117 | 1,042 | 2 | 1,986 |
| Validation | 851 | 851 | 851 | 0 | 0 | 673 |
| Test | 767 | 767 | 219 | 548 | 0 | 628 |

- All 4,779 language strings equal `Marwari`. Listening review is pending. Training has 0/3,161 blank transcripts and 338/3,161 with a literal `[unintelligible]` or `[inaudible]` tag, ignoring case. Retain the original row and a quality flag for each. Restrict transcript inspection to training at this stage.
- Decoded the first 100/3,161 training rows (shard 0, row group 0). All 100 were Churu, mono, 16 kHz, 757.9 seconds in total. This checks the CPU decoder. Full-split durations and audio duplication remain unmeasured.
- The validation set gives no evidence about a threshold's performance in Churu, where 548/767 test rows originate. Keep the official splits intact. Freeze a threshold on validation, report realized coverage separately by district, and evaluate any Churu-specific design choices only on a separate training-derived development set. Never choose settings from test results.

## Overlap checks

- Exact audio basenames repeat zero times across splits. A renamed recording could still be a duplicate. Compare decoded audio before claiming independence.
- The agent project's filename rule returned candidate speaker IDs for 1,612/3,161 train, 442/851 validation and 441/767 test clips. It takes the sixth underscore-delimited field of an IISc VAANI basename when numeric. Its regex fallback added zero matches. The 238, 65 and 69 distinct candidates respectively had zero pairwise intersections. **2,284/4,779 rows remain unresolved**, and the meaning of the parsed field still needs verification. Assigning a unique placeholder per unknown clip could conceal a repeated speaker.
- Exact `referenceImage` strings overlap across train–validation (394 distinct), train–test (286) and validation–test (87). This affects 507/851 validation and 347/767 test rows relative to training. A shared prompt can produce similar concepts across speakers. Report seen and unseen image references separately alongside the official score. These counts describe strings, without comparing image pixels.
- Once full-release access is available, match standardized decoded audio to the full release. Count unique, missing and ambiguous matches. Compare candidates against the matched `speakerID` and audit speaker intersections. Leave unresolved identities visible.

## What the project parser does

On 21 December 2026, ran [parse_speaker_id](../src/data/vaani_clean.py) on the pinned transcribed release's audio paths, using only Parquet metadata and text. These are counts of clips for which the numeric parser returned a fallback. They do not count distinct people.

| Source label | Split | Rows | Fallback | Fallback after the project's transcript filter |
| --- | --- | ---: | ---: | ---: |
| Marwari | train | 3,161 | 1,549 | 1,380 of 2,823 |
| Marwari | validation | 851 | 409 | — |
| Marwari | test | 767 | 326 | — |
| Rajasthani | train | 5,209 | 4,798 | 4,072 of 4,420 |

The sixth underscore-delimited field is alphabetic in all fallback cases. It takes 102 distinct values among the 1,549 Marwari training clips. Repeated values suggest a grouping worth checking against the full release's speakerID field. Their meaning remains unverified. Avoid guessing identities or treating the next numeric field as a speaker.

[load_vaani_splits](../src/asr/train_whisper.py) reads the training partition from each chosen language and makes a new train/validation split. Its default passes strict_speaker_id=False. Two recordings from one person could receive unknown_Churu_3 and unknown_Churu_9, land in separate partitions and still give zero overlapping strings. This is a possible failure mode. The actual rate of repeated speakers is unknown.

The post-filter counts apply clean_vaani_transcript only, before duration filtering or model token limits. The project's default two-language run therefore has 5,452/7,243 unresolved rows at that stage. Keep dry-run metrics labeled as engineering checks. Verify the mapping on a permitted source before claiming unseen-speaker performance.
