> Historical proposal from the research checkout. For current scope and the six-intent schema, consult [the project decisions](decisions.md).

# When should a Marwari voice agent ask again?

**Draft for scope review · 15 December 2026 · Winter pilot through 6 January 2027**

## Decision to make before training

Two recognizers can disagree about the wording and agree on every detail needed by a tool. They can also differ by just one word and send the tool to the wrong market. At the same rate of automatic decisions, does agreement on the extracted values leave fewer mistakes than agreement on the transcript?

The proposed contribution is a paired test on real, explicitly Marwari-labeled audio with a separate market-query pilot. The experiment is useful even if a dictionary beats the small language model or both recognizers confidently make the same mistake.

| Evidence | What it can establish | Limit |
| --- | --- | --- |
| Public speech | Recovery of explicitly spoken concepts in image descriptions, by district where possible | These speakers were describing images. They did not request tool calls. |
| Your recordings | Whether the same decision rule catches incorrect market lookups for your speech | One speaker and one reviewer. No population estimate, independent human validation or judge calibration. |
| Next semester | Whether the effect survives new speakers, new phrasing and independent review | Collect these data after locking the protocol. |

## 1. Data audit

The [IISc and ARTPARK transcribed VAANI release](https://huggingface.co/datasets/ARTPARK-IISc/Vaani-transcription-part/blob/main/README.md) lists 9.03 hours across the Marwari splits. Its metadata lists 3,161 training, 851 validation and 767 test examples. The card reports transcription and language-name changes on 8 October 2026. Verify counts and decoded durations against the downloaded revision. The card is CC BY 4.0 and [access requires accepting the conditions](https://huggingface.co/datasets/ARTPARK-IISc/Vaani-transcription-part).

I matched the district headers to the audio and transcription rows in the [full VAANI card](https://huggingface.co/datasets/ARTPARK-IISc/Vaani/blob/main/README.md). Values below are reported hours, rounded by the publisher. The audio column includes the transcribed subset.

| District | Marwari audio | Marwari transcribed | Rajasthani transcribed, separate label |
| --- | ---: | ---: | ---: |
| Nagaur | 68.815 | 5.927 | 5.720 |
| Churu | 41.186 | 3.099 | 6.338 |
| Gaya | 0.022 | 0.004 | — |
| Bikaner | 10.133 | 0.000 | 0.000 |
| Barmer | 0.135 | 0.000 | 0.000 |
| Jaipur | 11.634 | 0.000 | 0.000 |
| Jaisalmer | 26.351 | 0.000 | 0.000 |
| **Sum of Marwari entries** | **158.276** | **9.030** | |

The total for Nagaur and Churu is 9.026 hours of transcribed Marwari. A district filter would silently mix other languages. A language filter alone still needs an audit. The [VAANI paper](https://arxiv.org/html/2603.28714v1) describes a speaker-asserted language field and local quality checks. These figures come from metadata. No gated recordings have been heard or verified here.

**Before training**

1. Pin the revision, select only the Marwari configuration and reconcile row counts, missing transcripts, duplicate audio, duration, district and split. Retain original spelling. Make an additional normalized field for scoring.
2. Audit 20 training clips per major district if available. Listen before reading the transcript. Record the source label separately from your assessment of Marwari, mixed speech, another variety or uncertain. Record transcription fidelity separately. Keep uncertain items visible in the audit. If many clips cannot be classified, narrow the claim to the source label.
3. The smaller release lists no speaker ID in its Marwari schema. The full one lists speakerID and referenceImage. Try a unique audio match after standardizing decoded samples. Verify the match rate and check speaker, audio and image overlap across partitions. Preserve official split results separately from any stricter subset. If identity remains unresolved, disclose it. District is a collection location, never a speaker ID.
4. Freeze eligibility, alias mappings, split IDs, normalization and a review rubric before inspecting held-out predictions. Keep Hindi mixing and alternative spellings visible. Do not translate references into Hindi. Re-label a blinded 20% after a delay to estimate self-consistency. This cannot measure agreement between reviewers.

**Other sources**

- [BoLI Marwari Translation](https://boli.unreal-tece.co.in/showcase/boli-marwari-translation) describes a 200-sentence preview with speech, script and IPA. Translation prompts and CC BY-NC-SA 4.0 make it a separate optional check. Exclude it from the default release.
- [IndicGenBench](https://github.com/google-research-datasets/indic-gen-bench) has distinct Marwari and Rajasthani entries. Use its Marwari text for an external tokenizer diagnostic only. The code used for Marathi in many models is mr.
- [Soda story recordings](https://huggingface.co/datasets/severo/speech-rj-hi/blob/main/README.md) are described as Rajasthani Hindi. [This VAANI derivative](https://huggingface.co/datasets/TigreGotico/tts_vc_Vaani_marwari_mwr_miro) is voice-converted. Neither supplies independent natural Marwari test speakers.

## 2. What to measure

### Public speech experiment

From training transcripts alone, pick 8–15 frequent concrete concepts with clear boundaries. A label means the speaker explicitly mentioned the concept. Do not infer a label from the image. Make a small table of accepted variants and counterexamples. Select concepts for frequency and clarity before seeing recognizer errors.

First, audit 40 randomly sampled validation clips. A proposed feasibility rule is at least 15 clips with a catalog mention and at least five incorrect primary extractions. These are planning cutoffs, not significance criteria. If the task has too few mentions or errors, keep word and character error rates as descriptive results. Do not manufacture commands or cherry-pick errors from test.

If feasible, manually label a fixed sample of about 160 test clips, balanced across the two main districts only if the splits allow. Sample without using predictions. Keep empty sets, report positives separately, and avoid counting repeated clips as independent speakers. Report the actual sampling scheme and number of unique speakers when known. The target is the set of mentioned concept IDs. A valid empty set means that nothing in the catalog was mentioned.

### Single-speaker mandi pilot

Use one read-only lookup with a fixed date, a small list of markets and crops, and a versioned demonstration price table. Show the snapshot date and units. Accept one canonical market ID and one crop ID. If a required field is missing or genuinely unresolved, ask for that field. Render a short, reviewed response from the lookup result. Never ask a generator for a price.

| Set | Proposed clips | Design |
| --- | ---: | --- |
| Development | 20 | 12 complete, 4 missing a field, 4 ambiguous. Try natural phrasing, corrections and code-switching. |
| Locked pilot | 80 | 60 complete, 10 missing a field, 10 ambiguous. Hold out phrasing families and combinations. |

Start with a scenario card displaying the desired values, speak naturally, then write what you actually said and the correct action before running ASR. Record ambiguity in the speech separately from uncertainty introduced by ASR. Include a few pairs differing in only one market or crop. Keep both members of each pair and all derivatives of each recording together. Save session IDs. The same voice recorded on another day is still one speaker.

## 3. Paired evaluation protocol

1. Freeze two recognizers. Choose the primary on development data, then keep its proposed answer fixed across all rejection rules. The second recognizer supplies evidence about reliability. Cache both transcripts for every clip.
2. Pass the human transcript, primary transcript and alternate transcript separately to the same deterministic extractor. Compare a normalized alias matcher with a prompted 4B model. A small catalog is a setting where a dictionary can legitimately win.
3. Compare accepting all valid primary outputs, random deferral, deferring on large normalized transcript edit distance, and deferring when canonical values disagree. For edit distance use the number of word edits divided by the longer transcript length, with a minimum denominator of one. No rule may see a human reference at inference.
4. For the main paired comparison, let the agreement rule automatically accept K of N cases. Give the distance rule exactly K decisions on the same eligible pool. Break ties with a predeclared seeded shuffle independent of labels. Freeze a separate deployment threshold on validation. Report its realized test coverage. Matching K in a retrospective comparison is different from deploying a threshold.
5. Exclude invalid proposals from execution under every rule and count them explicitly. A missing recording or failed decoding is a failure, never a successful clarification. For the market task score the decision tradeoff on complete queries. On incomplete or ambiguous ones, report false executions and whether the question asked for the right field. Report end-to-end counts over all requests as well.

**Primary result** is the difference in errors per 100 automatic decisions between the two rules at equal coverage. Lower is better. For the public task an error means a wrong concept set. For the pilot it means a wrong lookup argument. Keep the results separate.

- Coverage equals automatic decisions divided by eligible examples before deferral. Selective risk equals wrong automatic decisions divided by automatic decisions. With zero decisions, risk is undefined.
- Report exact counts, correct decisions per 100 requests, unnecessary questions and the number of cases where the recognizers agree and the value is still wrong. Split errors by correct on human text then wrong on ASR, wrong on both, recovered on ASR and correct on both.
- Report word and character error rates with a fixed normalization policy, concept precision and recall, and market and crop exact match. Devanagari output alone cannot establish Marwari fidelity.
- Where speaker IDs are verified, resample speakers with both systems' predictions paired to estimate uncertainty. With one speaker, report raw paired changes and scenario-level variability only. If there are very few errors, call the result inconclusive.
- Measure warm batch-one median and p95 latency from end of audio to decision, including the second recognizer. Separate ASR, extraction and lookup. Report cold start, hardware, peak memory and observed throughput separately. Do not report time to spoken audio until synthesis is implemented.

### Hand check before implementing the scorer

Suppose 100 fully specified requests give 80 automatic lookups under each policy. The transcript rule gets 12 lookups wrong and the value rule gets 8 wrong. These are illustrative numbers.

| Policy | Coverage | Wrong among executed | Correct per 100 requests | Deferred |
| --- | ---: | ---: | ---: | ---: |
| Transcript distance | 80% | 12 / 80 = 15% | 68 | 20 |
| Value agreement | 80% | 8 / 80 = 10% | 72 | 20 |

That would be 5 percentage points less risk and four fewer wrong lookups per 100 requests. Retain the paired decisions, since those totals alone cannot tell us whether the result is reliable. Also compare both rules on the subset of public clips with a real mention. Agreement on empty sets could otherwise dominate the score.

For each example i, let aᵢ equal one for automatic acceptance and zero for deferral. Let eᵢ equal one if the fixed primary proposal is wrong. For N examples both vectors have shape [N]. Coverage is sum(aᵢ) / N and selective risk is sum(aᵢ × eᵢ) / sum(aᵢ). For two rules, stack the acceptance masks into [2, N] and reuse the same error vector [N]. Keep separate records of invalid output and both decoders failing.

**Minimum audit record** — clip ID, source revision, split, district or session, source language label, listener assessment, transcript fidelity, human transcript, gold IDs, reason to ask, both ASR strings, both extracted ID sets, decision, error type and latency. Hide prediction columns during review.

## 4. Model decisions and stop rules

| Component | Starting point | What would change the choice |
| --- | --- | --- |
| Speech | [SraVaani 1.0](https://huggingface.co/ARTPARK-IISc/SraVaani-1.0) and [Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) | SraVaani requires access and custom code. Inspect and pin it on free hardware. Compare automatic and Hindi-prompted Whisper on development only. If only one engine runs, keep one-engine baselines and drop the two-engine claim. |
| Small model | [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) and [Gemma 3 4B IT](https://huggingface.co/google/gemma-3-4b-it) | Measure tokens per whitespace word, tokens per market or crop name, p95 prompt length, valid outputs and exact match on the same development set. Exclude template tokens from lexical counts. Choose on task quality, then latency and release constraints. |
| Large comparison | [Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B) or, if the environment is already validated, [Qwen3-Next-80B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct) | Test the same extraction prompt on human and ASR transcripts. Measure whether extra capacity helps when information is missing. The larger model has 80B total parameters despite activating roughly 3B. Skip it if the stack is unverified. |
| Audio-native extension | [Gemma 4 E4B IT](https://huggingface.co/google/gemma-4-E4B-it) | Use in semester two if transcript errors remove information recoverable from audio. The card lists audio input and 8B parameters including embeddings. |

The [SraVaani paper, Table 4](https://arxiv.org/html/2608.08235v1) reports 39.7% WER on 0.39 hours of Marwari. The authors report excluding their evaluation data during training. Check revision alignment before comparing. That result cannot predict market-query accuracy.

**Training is conditional.** If the frozen extractor fails on enough recoverable examples, derive provisional concept targets from training references with the locked alias list. Review a sample before use. Keep human evaluation independent of the automatic labeler. Train two small adapters on the same items and targets, one with reference text and one with actual ASR text. Match prompts, optimizer updates and supervised tokens. Score only target tokens in the loss. Track correct-to-wrong changes. This tests input robustness on public speech. Freeze the market parser for the separate pilot. Do not claim supervised tool training from these labels.

If a dictionary wins, publish it as the default. If both recognizers lose the same name, record the shared failure. If they disagree constantly, report the low coverage. If the larger model cannot help, stop scaling. Save preference training, new audio adapters and tokenizer changes for a measured failure that justifies them.

**If access slips**, start the private pilot and scorer immediately. If SraVaani access is delayed, a second option is [IndicConformer in Hindi mode](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual) if already accessible. Label its results as transfer. As a last resort compare two explicit Whisper decoding settings and call that a within-model sensitivity check. Neither fallback establishes dedicated Marwari support. If VAANI is unavailable, ship the single-speaker engineering pilot and postpone the public speech claims.

## 5. Winter execution and preservation

These are proposed spending ceilings, not runtime forecasts. At the stated rate, 40 hours costs $79.60, leaving $20.40 uncommitted.

| Dates | Deliverable | Maximum paid hours |
| --- | --- | ---: |
| 15–18 Dec | Confirm access, listen to training audio, record the first development scenarios, define labels and hand-score examples | 0 |
| 19–23 Dec | Free CPU or Colab runs, concept feasibility check, tokenizer comparison, two recognizers, deterministic scoring and smoke tests | 0 |
| 24–27 Dec | Cache missing transcripts and run frozen baselines, including downloads and exports | 6 |
| 28–31 Dec | Optional larger-model comparison and matched adapters only if warranted | 20 |
| 1–4 Jan | Locked evaluation, repeat runs and latency measurements | 10 |
| 5–6 Jan | Complete synchronization and restore checks, leave no dependency on the expiry date | 4 |

Every script must first run on CPU or a free GPU. Exercise malformed output, empty audio, missing fields, duplicate IDs, reload and miniature training. Compare against hand-scored examples. Pin the ROCm image and dependencies. The [vLLM GPU guide](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/) lists MI300 support and its [model list](https://docs.vllm.ai/en/stable/models/supported_models/) includes Qwen3. That does not validate a specific cloud image. On paid hardware the first fixed job either passes or exports logs and stops. Debug off the clock. Prefer cached ASR and ordinary batched inference when possible.

After every run, mirror all project-owned checkpoints, generated datasets and sanitized evaluation logs to both the Hub and GitHub using suitable large-file storage. Test quotas and a small two-way restore before the first paid run. Include checksums, model and dataset revisions, prompts, seeds, environment, costs and per-example predictions. Use reconstruction manifests for gated source material. Keep personal audio private unless cleared for public release. Verify files off-machine before destroying the instance. [AMD bills powered-off instances until destruction](https://www.amd.com/en/developer/resources/cloud-access/amd-developer-cloud.html).

## 6. Publication and placement

Existing work already studies [noise-robust slot filling](https://aclanthology.org/2024.findings-acl.379/), [audio tool-call evaluation](https://proceedings.mlr.press/v306/mao26b.html), [clarification decisions](https://cdn.amazon.science/ca/33/5d25245f4e34b3eadac7e983e083/deciding-whether-to-ask-clarifying-questions-in-large-scale-spoken-language-understanding.pdf) and [transfer involving Marwari and Rajasthani](https://aclanthology.org/2026.vardial-1.12/). A defensible contribution would quantify when agreement on specific values helps, where it fails across districts and what the second recognizer costs. No priority claim is assumed.

- **January** — Add independent reviewers and new speakers if available. Use the pilot's paired error counts and speaker variation to plan sample size. Prioritize a clean multi-speaker replication over another training objective.
- **February** — The [INTERSPEECH 2027 paper deadline](https://interspeech2027.org/calls/call_for_papers/) is 9 February. Submit only if the evidence supports the claim. Follow the [review and preprint policy](https://interspeech2027.org/for_authors/submission-policy/) for released artifacts.
- **March–May** — The [Show and Tell deadline](https://interspeech2027.org/calls/call_show_and_tell/) is 9 March. For the thesis, test new speakers, a held-out recognizer and matched seed runs. If the effect is weak, investigate why before expanding the model.

For interviews, build a replayable demo with a live microphone path. Show both transcripts, highlighted fields, the actual decision, a snapshot lookup or targeted question, and component latency. Include a case where both recognizers agree on the wrong value. Present one measured tradeoff with its denominator, hardware and data scope.
