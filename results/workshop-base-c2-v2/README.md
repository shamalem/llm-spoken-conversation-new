# OLMo 3 7B Base C2-P1 rerun

On December 24, 2026, the Base model produced shorter turns than OLMo Instruct in 43 of 50 matched calls. The average difference was −8.47 words per turn (95% paired bootstrap interval −11.31 to −5.99). This comparison supports Lotem's prediction about shorter turns under plain transcript completion. It cannot isolate the contribution of instruction tuning because the input format and turn extraction also differ.

| Analysis | Paired calls | Base | Instruct | Base minus Instruct (95% interval) |
|---|---:|---:|---:|---:|
| Mean words per turn | 50 | 15.09 | 23.55 | −8.47 [−11.31, −5.99] |
| Exclude flagged turns | 50 | 14.53 | 23.48 | −8.95 [−11.51, −6.78] |
| Neither call hit the token cap | 48 | 14.79 | 22.75 | −7.97 [−9.68, −6.24] |
| Strip parenthesized line numbers | 50 | 15.07 | 23.55 | −8.48 [−11.33, −6.00] |
| Also retain each distinct utterance once per call | 50 | 15.61 | 23.58 | −7.96 [−10.83, −5.39] |

Each comparison averages call-level results after shared cleaning and removal of the scripted greetings. Intervals use 10,000 paired target-ID resamples. Sensitivity checks apply the same rules to each model. Exact repeats include valid acknowledgments. The [original screening rules](../workshop-base-quality/README.md) detect within-turn repetition, speaker labels and dense colons.

## What changed

The one-writer adapter uses the shared P1 personas, topic, instructions and turn countdown. It places the countdown before the transcript and ends the input with the next speaker's name and a colon. It uses no chat template. The new stopping rule ends a turn at a newline or recognized speaker marker, including short A/B labels. This can truncate a multiline contribution. Of 1,896 attempts, 1,890 contained a newline. The multi-turn emission counter cannot be compared directly with the old implementation because stopping can occur before a label appears.

The original adapter source and raw attempts were unavailable. The [original run](../workshop-base-quality/README.md) remains separate. It averaged 175.33 words per turn, with 1,034 token-cap hits in 48 calls and 991 flagged turns out of 1,742. The new run had four hits and three flagged turns, all in call 3676, with zero detected speaker labels in 1,787 saved turns. The change cannot be attributed to any single fix.

Forty calls reached the 40-generated-turn limit, seven ended with mutual closings and three with other closings. Calls 2283 and 3554 ended after two and three generated turns. All calls were retained. Base produced 151 exact repeated utterances versus two for Instruct. There were 109 near-duplicate retries and 66 cases where the original duplicate was retained. Call 3883 contained 31 numbered turns. Treat the length finding separately from judgments about dialogue quality.

## Reproduction and verification

Run `python -m generation.base_c2 --n 3` followed by `python -m generation.base_c2`. The first three target IDs were retained under identical settings. The checkpoint is `allenai/Olmo-3-1025-7B` at `a81bae42db3975be1671e27b9c9a56da1a9f980f`. NF4 with FP16 compute, seed 20261115, per-call seed derivation, temperature 0.8, top-p 0.95 and the 2–512 token budget were preserved. The rerun used an NVIDIA L4 and PyTorch 2.8.0+cu128. The original used RTX 3090/A40 and PyTorch 2.12.0+cu126. Both used Transformers 5.12.1, Accelerate 1.14.0 and bitsandbytes 0.46.1.

The downloaded archive passed SHA-256 verification. All 50 original IDs, seeds, personas and topics matched. Local replay used the saved responses for every attempt and reproduced the prompts, turn histories, counters and endings. Private files are under `_private/c2-l4/`. The original Base C3 and earlier aggregate tables remain unchanged.

[Run manifest](run_manifest.meta) · [Generator](../../generation/base_c2.py) · [Replay checks](../../analysis/replay_base_c2.py) · [Per-call replay](replay.csv) · [Audit](call_audit.csv) · [Summary](summary.csv) · [Paired estimates](paired.csv)
