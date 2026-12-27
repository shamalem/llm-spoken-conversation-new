# OLMo Base turn-length audit

This audit covers the original run. See the [December 24 C2-P1 rerun](../workshop-base-c2-v2/README.md) for the new transcript adapter and verified results. C3 is unchanged.

The two-agent Base setup produced shorter average turns in 39 of 50 paired C3 calls. The mean difference was −10.02 words per turn with a 95% paired interval of [−20.13, +2.16]. The data support a shift toward short turns in many calls, with considerable uncertainty about the mean. Both the checkpoint and the input format changed, so this experiment cannot identify a causal effect of chat training alone.

| P1 comparison | Base | Instruct | Base minus Instruct | 95% interval |
|---|---:|---:|---:|---:|
| C2 recorded | 175.33 | 23.55 | +151.78 | [+133.04, +170.04] |
| C2 after screening | 114.79 | 23.48 | +91.31 | [+73.08, +111.07] |
| C3 recorded | 31.25 | 41.27 | −10.02 | [−20.13, +2.16] |
| C3 after screening | 23.76 | 41.27 | −17.51 | [−23.81, −10.26] |

Each estimate averages call-level means after shared cleaning. The intervals use 10,000 paired resamples of 50 target IDs. The screening analysis is exploratory. It excludes turns with A/B or participant labels, at least 10% colons per word in turns of ten or more words, or at least 50% duplicate four-word windows in turns of 20 or more words. These rules can flag legitimate speech and miss malformed output. All 50 pairs remain in each screened comparison.

## What went wrong

- C2 hit the token budget 1,034 times across 48 calls. Of 1,742 saved turns, 224 contained line-leading A/B labels and 744 showed heavy repetition. The combined screen flagged 991 turns (56.9%). Even the two calls without cap hits averaged 93.41 words per turn.
- C3 recorded 1,921 multi-turn emissions across 50 calls. That counter covers generation attempts including retries. The combined screen flagged 115 of 1,875 saved turns (6.1%). Base C3 averaged 13.06 words in the 28 calls without token-cap hits. This selected subset has different composition from the full sample.
- The generation cleaner recognizes participant and chat role labels. Short A/B labels can pass through. Repeated fragments inside recorded turns and large differences in cap hits make C2 unreliable as a clean test of architecture. The original private trace files were unavailable. Saved records cannot establish which text was discarded or how erroneous history affected later replies.

[Run report](https://github.com/diyarh26/llm-spoken-conversation/blob/4eb8369/reports/olmo3-7b-base-run.md) · [Call audit](call_audit.csv) · [Condition totals](summary.csv) · [Paired estimates](paired.csv)

Reproduce with `python -m analysis.base_quality --base BASE_DIRECTORY --instruct INSTRUCT_DIRECTORY --out results/workshop-base-quality`. Each input contains C2-P1 and C3-P1 folders.
