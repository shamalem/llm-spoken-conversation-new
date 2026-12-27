# OLMo Base matched reruns

These results replace the original Base rows for C2-P1 and C3-P1. Historical tables remain available. All 100 calls used the same 50 target IDs, checkpoint, seed derivation, NF4 precision and single-line transcript stopping. [C2](../workshop-base-c2-v2/README.md) used a single writer and an L4. [C3](../../generation/base_v2/c3.py) used separate persona views with the same model on an A40. Both reruns preserved all raw attempts. Replaying saved responses reproduced each conversation, including all 1,891 C3 attempts. The original adapter and raw traces were unavailable.

| P1 | Base words per turn | Instruct | Base minus Instruct (95% paired interval) | Shorter calls | Standalone feedback in Base |
|---|---:|---:|---:|---:|---:|
| C2 | 15.09 | 23.55 | −8.47 [−11.31, −5.99] | 43/50 | 19/1,787 (1.06%) |
| C3 | 13.75 | 41.27 | −27.52 [−31.63, −23.39] | 50/50 | 16/1,841 (0.87%) |

The C3 minus C2 difference within Base was −1.34 words [−4.07, +1.45]. Turns were shorter with Base under both architectures. This comparison changes the model and input format together, so it cannot isolate training effects. C3 had zero token-cap hits, three flagged turns and 146 exact repeats. Forty-two calls reached the 40-turn limit. The measured length change does not establish better conversational quality.

[Common segmentation](../workshop-paired-statistics/COMMON_SEGMENTATION_REPORT.md) produced 3,402 [C2](../base-c2-tags.csv) and 3,432 [C3](../base-c3-tags.csv) tagged units. Mean dialogue-act divergence from the fixed human reference increased by 0.024 [−0.008, +0.059] for C2 and 0.051 [+0.017, +0.091] for C3 compared with Instruct. The [length-matched alignment](alignment/summary.csv) difference from human calls was +0.037 for C2 (48 pairs) and +0.066 for C3 (49 pairs). Repetitions may inflate similarity.

[Per-call bootstrap comparisons](comparisons.csv) use 10,000 resamples of matched IDs. [Lexical rates](backchannel_positions_summary.csv) pool turns. [Screening checks](paired.csv) and [C3 replay counts](replay.csv) retain the original calls. No A5 production data enter these results.
