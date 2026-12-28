# Does alignment survive length controls?

Keep the corrected figure as a sensitivity analysis. All 48 main comparisons show higher alignment than Switchboard with the first 15 words. Only 24 do when both adjacent and distant pairs must have similar lengths. The evidence for higher alignment across conditions is strongest for Vicuna.

| Batch | Full turns | First 15 words | Similar lengths | Mean gap with similar lengths |
|---|---:|---:|---:|---:|
| Vicuna | 12/12 | 12/12 | 12/12 | +0.0413 |
| Qwen | 12/12 | 12/12 | 5/12 | +0.0136 |
| OLMo Instruct | 12/12 | 12/12 | 4/12 | +0.0163 |
| Gemma | 12/12 | 12/12 | 3/12 | +0.0119 |

Counts cover C1–C4 crossed with P0–P2. Each count represents comparisons whose pointwise 95% interval lies above zero. The last column weights each condition equally. Intervals crossing zero leave the direction uncertain. Length matching also changes which pairs and calls qualify. There is no adjustment for multiple comparisons.

![Model minus human alignment by condition and length control](alignment.png)

Dots show mean paired differences. Bars show percentile intervals from 10,000 resamples of eligible target IDs within each comparison (seed 20261224). The dashed line indicates equality with Switchboard. For exploratory P3, one of four Qwen intervals and neither Gemma interval exclude zero after length matching. [Base generation artifacts](../workshop-base-quality/README.md) make its results unreliable.

## Calculation

Start with the same 50 target IDs per condition. Lowercase each turn, extract sequences of English letters and apostrophes, and average in-vocabulary Google News word2vec vectors. Skip pairs with missing or zero vectors. Compute mean adjacent cosine similarity minus mean distant cosine similarity within each call. Distant pairs are separated by 5, 7, 9 or more odd steps. The primary analysis requires different speakers in both sets. Each call needs at least one pair in each set.

Repeat after truncating each turn to its first 15 words, then separately on full turns where each has at least three words and the longer has at most twice as many as the shorter. Subtract the human corrected score for the same target ID, then average across eligible IDs (23–50). The alternative `odd_lag` rows implement Sham's original rule without explicit speaker filtering. All 126 historical summary rows from PR #10 and the OLMo analysis matched in sample size and within 0.00001 in corrected means.

[Condition estimates and intervals](summary.csv) · [Per-call scores and pair counts](per_call.csv) · [Analysis code](../../analysis/workshop_alignment.py)

Run from the project root with paths to the binary vectors and the five generation directories.

```
python -m analysis.workshop_alignment --vectors GoogleNews-vectors-negative300.bin --dataset Vicuna=data/generated --dataset Qwen=PATH_TO_QWEN --dataset OLMo=PATH_TO_OLMO_INSTRUCT --dataset Gemma=PATH_TO_GEMMA --dataset Base=PATH_TO_OLMO_BASE --out results/workshop-alignment
```
