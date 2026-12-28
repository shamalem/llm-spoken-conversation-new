# Common-segmentation results

The pinned DialogTag comparison uses 1,155 Switchboard calls and 2,700 generated conversations across the four instruct-model batches. Both corpora use cleaned speaker turns and the same sentence splitter in the common analysis. Native labels are retained as a sensitivity reference.

Native human units: 223,606. Common human units: 156,970. Coarse dialogue-act divergence between the two human references: 0.0039.

| Coarse act | Native human share | Common human share | Difference (percentage points) |
|---|---:|---:|---:|
| Statement | 46.04% | 42.59% | -3.46 |
| Opinion | 13.63% | 14.27% | +0.65 |
| Backchannel | 25.11% | 27.33% | +2.22 |
| YesNoQuestion | 3.22% | 3.85% | +0.63 |
| WhQuestion/OpenQuestion | 1.66% | 2.03% | +0.37 |
| Agreement | 2.91% | 4.27% | +1.36 |
| Answer | 1.23% | 0.74% | -0.49 |
| Directive | 0.51% | 0.51% | -0.01 |
| Repair/Hedge | 3.69% | 2.26% | -1.43 |
| Abandoned/Other | 1.99% | 2.15% | +0.16 |

## Architecture and prompting

For each of P0–P2, C1 has the lowest pooled divergence from human dialogue acts in all four batches under both segmentations. The size of the architecture effect varies by batch. Architecture explains more per-call variation than prompting for Vicuna and Qwen. Prompting explains more for OLMo and Gemma.

The mean per-call divergence uses a fixed human reference. Bootstrap intervals preserve the 50 matched target IDs. P0–P2 enter the factorial model. P3 remains a separate paired listener comparison.

| Model batch | Reference | Architecture share | Prompt share | Difference | 95% paired interval (percentage points) |
|---|---|---:|---:|---:|---:|
| olmo-qwen | native-pinned | 13.78% | 26.03% | -12.26 | [-18.80, -5.47] |
| olmo-qwen | common | 13.60% | 28.06% | -14.46 | [-21.15, -7.51] |
| vicuna-mistral | native-pinned | 9.14% | 1.55% | +7.59 | [+4.97, +10.95] |
| vicuna-mistral | common | 11.00% | 1.97% | +9.03 | [+6.13, +12.73] |
| qwen-gemma | native-pinned | 33.72% | 14.82% | +18.89 | [+11.48, +26.39] |
| qwen-gemma | common | 39.76% | 13.74% | +26.02 | [+18.67, +33.60] |
| gemma | native-pinned | 5.35% | 46.52% | -41.17 | [-48.61, -33.74] |
| gemma | common | 7.59% | 47.68% | -40.09 | [-47.65, -32.31] |

## Backchannel tags in whole turns

The tag-position table gives the percentage of coarse backchannel tags attached to lexical standalone turns, the opening unit of a longer turn, or other contexts. An opening tag is in the first sentence unit followed by another unit, or in a turn beginning with a lexical feedback phrase followed by additional words. Both corpora use identical segmentation. Other tags include later units and entire nonlexical turns requiring contextual judgment. A spot check of 20 such candidates across the four model batches and human calls found nonlexical acknowledgments, agreement and closing phrases, and clear tagger false positives. The lexical candidates remain descriptive, and the tagger may misclassify dialogue functions.

| Condition (50 matched calls) | Standalone share of tags | Opening share of tags | Other share of tags |
|---|---:|---:|---:|
| Switchboard | 65.69% | 19.79% | 14.52% |
| Vicuna C1-P1 | 0.00% | 98.44% | 1.56% |
| Qwen C1-P1 | 0.00% | 87.06% | 12.94% |
| OLMo C1-P1 | 0.19% | 81.16% | 18.66% |
| Gemma C1-P1 | 2.62% | 79.05% | 18.33% |

For C1-P1, the tagger's backchannel labels overwhelmingly occur at the start of longer turns. Human backchannel labels predominantly occur in standalone turns. This directly addresses the apparent discrepancy between tagged backchannels and standalone listener turns.

[Backchannel positions](tagged_backchannel_positions_summary.csv) · [Human distributions](human_segmentation_comparison.csv) · [All condition distributions](condition_segmentation_comparison.csv) · [Corrected error-bar figure](per_call_jsd_common.png)

Gemma C4 uses Gemma as A and OLMo as B with BF16 compute for OLMo and isolated GPU processes. C4 changes both speaker B and its runtime. The Base comparison is separate. The fixed-reference bootstrap is conditional on the observed reference, and the model comparisons are exploratory.
