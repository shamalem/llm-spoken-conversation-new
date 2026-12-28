# Matched-conversation dialogue-act statistics

The common-segmentation analysis is complete for the 1,155 human conversations and all 2,700 generated conversations in the four instruct-model batches. See the [final common-segmentation report](COMMON_SEGMENTATION_REPORT.md), [corrected error-bar figure](per_call_jsd_common.png), and [backchannel tag positions](tagged_backchannel_positions_summary.csv). The historical results below provide the earlier native-reference comparison.

Each call's coarse Jensen–Shannon divergence is computed against the fixed pooled, automatically tagged human reference. All conditions contain 50 matched target IDs. Confidence intervals resample the same target IDs jointly across conditions (10,000 draws). P0–P2 enter the architecture-by-prompt factorial model, while P3 enters only the paired listener contrast. Model tests use target-ID-clustered standard errors. The unadjusted variance shares reproduce the balanced Type-II ANOVA sum-of-squares decomposition, with paired-bootstrap intervals on the difference between architecture and prompt shares.

| Model batch | Architecture share | Prompt share | Difference | 95% paired-bootstrap interval |
|---|---:|---:|---:|---:|
| Vicuna/Mistral | 9.14% | 1.55% | +7.59 percentage points | [+4.97, +10.95] |
| Qwen/Gemma | 33.72% | 14.82% | +18.89 percentage points | [+11.48, +26.39] |
| OLMo/Qwen | 13.15% | 28.11% | -14.96 percentage points | [-21.44, -8.32] |
| Gemma (fresh pinned native reference) | 5.93% | 49.46% | -43.54 percentage points | [-52.12, -34.86] |

The earlier architecture-versus-prompt conclusion generalizes to Qwen in this analysis, while the OLMo and Gemma results favor the prompt factor. These reference-specific results are conditional on fixed tagged human distributions. The human caches from previous runs disagree with fresh pinned-model native labels, so the final cross-model comparison uses a single freshly audited reference. A balanced factorial design is needed for comparing both variance shares. Gemma has three available architectures across P0–P2; C4 remains ungenerated. OLMo Base is outside this analysis.

The Vicuna and Qwen input tables are from Sham's PR #10 at `31f583e`. The OLMo input uses the verified local full-run `dialogtag_predictions.json` cache from December 15. The calculation is implemented in `analysis/paired_da_statistics.py`. Each model folder includes per-conversation distances, confidence intervals, variance shares, and target-ID-clustered model tests with and without log unit count adjustment.

The unified reference uses DialogTag 1.1.3 with the pinned local `distilbert-base-uncased` classifier, the same tokenizer and the same sentence splitter. The verified native stream contained 274,594 units (50,988 Gemma and 223,606 human). A separate stream added 27,466 sentence units from 200 Gemma/OLMo C4 calls. The common human stream contained 156,970 units. Its exact-text reuse covered 111,258 units and agreed with fresh inference on all 712 sampled positions and all 463 length-grouped unique inputs. The existing OLMo generated cache matched all 16,728 overlapping units and 1,024 newly sampled unique inputs. The Vicuna and Qwen generated units were freshly tagged, using exact-text predictions from the audited pinned-model streams where available. The complete prediction checkpoints were verified for coverage and database integrity. Historical human labels that disagreed with fresh inference were excluded from the unified analysis.

The final `native-pinned/` and `common/` folders use the same generated labels against the two human segmentations. The earlier folders and figure retain the historical reference-specific results.

[Preliminary error-bar figure](preliminary_native_error_bars.png)
