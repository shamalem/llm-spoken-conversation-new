# Who is listening?

[Read the paper](paper.pdf) · [Edit the Typst source](paper.typ) · [Structure figure](structure.pdf) · [Base and listener figure](probes.pdf)

The study covers 2,900 generated calls on 50 target IDs. The original Vicuna batch is included once. Development pilots, earlier Base runs and human-study mock answers are excluded.

## Audit against the October 12 feedback

| Question | Evidence and interpretation |
|---|---|
| Does one architecture consistently rank first? | [54 cells](conditions.csv) and [36 contrasts](contrasts.csv). C1 has the lowest mean per-call and pooled divergence in each of the 12 main batch–prompt combinations. All 36 paired differences have positive pointwise lower bounds. |
| Is architecture more influential than prompting? | [Factorial models, intervals and error bars](../workshop-paired-statistics/COMMON_SEGMENTATION_REPORT.md). The ordering differs across batches. |
| Can tagger errors explain the ranking? | [Confusion matrix](confusion.csv) with human rows and predicted columns, [hand check](tagger_handcheck.txt). One statement became an opinion and seven opinions became statements. With both acts merged C1 still ranks first in all 12 pooled comparisons. C2 ranks last in four, C3 in three and C4 in five. |
| Are feedback counts comparable? | [Common segmentation](../workshop-paired-statistics/COMMON_SEGMENTATION_REPORT.md), [turn-level positions](conditions.csv) and [paired human gaps](listener_gaps.csv). Pooled rates weight turns. Gaps weight each of 50 calls equally and use 20,000 bootstrap resamples of matched IDs. The human references are 24.81% and 23.97% respectively. |
| Does alignment survive controls? | [Corrected alignment](../workshop-alignment/README.md). The first-15-word and length-matched checks yield 48 and 24 positive intervals out of 48. Retain as a sensitivity analysis. Use the [rerun alignment](../workshop-base-v2/alignment/summary.csv) for Base. |
| Do Base turns shorten? | [OLMo Base reruns](../workshop-base-v2/README.md). C2 and C3 shorten, with training and transcript format changing together. |
| What happens with listener permission? | P3 covers Qwen C1–C4 and Gemma C3–C4. [A5 production](../workshop-a5/production/README.md) independently tests an explicit action. Two of its 128 spoken feedback events were at most three words. |
| Is there exact overlap with human speech? | [Condition totals](overlap.csv) and [call counts](overlap_calls.csv). Long matches were rare. Removing matched topics preserves all 36 contrast directions. |
| Can readers distinguish calls? | [Private study procedure](../../docs/WORKSHOP_READING_STUDY.md). Forms and scoring were tested with synthetic answers. There are no participant results. |

The revised scope excludes commercial generation and Map Task. The manuscript is a venue-neutral draft. Authorship order and a submission venue have not been selected here.

## Reading the data

The model field names the batch. The second model in a batch name is the C4 partner. Gemma pairs with OLMo. Each cell contains 50 calls. P3 is exploratory. The columns mean_jsd and pooled_jsd weight calls and sentence units respectively. merged_jsd recomputes pooled base-2 Jensen–Shannon divergence after combining the statement and opinion probabilities on both sides. The common reference contains all 1,155 human calls. Tag positions use matched topics. The tagger has an other category to retain ambiguous cases.

The overlap screen walks every consecutive 8- and 12-token window within a cleaned turn. Tokens are lowercase ASCII letter or digit runs. Counts include overlapping windows and repeated occurrences. The example column tests the two excerpts selected for each ID. They are shown in P2 only. Outside_example excludes those strings, even if they occur elsewhere. The screen misses cross-turn copying and paraphrase. The main cells contain 24 matches among 2,731,144 12-token windows in 11 of 2,400 calls. No P2 12-token window matched its selected excerpts. For the screened contrasts, we exclude an ID across all four architectures within a batch and prompt if any of them had a 12-token match. Retained_mean_jsd in the cell table instead filters each cell individually.

## Rebuild

Run from the repository root with the analysis dependencies installed. The merged analysis and plots read numeric files already present in results. The optional Python typst package was tested at version 0.15.2.

```sh
python -m analysis.score_annotation --sheets annotation/filled --out results/workshop-paper
python -m analysis.workshop_summary
python -c "import typst; typst.compile('results/workshop-paper/paper.typ',output='results/workshop-paper/paper.pdf')"
python -m pytest -q
```

Regenerating the overlap data requires local Switchboard access, the four generation folders and the seeded examples. Use the Gemma extension folder including C4. The A5 checks require the private production root containing production and generation_raw, plus the two exported tag CSVs. Paths below describe this workspace.

```sh
python -m analysis.workshop_overlap vicuna-mistral=data/generated olmo-qwen=_private/workshop-backups/olmo3-7b-instruct qwen-gemma=_private/gemma-dialogue-8c49287/data/generated_workshop/qwen35-9b gemma=_private/gemma-dialogue-8c49287/extension/data/generated_workshop/gemma4-31b-it
python -m analysis.mixed_listener _private/mixed-512/_private results/workshop-a5/production --production
python -m analysis.a5_results _private/mixed-512/_private results/workshop-a5/production
```

The paper's prose and interpretation are manually authored. If the data change, review the text and fixed estimates alongside the regenerated tables before sharing.
