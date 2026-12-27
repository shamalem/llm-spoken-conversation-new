# Standalone and turn-opening lexical feedback

Analyzed 2,800 generated Switchboard conversations and the 50 matched human calls. Every available condition contains the same 50 target IDs. C4 batches have different model checkpoints for the two speakers, as specified in their generation reports. Gemma C4 pairs Gemma with OLMo. The OLMo Base comparison contains C2-P1 and C3-P1 only.

## Method

Treat a turn as one cleaned contribution from a speaker. For generated calls, use `analysis.analyze.conversation_turns`, which drops scripted greetings and the existing analysis-only artifacts. For Switchboard, use the shared parser, merging consecutive rows from the same caller into turns. Use identical lexical rules on both sides based on the existing eight-form feedback vocabulary (`uh-huh`, `okay`/`ok`, `oh`, `yeah`, `right`, `mm-hmm`, `I see`, `sure`).

- **Standalone**: the full turn consists of one or more vocabulary phrases, with optional punctuation or a conjunction between phrases.
- **Turn opener**: a vocabulary phrase occurs at the beginning and additional lexical text follows.
- **Elsewhere**: a vocabulary phrase occurs in any other position.

Each turn is counted at most once. Report both the percentage of all analyzed turns and the percentage of vocabulary-containing turns in each category. The table includes lexical candidates, which can include literal uses, answers and other dialogue acts. Functional backchannel claims require contextual annotation. A question containing only a vocabulary phrase is included as a lexical standalone candidate. These position counts are independent of sentence-level dialogue-act tagging, which is being evaluated separately with the common sentence splitter.

## P1 comparison

Percentages use all analyzed turns as the denominator. The full CSV includes P0, P2 and exploratory P3 wherever available.

| Model batch | Architecture | Standalone | Turn opener |
|---|---|---:|---:|
| Switchboard | Human | 24.81% | 15.91% |
| Vicuna/Mistral | C1 | 0.00% | 32.03% |
| Vicuna/Mistral | C2 | 0.00% | 23.43% |
| Vicuna/Mistral | C3 | 0.00% | 13.12% |
| Vicuna/Mistral | C4 | 0.00% | 4.42% |
| OLMo/Qwen | C1 | 0.08% | 15.94% |
| OLMo/Qwen | C2 | 0.10% | 52.66% |
| OLMo/Qwen | C3 | 0.00% | 17.29% |
| OLMo/Qwen | C4 | 0.00% | 38.19% |
| Qwen/Gemma | C1 | 0.00% | 32.37% |
| Qwen/Gemma | C2 | 0.00% | 72.25% |
| Qwen/Gemma | C3 | 0.00% | 60.44% |
| Qwen/Gemma | C4 | 0.00% | 41.30% |
| Gemma | C1 | 0.65% | 18.66% |
| Gemma | C2 | 0.00% | 33.42% |
| Gemma | C3 | 0.00% | 29.12% |
| Gemma/OLMo | C4 | 0.00% | 30.66% |
| OLMo Base | C2 | 0.06% | 7.18% |
| OLMo Base | C3 | 0.21% | 3.20% |

Standalone feedback is scarce in all available P1 model conditions. Many instructed-model conditions use feedback phrases at the beginning of longer turns more often than humans. OLMo Base has severe generation-quality problems, which limit interpretation of its lexical rates.

## Reproduce

`python -m analysis.backchannel_positions --dataset LABEL=PATH --out-dir results/workshop-backchannels` accepts repeated `--dataset` arguments, one per model batch. The original data come from `data/generated`, the OLMo/Qwen batch from the verified private workshop backup, Qwen/Gemma from PR #10 (`31f583e`), and Gemma and OLMo Base from Aleen's branch (`4eb8369`). Only numeric results are saved.

- [All condition results](backchannel_positions_summary.csv)
- [Per-conversation counts](backchannel_positions_per_conversation.csv)
