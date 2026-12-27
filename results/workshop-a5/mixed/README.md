# OLMo–Qwen A5 listener pilot

Five matched development IDs per condition, December 25, 2026. OLMo 3 7B Instruct played A and Qwen3.5-9B played B, both NF4 with thinking off. The two conditions used the same seeded greetings, P1 views and per-ID seeds. Scripted greetings are excluded. No minimum contributions or target duration applied. A question mark reserves a response opportunity. Either caller can close the call. Nine calls ended via hangup and B call 3657 reached three idle steps.

| Measure | A control | B explicit backchannel |
|---|---:|---:|
| Generated transcript turns | 124 | 180 |
| Standalone lexical feedback | 0 | 0 |
| Feedback openers | 51 | 86 |
| Listener decisions excluding forced waits | 129 | 175 |
| Backchannel choices | unavailable | 22 |
| Audible backchannel actions | 0 | 21 |
| Prior speaker continued on the same floor | 0 | 14 |
| Token-cap hits across speech attempts | 47/208 | 53/317 |
| Unspoken actions | 1 | 13 |

In B, OLMo chose feedback on 7/81 opportunities and Qwen on 15/94. One choice did not become speech. Of 21 audible actions, 18 started with “Yeah” and 18 exceeded eight words. Median length was 17 words. None matched the shared standalone lexical definition. Some short phrases outside the vocabulary may function as acknowledgments. Review speech in context before interpreting the result. The controller also checks ordinary speech for contradiction, but skips that check for backchannels, so an overly long acknowledgment can bypass the check.

These five pairs test feasibility. Model roles were fixed, the added action changes the option letters, and the dialogue trajectories diverged. The zero lexical rates do not imply that all listener behavior is absent. Investigate the frequent 64-token cap hits and distinguish failed speech from deliberate silence before scaling.

[Call results](calls.csv) · [Listener decisions](listener.csv) · [Audit code](../../../analysis/mixed_listener.py)

Run each variant with `python -m generation.a5 --device cuda:0 --ids 3325,3003,3595,4333,3657 --mixed A` or replace A with B. Private copies of all 10 records and 525 speech attempts are in `_private/mixed-dev/_private`. Recheck with `python -m analysis.mixed_listener _private/mixed-dev/_private results/workshop-a5/mixed`.
