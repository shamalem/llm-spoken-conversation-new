# Does an explicit listener option close the gap?

The agents used the option, but usually continued speaking after an acknowledgment. Of 128 spoken responses from that action, 118 (92.2%) opened a longer response with a feedback phrase. Only one matched the standalone lexicon. Even ignoring vocabulary, just two were three words or shorter. The median was 12 words.

## Matched calls

Each row pools turns across the same 50 topics. The lexical rule counts a turn once and requires the entire turn to consist of feedback forms for standalone status. It may miss other ways of showing attention.

| Condition | Turns | Standalone | Feedback opener |
|---|---:|---:|---:|
| Switchboard | 5,281 | 1,310 (24.81%) | 840 (15.91%) |
| A5-A control | 1,189 | 1 (0.08%) | 520 (43.73%) |
| A5-B explicit option | 1,364 | 2 (0.15%) | 664 (48.68%) |

## Matched differences

Each topic receives equal weight here, so the estimates differ from pooled turn percentages. Intervals use 20,000 bootstrap samples of the 50 paired IDs. Two-sided sign-flip tests use exact enumeration for up to 15 nonzero differences and 50,000 random draws otherwise. These exploratory p-values are unadjusted. With only three standalone turns, the result cannot establish equivalence.

| Per-call outcome | B minus A | 95% interval | p |
|---|---:|---:|---:|
| Standalone share, percentage points | +0.05 | −0.09 to +0.24 | .750 |
| Opener share, percentage points | +4.87 | +1.48 to +8.21 | .0064 |
| Backchannel tag share, percentage points | +0.22 | −0.47 to +0.87 | .531 |
| Dialogue-act Jensen–Shannon divergence | −0.0112 | −0.0250 to +0.0026 | .122 |

Using the [common sentence splitter and DialogTag](../../workshop-paired-statistics/COMMON_SEGMENTATION_REPORT.md), A had 66 backchannel tags among 4,079 units (1 standalone, 47 openers, 18 other). B had 83 among 4,073 (2 standalone, 53 openers, 28 other). A lexical opener need not receive a backchannel tag. Divergence uses the fixed pooled reference of 1,155 human calls.

## Decisions in B

| Listener | Eligible decisions | Chose feedback | Spoke | Prior speaker resumed same floor |
|---|---:|---:|---:|---:|
| OLMo | 543 | 48 | 47 | 10 |
| Qwen | 708 | 85 | 81 | 66 |

The option produced speech in 38 of 50 calls. Forced waits after questions are excluded from eligible decisions. Resumption requires the same speaker and floor immediately before and after the feedback event. The event counts measure the controller's behavior. They cannot establish the communicative function of each response.

## Design and limitations

OLMo 3 7B Instruct always played the first role and Qwen3.5-9B the second. Both used NF4 and P1. Both could end the call without a minimum length. A question mark reserved a response opportunity. B added a brief feedback action without enforcing a word limit. Its action menu and response validation also differed. Fixed roles prevent attributing differences between listeners to model identity alone.

We excluded scripted greetings and development pilots. We kept short calls and safety stops. A ended with 39 hangups and 11 idle stops. B had 41 hangups, eight idle stops and one step limit. The 512-token generation ceiling was reached on 24 A and 27 B attempts.

[Call audit](calls.csv) · [Decisions](listener.csv) · [Feedback events](signals.csv) · [Turn positions](positions.csv) · [A tags](tags-A.csv) · [B tags](tags-B.csv) · [Paired estimates](paired.csv)
