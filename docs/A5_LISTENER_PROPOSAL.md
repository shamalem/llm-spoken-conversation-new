# A5 listener experiment for discussion

No mixed-model generation has been authorized yet. The five-ID OLMo development pilots are [exploratory](../results/workshop-a5/dev.csv). Three prematurely started same-model production calls were stopped and set aside. They are excluded from the proposed experiment.

## Question

When a listener can acknowledge a partner without asking to speak, does the listener do so spontaneously? Does the partner continue?

## Proposed test

Use OLMo 3 7B Instruct as A and Qwen3.5-9B as B, matching C4-P1. Keep the private P1 personas, public transcript, two scripted greetings, NF4 precision and thinking off. Both speakers can use either role. Use small units of speech to give a listener a chance to react. One unit is one short spoken thought. Simulation steps represent text boundaries, without acoustic timing.

Compare two otherwise identical versions on the same IDs. In both, the speaker chooses whether to continue or yield. The listener independently decides what to do from the same history, before seeing the speaker's choice.

- Control permits silence or requesting the floor. Ordinary turns may be short.
- Treatment adds an optional brief acknowledgment without claiming the floor. The model supplies the words. No required frequency, vocabulary list or minimum number of acknowledgments.

If the speaker continues, a listener acknowledgment can precede that continuation. If the speaker yields, an acknowledgment leaves the floor open. A bid can claim a yielded floor. Log simultaneous bids, deferred bids and any forced handoffs. Keep identical rules in both versions for questions, endings, failed speech and limits. Exclude automatic question-response steps from listener opportunities. Avoid a mandatory minimum dialogue length in the main test. Report premature hangups.

## Outcomes

Use the same lexical standalone rule for humans and both variants. Report the per-call percentage of standalone turns and its paired treatment-minus-control difference with a 95% bootstrap interval over target IDs. Also report how often a listener chose acknowledgment per eligible opportunity, how often it became speech, and how often the prior speaker resumed the same contribution. Check opening phrases and mistaken acknowledgments separately. Report by listener model. A role swap is needed before attributing differences to model identity.

C4-P1 had 0 standalone turns and 417 feedback openers among 1,092 turns. The 50 matched human calls had 1,310 standalone turns among 5,281. C4 uses fixed alternation. Its comparison with A5 changes several things at once, so the within-A5 control is essential.

Start with five development IDs after confirmation. Review the logs together before any 50-call batches. The scripted floor check exercised all six combinations of continue/yield and silence/acknowledgment/bid. It cannot estimate how often either model will choose each option.
