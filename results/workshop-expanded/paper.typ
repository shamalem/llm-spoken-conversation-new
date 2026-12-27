#set document(title: "When “Yeah” Starts a Longer Turn", description: "Dialogue acts and listener feedback in simulated telephone calls")
#let ink=rgb("#132839")
#let accent=rgb("#00675f")
#let slate=rgb("#42596b")
#let rule=rgb("#b1c3cb")
#let sans=("DejaVu Sans","Arial")
#let tt(body,sz:9pt,col:slate,wt:"regular")=text(font:sans,weight:wt,size:sz,hyphenate:false,fill:col,body)
#set page(paper:"a4",margin:(x:19.2mm,top:21mm,bottom:20mm),header:context [
  #if counter(page).get().first()>1 [
    #tt[WHEN “YEAH” STARTS A LONGER TURN]#h(1fr)#tt[SIMULATED CONVERSATION]
    #v(-3pt)
    #line(length:100%,stroke:.5pt+rule)
  ]
], footer:context [
  #line(length:100%,stroke:.5pt+rule)
  #v(-3pt)
  #tt([Workshop manuscript],sz:8pt)#h(1fr)#tt(counter(page).display(),col:ink,wt:"bold")
])
#set text(font:"Libertinus Serif",size:11pt,fill:ink,lang:"en")
#set par(justify:true,leading:6.9pt,spacing:8pt)
#set block(spacing:7pt)
#set columns(gutter:17pt)
#set heading(numbering:none)
#show heading: it => block(above:12pt,below:7pt,sticky:true)[#set par(justify:false)
  #tt(it.body,sz:if it.level==1 {13.3pt} else {10pt},col:if it.level==1 {accent} else {ink},wt:"bold")]
#show link: set text(fill:accent)
#let cap(label,body)=block(above:4pt,below:8pt)[#set par(leading:4.6pt,justify:false)
  #set text(size:9.45pt,fill:slate)
  #text(weight:"bold",fill:ink,label) #body]
#let chart(file,n,caption)=block(width:100%,above:8pt,below:8pt)[
  #image("figures/"+file+".pdf",width:100%)
  #cap("Figure "+str(n)+".",caption)]
#let left-align=left
#let tab(cols,items,sz:9.6pt,pad:4pt,left:(0,))=block(width:100%,above:6pt,below:5pt)[
  #set text(size:sz)
  #set par(justify:false,leading:3.6pt)
  #table(columns:cols,align:(x,y)=>if x in left {left-align} else {right},
   inset:(x:4pt,y:pad),stroke:none,fill:(x,y)=>if y==0 {rgb("#dcece9")} else if calc.even(y){rgb("#f1f5f7")},
   ..items.map(x=>if type(x)==str {[#x]} else {x}))]
#let page-title(s)=block(sticky:true,above:0pt,below:10pt)[
#set par(justify:false)
#tt(s,sz:16pt,col:accent,wt:"bold")]
#let cit(id,body)=link(label(id),body)
#let paired(l,r)=grid(columns:(1fr,1fr),column-gutter:17pt,l,r)
#let lead(body)=text(weight:"bold",body)
#let callout(body)=block(fill:rgb("#eff6f5"),stroke:(left:2pt+accent),width:100%,inset:(x:11pt,y:9pt),body)

#align(center)[
  #text(size:25pt,weight:"bold")[When “Yeah” Starts a Longer Turn] \
  #v(2pt)
  #text(size:16.6pt)[Dialogue acts and listener feedback in simulated telephone calls]
  #v(6pt)
  #tt([Anonymous workshop draft],sz:9pt)
]
#v(5pt)
#block(inset:(x:14pt,y:9pt),fill:rgb("#eff5f5"))[
  #set text(size:10.65pt)
  *Abstract.* Models often say “yeah” and then keep talking. How much of human listener behavior does this capture? We tested four ways of generating telephone calls under three prompts in four model batches, with 50 matched Switchboard calls. Across 2,400 simulations, generating the whole call at once yielded the lowest mean dialogue-act divergence in all 12 batch-by-prompt comparisons. Removing the backchannel category reduced that count to six. Removing any other single category left all 12 intact. Yet the highest rate of standalone lexical feedback in any main condition was 5.04%, compared with 24.81% in matched human calls. Across 500 follow-up calls we varied listener instructions, tested plain transcript completion with a base model, and let two agents send feedback without taking the floor. The agents used that option to speak 128 times. The median response was 12 words, and only two contained three words or fewer. We show how to distinguish the choice to acknowledge, the words produced and who gets to continue speaking.
]
#v(3pt)
#columns(2)[
= 1   Introduction
Consider this exchange from a simulated telephone call about traffic. The second caller chose an action specifically intended for brief feedback.

#block(stroke:(left:1.3pt+rule),inset:(left:8pt,y:3pt))[
  #set text(size:10.4pt)
  #set par(justify:false,spacing:5pt)
  *OLMo*  “I mean, traffic is pretty much everywhere here. Hard to escape, honestly.”

  #text(fill:accent)[*Qwen*  “Yeah, that sounds like enough to make anyone want to avoid driving.”]

  *OLMo*  “Really makes me wish we had better public transportation.”
]
Qwen acknowledges the complaint, and OLMo keeps talking. But Qwen has also supplied an interpretation of the complaint in a twelve-word turn. Should a system get credit for producing a brief listener response here?

The answer depends on what we count. The controller recorded a feedback action. The transcript shows a turn that opens with a feedback expression. A whole-turn measure would count no standalone acknowledgment. All three observations are correct.

A _continuer_ can display attention while leaving space for a partner’s ongoing telling (#cit("scheg")[Schegloff, 1982]). The form, its place in the sequence and the next speaker all matter.

Consider how a researcher might use simulated conversations. A model that produces “yeah” in roughly the right places may look useful for training a dialogue system. If nearly every “yeah” leads into an opinion or question, the resulting data offer few examples of how to let a partner continue.

#colbreak()
A related problem arises when evaluating complete conversations. One writer can generate both sides of a call. Two agents can instead choose what to say from separate perspectives. A comparison of those systems changes several things at once. We include an intermediate case in which one writer produces only the next turn. This lets us ask how much of the difference already appears before the two roles receive separate views.

Our first finding concerns the scope of an apparent advantage. Whole-call generation consistently produces the least divergent *distribution of dialogue acts*. Whether architecture or prompting explains more variation depends on the model batch. Much of that ranking depends on a category that includes acknowledgments. Looking inside that category exposes a second result. The models often put feedback at the beginning of a longer contribution, where a human listener might leave it on its own.

We then ask whether the scarcity of short listener turns reflects long responses in general, or a lack of opportunities to acknowledge. Plain transcript completion with an OLMo base model shortens turns considerably. A separate experiment allows a listener to acknowledge without claiming the floor. Both interventions leave standalone feedback scarce. Together they show why a distributional score, a length statistic and a turn-taking trace answer different questions about the same conversation.
]

#pagebreak()
#page-title[2   From whole scripts to separate speakers]
#paired([
== What counts as a good simulation?
#cit("mayor")[Mayor et al. (2025)] found that simulated telephone calls differed from Switchboard in alignment, coordination markers, openings and closings. We retain the phone-call task and a Vicuna comparison. Within each prompt family we vary how the transcript is produced.

Information access matters. #cit("zhou")[Zhou et al. (2024)] found that social simulations can perform better when one model has access to all participants’ information. An ordinary caller lacks that access. In job interviews, #cit("baer")[De Baer et al. (2025)] found an advantage for two prompts under pairwise LLM judgments. Their evaluation concerns perceived authenticity. Ours measures a particular property of transcripts. The same system need not lead on both.
],[
== Why examine the listener?
#cit("maitra")[Maitra et al. (2025)] asked models to respond to human Switchboard contexts. They found differences in dialogue acts and difficulty predicting acknowledgments. In our design, generated turns become the context for subsequent turns. A missed opportunity to listen can change the rest of the call.

The expression itself is ambiguous. In Switchboard, the function of a short “yeah” depends in part on prosody (#cit("figueroa")[Figueroa et al., 2022]). Speech systems can learn from two simultaneous channels (#cit("nguyen")[Nguyen et al., 2023]) or explicitly model synchronous interaction (#cit("veluri")[Veluri et al., 2024]). Our text experiments observe words and speaker order. We can test who contributes next, but cannot hear timing, emphasis or overlap.
])
#chart("architectures",1)[Each box is a generation request. A and B are speaker roles. Numbers identify the model used for each role. C2 receives an updated transcript on each request. C3 and C4 reconstruct a first-person view for the current speaker. The illustration shows a possible alternating script for C1, where speaker order is generated.]
#paired([
== Targets and model batches
We sampled 50 call IDs spanning 48 distinct topics from the Switchboard Dialog Act Corpus (#cit("potts")[Potts], #cit("stolcke")[Stolcke et al., 2000]). We allocated IDs in proportion to topic frequency, rounded by largest remainder and sampled within topic with a fixed seed. Five separate development IDs were reserved for pilots. Each condition uses the same target IDs.

A batch is named for the model used in C1 through C3 and for speaker A in C4. The C4 pairs were Vicuna-13B with Mistral-7B, OLMo 3 7B with Qwen3.5-9B, Qwen3.5-9B with Gemma 4 31B, and Gemma 4 31B with OLMo 3 7B. Thus C4 changes partner identity as well as model diversity.
],[
== Where information changes
C1 produces a labeled script in one request. C2 uses the same model repeatedly to supply one designated speaker’s next turn. For the spoken-style prompts, both writers see both role descriptions. C3 and C4 give each speaker its own role description and the public conversation history. A speaker learns the partner’s stance only through what the partner says.

The C1 to C2 comparison is most informative when both see the same role cards. The task-only prompt gives C2 just the active speaker’s description. We treat these designs as concrete generation procedures and report their other differences explicitly. In particular, repeated prompting introduces a countdown and response validation that the single script never receives.
])

#pagebreak()
#page-title[3   What the experiment measures]
#paired([
== 3.1   Prompts and generation
*P0* asks two strangers to discuss the assigned topic and anticipates about 30 turns. *P1* adds a casual spoken register, a natural ending and role cards with an occupation, a stance and a personal detail. It explicitly allows a word or two. *P2* adds two real 12-turn examples to P1. These come from a pool of ten feedback-rich excerpts on topics disjoint from the targets. The same ID selects the same pair across architectures. P2 measures how readily models adapt to examples.

The main design contains $4 times 4 times 3 times 50 = 2,400$ calls. Three additional tests contribute 300 calls with explicit listener instructions (P3), 100 with OLMo Base and 100 with a flexible floor (A5). Each system produces one realization per ID and condition.

This gives 2,900 generated calls overall. The script has a 4,096-token budget. Turnwise systems alternate after two seeded greetings, see a turn countdown and may close before reaching 40 generated turns. The usual limit is 512 new tokens per turn. Vicuna C2 used 300. Temperature was 0.8 and nucleus probability 0.95. We retain early closings, truncations and repeated text in the primary analysis.
== 3.2   From rows to acts
A *turn* is one speaker contribution. We join consecutive nonempty Switchboard rows by the same caller and remove scripted greetings from generated calls when present. We parse labeled script lines for C1 and use recorded turns for C2 through C4. We check speaker-label errors separately.

Within each turn, both corpora use the same *unit* rule. We normalize whitespace and split after a period, question mark or exclamation mark when a space precedes an uppercase English letter or digit, allowing intervening opening quotes or parentheses. Thus “Yeah. I remember.” yields two units, while “Yeah, I remember.” yields one. Both are single turns.

We tag units independently using the same #cit("tagger")[DialogTag 1.1.3] classifier based on #cit("sanh")[DistilBERT]. We group predictions into ten classes, including statements, opinions and a broad feedback class. Appendix A gives the mapping and segmentation check.
],[
== 3.3   Two human comparisons
We use *1,155 human calls* (156,970 units) to estimate the reference distribution of acts. We use the *50 matched calls* for comparisons of turn length, feedback position and alignment. The larger pool stabilizes the reference. Matching keeps the set of discussion topics fixed.

For the act proportions $p_i$ of call $i$ and pooled human proportions $q$, let $m_i = 0.5 (p_i + q)$. We use base-2 Jensen-Shannon divergence (#cit("lin")[Lin, 1991]).
#block(above:6pt,below:6pt)[
  #set text(size:10.3pt)
  #align(center)[$ D_i = (op("KL")(p_i parallel m_i) + op("KL")(q parallel m_i)) / 2. $]
]
KL denotes Kullback-Leibler divergence. Identical distributions score zero. The primary estimate averages $D_i$ over calls so a long call receives the same weight as a short one. We also pool units within a condition before scoring. Neither measure preserves the sequence of acts.
== 3.4   Feedback in a turn
We count a *standalone* turn when its entire text consists of one or more target expressions, allowing variants, punctuation and a linking “and.” The eight forms are “uh-huh,” “okay,” “oh,” “yeah,” “right,” “mm-hmm,” “I see” and “sure.” An *opener* starts with one of these expressions and continues with other words. Other positions are recorded separately. The denominator is all turns.

For the classifier analysis, the denominator changes to all predicted feedback units, including acknowledgments and appreciations. We ask which occur in a standalone turn and which open a longer turn. This separates placement from the tagger’s functional prediction. We also count turns of at most three words irrespective of vocabulary. Lengths use whitespace-delimited words.
== 3.5   Paired comparisons
We resample the 50 target IDs jointly across conditions in 10,000 bootstrap draws, holding the reference fixed. We report pointwise percentile intervals and check the full set of 36 contrasts with simultaneous intervals clustered by topic. Within each batch, a linear model uses architecture, prompt and their interaction with sum contrasts and ID-clustered standard errors. We divide each factor’s sum of squares by the total sum of squares. P3, Base and A5 are analyzed separately.
])

#pagebreak()
#page-title[4   Writing one turn at a time changes the act distribution]
#paired([
== 4.1   A stable ranking
C1 had the lowest mean per-call divergence in every batch and prompt. The smallest increase over C1 was 0.014 for Gemma C2 under P1 (pointwise 95% interval 0.003 to 0.024). The largest was 0.160 for Qwen C2 under P2. All 36 paired differences had positive pointwise lower bounds.
],[
When we resampled topics and accounted for all 36 comparisons together, 35 intervals excluded zero. The exception was Gemma C2 under P1 (−0.003 to 0.031). C1 also ranked first after pooling units by condition. C2 had the *highest* mean per-call divergence in seven of 12 comparisons, despite using a single model.
])
#chart("divergence",2)[Mean Jensen-Shannon divergence from the pooled human reference. Lower is less divergent. Each mark averages 50 calls. Bars give pointwise 95% bootstrap intervals for individual means. Inference about differences uses paired contrasts, which cannot be read from overlap between these bars.]
#paired([
== 4.2   Rank and effect size differ
The ordering of the architectures is only part of the story. Consider Gemma. Moving from C1 to C2 under P1 adds 0.014, whereas changing the C1 prompt from P0 to P2 reduces divergence from 0.153 to 0.066. A system can rank first under every prompt while prompting still accounts for most of the systematic variation.

Architecture explained more variation for Vicuna and Qwen. Prompt explained more for OLMo and Gemma. Interaction tests also detected departures from additivity in each batch (six degrees of freedom, all $p < 0.005$). These effects describe the selected prompts and model pairings. P1 changes the length instruction along with style and persona cues.
],[
== 4.3   Could the number of units explain it?
Short samples can give noisy act distributions. Within each matched set, we therefore compare C1 through C4 and the human call at the smallest of their five unit counts. We average over all subsets of that size and exclude the 50 targets from the human reference (Appendix B).

C1 still ranked first in all 12 comparisons. Across those comparisons, the mean was 0.128 for C1, 0.215 for C2, 0.197 for C3 and 0.197 for C4. The human mean was 0.068. Individual human calls cover only part of the population’s act distribution. Zero is therefore an unrealistic target for an individual call.
])
#tab((1fr,1.05fr,.85fr,.9fr,2.05fr),(
[*Batch*],[*Architecture*],[*Prompt*],[*Interaction*],[*Architecture minus prompt*],
[Vicuna],[11.00%],[1.97%],[1.20%],[+9.03   (6.13 to 12.73)],
[OLMo],[13.60%],[28.06%],[1.80%],[−14.46   (−21.15 to −7.51)],
[Qwen],[39.76%],[13.74%],[2.30%],[+26.02   (18.67 to 33.60)],
[Gemma],[7.59%],[47.68%],[1.41%],[−40.09   (−47.65 to −32.31)]))
#cap("Table 1.")[Shares of total variation in per-call divergence. The final column gives the paired difference in percentage points and its 95% interval. The remaining variation occurs within cells.]

#pagebreak()
#page-title[5   Much of the ranking depends on feedback]
#paired([
== 5.1   Removing one act at a time
Which dialogue acts distinguish a whole script from a succession of turns? As an exploratory check, we removed each of the ten classes in turn from both generated and human counts, renormalized the remaining probabilities and recomputed mean per-call divergence. This scores the relative mix of the remaining nine acts. It does not simulate deleting speech from a conversation.
],[
Only removing the feedback class changed which architecture ranked first. C1 retained first place in six comparisons. C4 took five and C3 one. For Gemma P1, C1 had led C4 by 0.036. Without feedback, C4 led C1 by 0.028. The change reflects both the loss of this class and the renormalization of the remaining classes. It cannot be attributed exclusively to any one expression.
])
#chart("rank",3)[Architecture with the lowest mean per-call divergence in each comparison. S and O are statements and opinions. The final row in the grid removes the classifier’s broad backchannel category. Rankings here are descriptive. They do not test whether the new leaders differ significantly from C1.]
#paired([
== 5.2   Where the “yeah” goes
Under P1, the classifier labeled 192 of 2,050 Vicuna C1 units as feedback (9.37%). Of those, 189 were at the beginning of longer turns. None belonged to a turn made up entirely of the target expressions. These values can coexist because the classifier labels units while the listener measure inspects the complete contribution.

Qwen C1 with examples offers a useful comparison. Its mean turn length was 14.71 words, close to the human 14.44. With matched unit counts, the mean divergences were 0.0706 for Qwen and 0.0702 for humans. Yet only 28 of 1,954 Qwen turns (1.43%) were standalone feedback. Among the human calls, 1,310 of 5,281 turns (24.81%) met the same rule. The two means describe act frequencies. Their proximity establishes neither equivalence nor similarity in how speakers share the floor.
],[
== 5.3   How broad is the gap?
The highest standalone rate in the main design was 80 of 1,588 turns (5.04%) for Gemma C1-P2. Weighting calls equally, Gemma averaged 4.94% versus 23.97% in the human sample. The paired gap was 19.03 percentage points (95% interval 16.34 to 21.56 below humans).

Some “yeah” turns answer a question. As a narrower check, we counted only isolated variants of “uh-huh” and “mm-hmm.” Humans produced 544 (10.30%). The highest main-cell rate was 0.57%. Counting any very short turn can overstate feedback. A malformed script can generate many short fragments. We examine that problem in Section 7.

The human pattern also holds under a stricter position rule. In 1,302 of the 1,310 standalone turns, the same partner spoke immediately before and after the response.
])
#tab((1.55fr,.73fr,.86fr,.8fr,.86fr,1fr,1fr,1fr),(
[*Sample*],[*Turns*],[*Solo*],[*Start*],[*Tags*],[*Solo %*],[*Start %*],[*Other %*],
[Switchboard],[5,281],[1,310],[840],[1,915],[65.69],[19.79],[14.52],
[Vicuna C1-P1],[1,052],[0],[337],[192],[0.00],[98.44],[1.56],
[OLMo C1-P1],[2,453],[2],[391],[536],[0.19],[81.16],[18.66],
[Qwen C1-P1],[1,381],[0],[447],[456],[0.00],[87.06],[12.94],
[Gemma C1-P1],[1,533],[10],[286],[420],[2.62],[79.05],[18.33]),pad:3pt)
#cap("Table 2.")[Solo and Start count lexical standalone turns and openers. The last three columns instead divide predicted feedback tags by their position. The tag totals come from the same 50 IDs in each row. Rounding can affect totals.]

#pagebreak()
#page-title[6   What happens when listening is an explicit action?]
#paired([
== 6.1   Permission in the prompt
P3 adds a sentence to P1 explicitly inviting a one- or two-word listener response before the partner continues. We ran this prompt in Qwen C1 through C4 and Gemma C3 and C4. We found five standalone turns among 8,260 P3 turns, compared with zero among 7,458 turns for the same six systems under P1. These prompts change what a speaker can say, while retaining the existing machinery for choosing a speaker.
],[
== 6.2   Permission in the controller
A5 changes how the next speaker is chosen. OLMo and Qwen independently select actions from a shared transcript with private personas. We compare 50 control calls (A) with 50 matched calls (B). Only B offers a dedicated acknowledgment action. On an open floor, each can wait, bid to speak or end the call. Neither must contribute a minimum number of times.
])
#chart("floor",4)[One A5 decision with an occupied floor and no pending answer. The holder and listener decide before either sees new speech. The controller can insert feedback before a continuation. The continuation cannot respond to that same-step feedback because both were generated from the earlier transcript.]
#paired([
== 6.3   Selection, speech and resumption
In B, listeners selected feedback on 133 of 1,251 eligible decisions (10.63%). Of these choices, 128 produced speech in 38 calls. The speech instruction read “Give just a brief acknowledgment. Avoid a new point or a question.” We imposed no hard word limit.

The median response was 12 words (middle half 8 to 17). Of the 128 responses, 118 began with a target expression and continued. Only two were at most three words long. In 76 cases the original speaker immediately continued on the same floor. None of those 76 was lexically standalone.

The traffic exchange in Section 1 is one such event. The controller gives OLMo another contribution, while Qwen supplies a full assessment of the problem. In another call, the one standalone “Yeah.” from this action was preceded and followed by speech from that same caller. Under speaker-based merging it no longer stands alone.
],[
== 6.4   What changed across calls?
Standalone turns remained rare, with one in A and two in B. The paired mean change was +0.05 percentage points (95% interval −0.09 to 0.24). Three events provide little precision for relative effects. We cannot establish equivalence.

Openers were more common in B by 4.87 points (1.48 to 8.21). This estimate depends on turn boundaries. Merging all adjacent contributions by the same person reduced it to 3.26 points (−0.34 to 6.77). Removing matched pairs with a token-limit hit also produced an interval spanning zero.

We also counted short turns regardless of their function. Only 24 of 1,364 B turns (1.76%) contained at most three words, including answers and greetings. The corresponding human count was 2,085 of 5,281 (39.48%).
])
#tab((1.8fr,1fr,1fr,1fr,1.3fr,1.8fr),(
[*Outcome*],[*A count*],[*B count*],[*A mean*],[*B mean*],[*B minus A (95% interval)*],
[Standalone],[1],[2],[0.05%],[0.10%],[+0.05 (−0.09 to 0.24)],
[Opener],[520],[664],[41.38%],[46.25%],[+4.87 (1.48 to 8.21)],
[At most three words],[20],[24],[1.64%],[1.47%],[−0.17 (−1.27 to 0.94)]),sz:9.1pt,pad:3.5pt)
#cap("Table 3.")[Counts pool 1,189 turns in A and 1,364 in B. Means weight each call equally. Differences are in percentage points from 20,000 paired bootstrap draws. Outcomes can overlap. Appendix B reports generation-quality checks.]

#pagebreak()
#page-title[7   Shorter turns, measurement error and generation quality]
#paired([
== 7.1   Does changing the model help?
For P1, the four C2 systems averaged 12.18 to 39.24 words per turn. The corresponding C3 means ranged from 39.34 to 71.84, and C4 from 56.95 to 108.62. The instruction to be brief did not keep all systems near the human average.

We repeated OLMo C2 and C3 with the base checkpoint. Both read a plain transcript, generating one line at a time. C2 has both role cards and C3 uses separate role views. A speaker label or line boundary stops the completion. We replayed the stored attempts to verify all 100 calls.
],[
Turns shortened for 43 of 50 C2 pairs and all 50 C3 pairs. Within Base, C3 averaged 1.34 fewer words per turn than C2 (95% interval −4.07 to 1.45). There was little separation in length between those two configurations.

Shorter turns did not bring the mix of dialogue acts closer to the reference. In C3, divergence increased by 0.051 on average. Only 16 of 1,841 Base C3 turns (0.87%) were standalone feedback, and 42 of 50 calls reached the turn limit. Base C3 also contained 146 within-call repeated turns. The contrast changes training, input format and stopping together. It cannot identify a causal effect of instruction tuning.
])
#tab((.75fr,1fr,1fr,2.0fr,1.9fr,1fr),(
[*Design*],[*Instruct*],[*Base*],[*Change in words*],[*Change in divergence*],[*Base solo*],
[C2],[23.55],[15.09],[−8.47 (−11.31 to −5.99)],[+0.024 (−0.008 to 0.059)],[1.06%],
[C3],[41.27],[13.75],[−27.52 (−31.63 to −23.39)],[+0.051 (0.017 to 0.091)],[0.87%]),sz:9.3pt)
#cap("Table 4.")[OLMo Base minus Instruct under P1. Word counts are averages of within-call means. Intervals use 10,000 paired resamples. The final column pools lexical standalone turns.]
#paired([
== 7.2   Do the labels support the claim?
Four annotators labeled 100 generated units from the Vicuna batch, with up to two preceding units as context. Twenty items went to all four readers. We used the most frequent human label and excluded two ties. The classifier agreed on 75 of 98 scored units (77%, Wilson interval 67% to 84%). On shared items, pairwise agreement was 83% and Fleiss’ $kappa$ was 0.67.
#tab((1.35fr,1fr,1fr,.7fr),(
[*Human*],[*Statement*],[*Opinion*],[*Total*],
[Statement],[14],[1],[15],
[Opinion],[7],[30],[37]),sz:9.3pt,pad:3.4pt)
#cap("Table 5.")[Classifier predictions for the 52 units labeled statement or opinion by humans.]
In this sample the tagger more often mistook opinions for statements than the reverse. Combining the two classes on both sides preserved C1’s ranking in all 12 comparisons under both aggregation rules. Only one item had a human backchannel label. This validation cannot establish feedback accuracy, especially for newer models. The whole-turn lexical results do not depend on classifier predictions.
],[
== 7.3   When a script breaks down
OLMo C1 produced 4,219 lines without an identifiable A or B label among 17,692 parsed turns. The permissive parser can treat fragments as contributions. The issue is substantial enough to affect interpretation. For OLMo C1-P2, 56.75% of turns were three words or shorter. Among 34 calls with alternating, recognizable speakers and no token-limit hit, this fell to 7.02%.

Recomputing all four architectures on the IDs retained by the C1 screen preserved the direction of all 36 differences. This is a selected subset. In OLMo P0 only 18 scripts passed, and just two IDs had no token-limit hit across all four architectures. We therefore interpret the primary comparison as performance under the specified budgets.

A5 also produced artifacts. After removing pairs with a token-limit hit, role-label echoes or conspicuous character repetitions, 21 pairs remained. The 23 feedback events in that subset all opened longer responses. Its small size and the loss of many long calls limit what this check can establish.
])
== 7.4   Alignment and overlap
#paired([
Following #cit("mayor")[Mayor et al. (2025)], we examined whether adjacent speakers use similar vocabulary. We subtracted similarity between distant turns within each call. Using the first 15 words, all 48 main comparisons had intervals above the human score. Matching turn lengths instead left 24. Alignment therefore depends on how length is controlled.
],[
Because P2 supplies real examples, we also screened for verbatim overlap. Eleven of 2,400 calls contained a 12-token sequence found in Switchboard. No P2 match came from that call’s two examples. Removing affected IDs within each comparison preserved the direction of every contrast with C1. These checks cannot exclude paraphrase or training exposure.
])

#pagebreak()
#page-title[8   Discussion]
#paired([
== Why the two findings belong together
Whole-call generation led on the act-distribution measure. We might therefore expect its transcripts to contain more of the short listener contributions that distinguish human calls. That expectation is partly borne out. For example, Gemma C1 produced 80 standalone turns with P2, compared with none in its three turnwise conditions under that prompt. Even in that condition, humans used standalone feedback nearly five times as often.

A system can move toward the human distribution by writing acknowledgments at the start of longer replies. The classifier then registers a feedback unit, even though the speaker goes on to make a point. Removing feedback changes the ranking more than removing any other class. The position analysis shows what the original score omits.

There is also a distinction between control and realization. A5 can allocate the next contribution to the original speaker even after a lengthy response by the listener. The event log alone therefore says little about how much the listener said. The explicit action makes these two outcomes independently observable.
== What might explain the pattern?
A writer generating both sides can distribute short contributions around a longer thought. A model called for a single turn may instead treat each request as an opportunity to supply a complete, helpful answer. This interpretation is consistent with the observed openers. The present experiments do not establish the mechanism. Response validation, history formatting and closing prompts also change across systems.

The Base comparison shows that separate role views can coexist with short turns. Repeated completions and higher divergence in Base caution against treating shorter output as sufficient evidence of conversational skill.
],[
== Where the evidence stops
These are English telephone transcripts on a fixed set of topics. Topic matching cannot recreate the original callers’ experiences. We observe one sample per condition and target, so intervals reflect variation across targets under the recorded runs. They do not quantify variability across decoding seeds or model training runs.

The tagger was developed on Switchboard. Giving both corpora the same classifier and segmentation removes a processing asymmetry but leaves a domain difference. Acknowledgments may function as answers, agreements or encouragement. We do not infer intention from a phrase. Nor can a written transcript establish that an apparent acknowledgment occurred at the right instant.

A5 uses fixed roles and sequentially rendered text. Its action menu changes the number and position of options. Validation differs across action types, and same-step speech lacks access to the partner’s concurrent words. Differences between arms apply to this controller as implemented. Real-time models with access to prosody may behave differently.
== Implications for evaluation
For a corpus intended to teach short listener responses, report how often the relevant forms occupy a whole turn. For a floor manager, inspect whether the speaker actually resumes. For a generator of complete transcripts, compare act distributions and their placement. A direct test of perceived authenticity would require independent human judgments. Our annotation check addresses label quality only. A follow-up experiment could compare human judgments of matched excerpts with and without the listener’s continuation after “yeah,” keeping the preceding turn fixed.
== Data and ethical use
We analyze existing annotated transcripts and synthetic text. Persona details in the simulations are generated cues. The supplement contains numeric summaries and code. It omits human transcript text and caller identities. A simulation should be identified as synthetic when used downstream.
])
#v(4pt)
#callout[
  *Conclusion.* The whole-call writer consistently came closest on the mix of dialogue acts. Its advantage was especially sensitive to feedback, the very category for which a sentence count can hide what happens next. To evaluate whether a simulated listener leaves room for a partner, measure both the words the listener produces and who continues speaking.
]

#pagebreak()
#page-title[References]
#set text(size:11.5pt)
#let source(who,url,title,where)=block(above:12pt,below:13pt)[
 #set par(hanging-indent:11pt,leading:7.5pt,justify:false)
 #who #link(url,title) #where
]
#source([Joachim De Baer, A. Seza Doğruöz, Thomas Demeester and Chris Develder. 2025.],
"https://aclanthology.org/2025.gem-1.74/",[Single- vs. Dual-Prompt Dialogue Generation with LLMs for Job Interviews in Human Resources.],[_GEM²_, pp. 947–957.]) <baer>
#source([Carol Figueroa, Adaeze Adigwe, Magalie Ochs and Gabriel Skantze. 2022.],
"https://aclanthology.org/2022.lrec-1.197/",[Annotation of Communicative Functions of Short Feedback Tokens in Switchboard.],[_LREC_, pp. 1849–1859.]) <figueroa>
#source([Jianhua Lin. 1991.],"https://doi.org/10.1109/18.61115",[Divergence Measures Based on the Shannon Entropy.],[_IEEE Transactions on Information Theory_, 37(1), 145–151.]) <lin>
#source([Arunima Maitra, Dorothea French and Katharina von der Wense. 2025.],
"https://aclanthology.org/2025.hcinlp-1.25/",[Dialogue Acts as a Lens on Human–LLM Interaction: Analyzing Conversational Norms in Model-Generated Responses.],[_HCI+NLP_, pp. 317–325.]) <maitra>
#source([Bhavitvya Malik.],"https://pypi.org/project/DialogTag/1.1.3/",[DialogTag, version 1.1.3.],[Python software package.]) <tagger>
#source([Eric Mayor, Lucas M. Bietti and Adrian Bangerter. 2025.],"https://doi.org/10.1111/cogs.70106",[Can Large Language Models Simulate Spoken Human Conversations?],[_Cognitive Science_, 49(9), e70106.]) <mayor>
#source([Tomas Mikolov, Ilya Sutskever, Kai Chen, Greg S. Corrado and Jeff Dean. 2013.],
"https://papers.nips.cc/paper_files/paper/2013/hash/9aa42b31882ec039965f3c4923ce901b-Abstract.html",[Distributed Representations of Words and Phrases and their Compositionality.],[_Advances in Neural Information Processing Systems_, 26.]) <mikolov>
#source([Tu Anh Nguyen, Eugene Kharitonov, Jade Copet, Yossi Adi, Wei-Ning Hsu, Ali Elkahky, Paden Tomasello, Robin Algayres, Benoît Sagot, Abdelrahman Mohamed and Emmanuel Dupoux. 2023.],
"https://aclanthology.org/2023.tacl-1.15/",[Generative Spoken Dialogue Language Modeling.],[_Transactions of the Association for Computational Linguistics_, 11, 250–266.]) <nguyen>
#source([Christopher Potts.],"https://compprag.christopherpotts.net/swda.html",[The Switchboard Dialog Act Corpus.],[Corpus distribution, reader and documentation. Stanford University.]) <potts>
#source([Victor Sanh, Lysandre Debut, Julien Chaumond and Thomas Wolf. 2019.],"https://arxiv.org/abs/1910.01108",[DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter.],[arXiv:1910.01108.]) <sanh>
#source([Emanuel A. Schegloff. 1982.],"https://www.conversationanalysis.org/wp-content/uploads/2019/06/06_Schegloff_Discourse_as_Interactional_Achievement_-_uhhuh.pdf",[Discourse as an Interactional Achievement: Some Uses of ‘Uh Huh’ and Other Things That Come Between Sentences.],[In Deborah Tannen, ed., _Analyzing Discourse: Text and Talk_. Georgetown University Press.]) <scheg>
#source([Andreas Stolcke, Klaus Ries, Noah Coccaro, Elizabeth Shriberg, Rebecca Bates, Daniel Jurafsky, Paul Taylor, Rachel Martin, Carol Van Ess-Dykema and Marie Meteer. 2000.],"https://aclanthology.org/J00-3003/",[Dialogue Act Modeling for Automatic Tagging and Recognition of Conversational Speech.],[_Computational Linguistics_, 26(3), 339–374.]) <stolcke>
#source([Bandhav Veluri, Benjamin N. Peloquin, Bokai Yu, Hongyu Gong and Shyamnath Gollakota. 2024.],"https://aclanthology.org/2024.emnlp-main.1192/",[Beyond Turn-Based Interfaces: Synchronous LLMs as Full-Duplex Dialogue Agents.],[_EMNLP_, pp. 21390–21402.]) <veluri>
#source([Xuhui Zhou, Zhe Su, Tiwalayo Eisape, Hyunwoo Kim and Maarten Sap. 2024.],"https://aclanthology.org/2024.emnlp-main.1208/",[Is this the real life? Is this just fantasy? The Misleading Success of Simulating Social Interactions With LLMs.],[_EMNLP_, pp. 21692–21714.]) <zhou>

#pagebreak()
#page-title[A   Reproducing the generation and measurement protocol]
#paired([
== A.1   Prompts and runs
The sampling seed was 20260714. Two topics, buying a car and recycling, each contributed two IDs. The other 46 contributed one each. Prompt examples are selected deterministically by target ID. P2 adds examples without their gold dialogue-act labels. P3 adds only the listener-permission sentence to P1, without P2 examples.

The first batch uses Vicuna-13B v1.5 16K with Mistral-7B-Instruct v0.2 as the C4 partner. The other batches use OLMo 3 7B Instruct, Qwen3.5-9B and Gemma 4 31B IT. The three newer batches record NF4 quantization with thinking disabled and seed 20261115 before condition and ID derivation. Gemma C4 used separate processes and BF16 computation for OLMo. The Base checkpoint was OLMo-3-1025-7B. Both Base runs used NF4 with the same seed rule.

C1 gives two scripted greetings as context. The parser drops leading echoes of those greetings. For C2 through C4, two seeded turns are excluded. The driver stops at a mutual closing or after a reply to a farewell, and limits the run to 40 generated turns. Turnwise validation can retry long near-duplicates. We kept the final saved outputs.
],[
== A.2   A5 action selection
Each agent samples one allowed option letter. On an open floor, simultaneous bids are resolved by a seeded draw. A speaker can continue, yield or end. The control listener chooses between listening, bidding and ending. In B, the feedback option comes second, shifting the letters for the later choices. An ordinary bid succeeds on a yield. Two deferred bids in succession trigger a handoff.

We truncate a spoken question at the first question mark and reserve the next step for the other caller to answer, clarify, pass or end. The asker waits. We exclude that forced wait from eligible listener decisions. Either caller may end immediately. The controller also stops after three idle steps or 80 total steps.

Both arms use the same role assignments and a ceiling of 512 speech tokens. Feedback must contain no question mark and bypasses the ordinary consistency check. An invalid utterance gets one retry. Hangup can preempt a selected action. Consecutive ordinary speech chunks on the same floor are joined. A spoken acknowledgment remains its own event. The opening exchange is from B, ID 2121, events 3 through 5 (zero-based). The separate speaker-merge check ignores floor IDs and joins consecutive contributions by the same caller.
])
#tab((1.5fr,2.2fr,.84fr,.84fr),(
[*Coarse category*],[*Canonical act codes*],[*Native %*],[*Common %*],
[Statement],[sd, #raw("^q")],[46.04],[42.59],
[Opinion],[sv],[13.63],[14.27],
[Feedback],[b, bk, bh, ba],[25.11],[27.33],
[Yes/no question],[qy, #raw("^g"), qrr],[3.22],[3.85],
[Wh/open question],[qw, qo, qh],[1.66],[2.03],
[Agreement],[aa, aap, bd],[2.91],[4.27],
[Answer],[ny, nn, na, ng, ar, no, arp],[1.23],[0.74],
[Directive],[ad, oo],[0.51],[0.51],
[Repair/hedge],[h, bf, br, #raw("^h"), #raw("^2"), t1],[3.69],[2.26],
[Abandoned/other],[%, x, fo, fc, fp, fa, ft, t3],[1.99],[2.15]),left:(0,1),sz:9.4pt,pad:3.2pt)
#cap("Table A1.")[Human act shares under the same classifier applied to 223,606 native units and 156,970 common units. These are model predictions on two segmentations, separate from corpus gold labels. Divergence between the two distributions is 0.0039. The common version is primary.]
== A.3   Position coding
A predicted feedback unit is standalone if its complete turn matches the lexical rule. Otherwise a first unit counts as opening if it begins with a target form followed by additional words or if another unit follows. Other tags include later units and single-unit feedback predictions without a target opener. The tagger check has 100 unique items, of which 20 were shared. One individual rating was blank and two items tied. Agreement with the plurality on the 18 resolved shared items was 15/18.

#pagebreak()
#page-title[B   Statistical and quality checks]
#paired([
== B.1   Equalizing the number of units
Let $k$ be the smallest unit count among one human call and the four generated calls for a given ID, batch and prompt. Across 600 such sets, the minimum $k$ was 3 and the median was 57. We use the remaining 1,105 human calls for the reference in this check.

For a call of $N$ units with $n_j$ units in class $j$, the count of class $j$ in a uniform sample of $k$ units without replacement has a hypergeometric distribution. We evaluate that class’s divergence term at each possible sampled proportion and average with its exact probability. Summing the ten expectations yields the expected divergence. This avoids random subsampling and allows class counts to depend on each other.
== B.2   Joint uncertainty
We resample 48 topics with replacement, keeping both IDs where a topic occurs twice. In each of 50,000 draws we recompute the 36 ID-weighted mean differences. We center each estimate on its observed value and divide by its bootstrap standard deviation. The 95th percentile of the largest absolute standardized deviation per draw gives a common multiplier for approximate simultaneous intervals. These intervals address the 36 architecture contrasts only. Other checks are exploratory.
],[
== B.3   Generation quality
Among 600 main calls per architecture, 34 C1, 50 C2, 25 C3 and 59 C4 calls logged at least one token-limit hit. The turn count limit ended 390 C2, 101 C3 and 83 C4 calls. These limits differ. For the script screen we require alternating A/B labels, allowing spaces and the prefix “Participant,” and no C1 token-limit hit. We remove the corresponding ID from all four systems in that comparison.

A5 had 39 and 41 voluntary endings in A and B, respectively. There were 11 and eight idle stops, plus one step-limit stop in B. The artifact screen flags an echoed “You,” “Partner” or participant label followed by a colon, or a two- to twelve-letter substring repeated at least five times without spaces. If either arm is flagged, we drop the whole pair. This post hoc check can select easier calls.

Of B’s 128 spoken signals, OLMo produced 47 from 48 selections in 543 opportunities and Qwen produced 81 from 85 in 708. The prior speaker immediately resumed the same floor after 10 and 66 signals, respectively. Fixed speaker roles confound comparisons by model.
])
#tab((1.95fr,.65fr,.75fr,1fr,1.1fr,1.95fr),(
[*A5 sample*],[*Pairs*],[*Events*],[*≤3 words*],[*Median words*],[*Opener change in points*],
[All calls],[50],[128],[2],[12],[+4.87 (1.48 to 8.21)],
[No token-limit hit],[33],[75],[1],[12],[+3.77 (−0.42 to 7.82)],
[Also screen artifacts],[21],[23],[0],[13],[+0.90 (−4.70 to 6.42)]),sz:9pt,pad:3pt)
#cap("Table B1.")[Events count spoken responses to the B action. Opener change compares all turns in B against A, weighting calls equally. The 95% intervals are exploratory. No event in the last row was standalone.]
#paired([
== B.4   Alignment
We average in-vocabulary Google News word2vec vectors (#cit("mikolov")[Mikolov et al., 2013]) per turn. From mean adjacent cross-speaker cosine similarity we subtract the mean at odd lags of at least five, then subtract the same corrected score for the human call. We require at least one valid pair of each kind. Length matching requires at least three words per turn and a length ratio of at most two. The analysis retained 23 to 50 IDs per cell. We used 10,000 paired bootstrap draws per comparison.
],[
== B.5   Exact overlap
We lowercase text, tokenize English letter and digit runs, and scan windows within turns. Of 2,731,144 main 12-token windows, 24 matched the human corpus. We count overlapping windows separately. The screened contrasts drop a target ID across all four architectures for its batch and prompt if any member matches. Exact strings cannot rule out paraphrase or indirect exposure.
])
#cap("Alignment by model.")[Under length matching, the average model-minus-human differences in cosine similarity were +0.0413 for Vicuna, +0.0136 for Qwen, +0.0163 for OLMo and +0.0119 for Gemma. The respective numbers of positive pointwise intervals were 12, 5, 4 and 3 out of 12. The first-15-word analysis includes all shorter turns at their observed length.]

#pagebreak()
#page-title[C   Condition estimates for all four model batches]
#let cells=csv("data/conditions.csv",row-type:dictionary)
#let omissions=csv("data/act_checks.csv",row-type:dictionary).filter(r=>r.specification=="Backchannel")
#let num(v,k)={
 let z=str(calc.round(float(v),digits:k))
 let digits=z.split(".")
 if digits.len()==1 {z+="."}
 z+("0" * (k - z.split(".").last().len()))
}
#let blocktable(batch,name,sz:9.7pt,padding:5.5pt)=block(width:100%,above:10pt,below:7pt)[
  #tt(name,sz:10.8pt,wt:"bold",col:accent)
  #let picked=cells.filter(x=>x.model==batch)
  #let entries=picked.map(r=>{
     let arch=r.condition.slice(0,2)
     let prompt=r.condition.slice(3)
     let removed=omissions.filter(t=>t.batch==batch and t.arch==arch and t.prompt==prompt)
     let stripped=if removed.len()==1 {num(removed.at(0).per_call,3)} else {"—"}
     let full=num(r.mean_jsd,3)
     (r.condition,if arch=="C1" and prompt!="P3" {strong(full)} else {full},
       num(r.ci_low,3)+"–"+num(r.ci_high,3),num(r.pooled_jsd,3),stripped,
       num(r.mean_words_per_turn,1),r.turns,num(r.standalone_pct_all_turns,2),
       num(r.turn_opener_pct_all_turns,2),num(r.tagged_opener_pct_tags,1))
  }).flatten()
  #tab((1.05fr,.8fr,1.8fr,.89fr,.87fr,.8fr,.8fr,.87fr,.91fr,1.05fr),
   ([*Cell*],[*Mean*],[*95% interval*],[*Pool*],[*Omit*],[*Words*],[*Turns*],[*Solo %*],[*Start %*],[*Tag %*],..entries),sz:sz,pad:padding)
]
#cap("Reading the tables.")[Each cell contains the same 50 IDs. Mean is the average per-call divergence and Pool uses the pooled distribution of units. Omit is the mean after excluding the feedback class and renormalizing. All three compare against the corresponding human distribution. Bold indicates the lowest primary mean for each batch and prompt.]
#blocktable("vicuna-mistral","Table C1.   Vicuna-13B with Mistral-7B in C4")
#blocktable("olmo-qwen","Table C2.   OLMo 3 7B Instruct with Qwen3.5-9B in C4")
#cap("Turn and tag columns.")[Words is mean within-call turn length. Turns is the total retained count. Solo and Start use all turns as their denominator. Tag gives the percentage of predicted feedback units at the start of longer turns. For matched humans the corresponding values are 14.44 words, 5,281 turns, 24.81% solo, 15.91% start and 19.79% opening tags.]
#cap("OLMo qualification.")[Unresolved speaker labels affected 18 OLMo C1-P0 calls, two C1-P1 calls and 16 C1-P2 calls. After requiring an uncapped, alternating C1 script with recognizable labels, 18, 46 and 34 IDs remained for P0, P1 and P2. The C2 minus C1 mean differences in those subsets were 0.131, 0.089 and 0.067, respectively.]

#pagebreak()
#page-title[C   Condition estimates continued]
#cap("Exploratory cells.")[P3 is compared only with P1 for the same batch and architecture. Its six cells were excluded from the main factorial analysis and from category omission. A dash indicates that the omission check was outside the design.]
#blocktable("qwen-gemma","Table C3.   Qwen3.5-9B with Gemma 4 31B in C4",padding:4.5pt)
#blocktable("gemma","Table C4.   Gemma 4 31B IT with OLMo 3 7B Instruct in C4",padding:4.5pt)
#cap("Checking denominators.")[For Qwen C1-P2 the tagger identified 796 feedback units out of 4,341 units. Of those 796 tags, 638 opened longer turns, 24 were in standalone turns and 134 were in other positions. The lexical measure identified 28 standalone turns among 1,954. These measures count different events.]
#cap("Paired inference.")[Each interval above describes an individual mean. The numeric supplement reports all 36 paired differences, their pointwise and simultaneous intervals, and the results of matching unit counts. It also gives the complete category-omission results, including the alternative analysis that pools all units in a cell.]

