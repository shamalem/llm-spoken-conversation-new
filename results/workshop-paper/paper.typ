#set document(title: "Who is listening? Turn design in simulated telephone conversations")
#set page(paper:"a4",margin:(x:19mm,y:19mm),footer:context [#set text(size:8pt,fill:rgb("#425466"))
SIMULATED CONVERSATION  /  WORKSHOP DRAFT #h(1fr) #counter(page).display()])
#let ink=rgb("#172e49")
#let teal=rgb("#006d67")
#set text(font:"Libertinus Serif",size:11pt,fill:ink)
#set par(leading:.58em)
#set heading(numbering:"1.")
#show heading: it => block(above:13pt,below:6pt)[#set text(fill:teal,size:15pt,weight:"bold")
#it]
#let tab(cols,..cells)=block(width:100%)[
#set text(size:9.6pt)
#table(columns:cols,align:(x,y)=>if x==0 {left} else {right},inset:5pt,stroke:none,fill:(x,y)=>if y==0 {rgb("#d6eae7")} else if calc.even(y){rgb("#f0f4f7")},..cells)]
#let note(body)=block(above:4pt,below:8pt)[#text(size:9.4pt,fill:rgb("#40586c"),body)]
#text(size:27pt,weight:"bold")[Who is listening?] \
#text(size:19pt)[Turn design in simulated telephone conversations]
#v(8pt)
#block(fill:rgb("#edf5f4"),inset:11pt,width:100%)[
*Abstract.* A simulated caller can acknowledge a partner and still dominate the floor. We tested four ways of generating telephone conversations under three prompts in four model batches, using 50 matched Switchboard topics. Across all 12 batch–prompt combinations, one writer generating the whole call produced the smallest dialogue-act divergence from human calls. The relative importance of prompting and generation architecture varied by model. Standalone feedback accounted for 24.81% of turns in matched human calls and at most 5.04% in the main generated conditions. In a separate paired experiment, agents used an explicit feedback action to speak 128 times. Only two responses contained three words or fewer. The agents often acknowledged their partner and continued speaking, even when a brief response was available.]
= What makes a simulated call sound conversational?
A listener can say “yeah” and let the speaker continue, or start a longer reply with the same word. A sentence classifier may count either as feedback. Their consequences for who speaks next differ. We therefore evaluate both the distribution of dialogue acts and where feedback occurs within turns.

#link("https://doi.org/10.1111/cogs.70106")[Mayor et al. (2025)] compared simulated phone calls with human conversations. #link("https://aclanthology.org/2025.hcinlp-1.25/")[Maitra et al. (2025)] used dialogue acts to study responses to human conversational contexts. We examine entire calls and vary how the next turn is generated independently of the prompt condition. We ask whether the best-ranked architecture is stable, whether agent turns are longer, and whether giving agents a way to listen changes what they say.
= Matched design
The main experiment comprises 2,400 generated calls. Each batch crosses four architectures with three prompts on the same 50 target IDs. The first speaker's model names the batch. The fourth architecture pairs Vicuna-13B with Mistral-7B, OLMo 3 7B with Qwen3.5-9B, Qwen3.5-9B with Gemma, and Gemma 4 31B with OLMo. These are comparisons of implemented systems. C4 also changes the partner, and the Gemma C4 runtime differs from its other conditions.
#tab((.8fr,2.8fr,2.1fr),[Design],[Generation unit],[Information available],
[C1],[One writer generates the complete call],[Both sides],
[C2],[One writer generates one turn at a time],[Both sides and prior turns],
[C3],[Two roles use the same model],[Own role and shared history],
[C4],[Two roles use different models],[Own role and shared history])
P0 supplies the basic task. P1 adds a spoken style, brevity and persona cues. P2 adds real, off-topic Switchboard examples to P1. Its effects include exposure to the speech patterns we measure. Six additional P3 cells (300 calls) test explicit listener permission separately. We also evaluate 100 Base and 100 flexible-floor calls, for 2,900 generated calls in total.
#pagebreak()
= Dialogue structure across models
We use the #link("https://compprag.christopherpotts.net/swda.html")[Switchboard Dialog Act Corpus]. For humans, we merge consecutive rows by speaker. For simulations we remove scripted greetings and use cleaned speaker turns. We collapse whitespace and split after a period, question mark or exclamation mark when whitespace precedes an uppercase English letter or digit, allowing opening quotes or parentheses. DialogTag 1.1.3 classifies each unit independently. We map the predictions to ten coarse acts. Replacing native segmentation with this common rule yields 156,970 human units versus 223,606 originally. The backchannel share moves from 25.11% to 27.33%.

We compute base-2 Jensen–Shannon divergence between each call's act proportions and the fixed pooled distribution of 1,155 human calls. Equal weighting of calls prevents verbose calls from dominating the average. A second calculation pools units within each condition. For uncertainty we resample 50 target IDs jointly across cells 10,000 times. Intervals are pointwise and conditional on the reference.
#image("structure.png",width:100%)
#note[*Figure 1.* Mean per-call divergence with 95% paired bootstrap intervals. Lower values indicate a closer distribution of acts. Each point represents 50 calls.]
C1 ranked first for every batch and prompt under both aggregation rules. All 36 paired contrasts with C1 had intervals above zero. The smallest difference was Gemma C2 minus C1 under P1, 0.014 (95% interval 0.003 to 0.024). A better rank does not imply human-level performance. C2 had the highest mean divergence in seven of the 12 comparisons.
= How much does prompting matter?
Within each batch, we fit a linear model with architecture, prompt and their interaction, using sum contrasts and standard errors clustered by target ID. Both main effects and the interaction were detectable in each batch (all interaction Wald tests $p < 0.005$). We report shares of total per-call variation from the balanced design.
#tab((1fr,1fr,1fr,2.25fr),[Batch],[Architecture],[Prompt],[Difference in points (95% interval)],
[Vicuna],[11.00%],[1.97%],[+9.03 (6.13 to 12.73)],
[OLMo],[13.60%],[28.06%],[−14.46 (−21.15 to −7.51)],
[Qwen],[39.76%],[13.74%],[+26.02 (18.67 to 33.60)],
[Gemma],[7.59%],[47.68%],[−40.09 (−47.65 to −32.31)])
Architecture explained more variation for Vicuna and Qwen. Prompting explained more for OLMo and Gemma. The ordering of C1 was more consistent than the relative sizes of these effects.
#pagebreak()
= When an acknowledgment becomes a reply
We matched eight feedback forms across both corpora, allowing spelling variants and repetitions. A standalone turn consists entirely of matched feedback. An opener begins with feedback and continues with additional words. Later matches remain separate. We also locate each predicted backchannel tag in its original turn. A first tagged unit counts as an opener if another unit follows or if it begins with a lexical feedback opener. We retain ambiguous positions.
#tab((1.6fr,1fr,1fr,1fr,1.1fr,1.1fr),[Sample],[Turns],[Standalone],[Openers],[Tags / units],[Opening tags],
[Switchboard],[5,281],[1,310],[840],[1,915 / 6,932],[19.79%],
[Vicuna C1-P1],[1,052],[0],[337],[192 / 2,050],[98.44%],
[OLMo C1-P1],[2,453],[2],[391],[536 / 6,174],[81.16%],
[Qwen C1-P1],[1,381],[0],[447],[456 / 3,407],[87.06%],
[Gemma C1-P1],[1,533],[10],[286],[420 / 3,486],[79.05%])
#note[*Table 3.* Matched 50-call samples. The two lexical columns count whole turns. The last column gives the share of backchannel tags at the start of longer turns.]
Vicuna illustrates why the denominators matter. The tagger called 9.37% of its C1-P1 units backchannels, yet none of the turns consisted solely of the target feedback forms. For humans, 65.69% of backchannel tags occurred in standalone turns. The highest standalone rate among 48 generated cells was Gemma C1-P2 (80/1,588, 5.04%). In the six P3 cells, a prompt permitting a one- or two-word listener turn yielded at most 0.20%.
= An explicit choice to listen
In A5, OLMo and Qwen see the same history when deciding how to proceed. Either can end the call without a required minimum length. A question mark reserves a response opportunity for the other speaker. The control permits ordinary floor decisions. The intervention adds a brief feedback action while the partner holds the floor. Its wording encourages brevity without a hard word limit. We excluded pilots and retained early endings and safety stops.
#tab((1.5fr,1fr,1.1fr,1.1fr,1.3fr),[Condition],[Calls],[Turns],[Standalone],[Openers],
[Control],[50],[1,189],[1 (0.08%)],[520 (43.73%)],
[Feedback option],[50],[1,364],[2 (0.15%)],[664 (48.68%)])
The agents selected feedback in 133 of 1,251 eligible decisions. They spoke 128 times across 38 calls. Of these responses, 118 began with a feedback opener and one was lexically standalone. The median was 12 words. The prior speaker immediately resumed the same floor 76 times. A controller can give the floor back even after a substantial comment.

Averaging within calls before pairing IDs, the opener share increased by 4.87 percentage points (95% interval 1.48 to 8.21, two-sided sign-flip $p = 0.0064$). The standalone difference was +0.05 points (−0.09 to 0.24, $p = 0.75$). We used 20,000 paired bootstrap draws and unadjusted exploratory tests. Three standalone observations cannot establish equivalence. Roles were fixed, and the menu and validation paths differed between arms.
#pagebreak()
= Turn length and training
In the 50 matched human calls, mean within-call length was 14.44 whitespace-delimited words per turn. Under P1, C2 ranged from 12.18 to 39.24 words, C3 from 39.34 to 71.84 and C4 from 56.95 to 108.62. Vicuna C2-P1 averaged 12.18 words but had mean divergence 0.253 versus 0.168 in C1-P1. Similar turn lengths can coexist with different dialogue structure.
#tab((1.45fr,1fr,1fr,2.2fr),[OLMo P1],[Instruct],[Base],[Base minus Instruct (95% interval)],
[C2 writer],[23.55],[15.09],[−8.47 (−11.31 to −5.99)],
[C3 roles],[41.27],[13.75],[−27.52 (−31.63 to −23.39)])
Base used plain transcript continuation with single-line stopping. Turns shortened in 43 of 50 C2 pairs and all 50 C3 pairs. Mean act divergence increased by 0.024 in C2 (−0.008 to 0.059) and 0.051 in C3 (0.017 to 0.091). The C3 run included 146 exact repeats and 42 calls reached the turn limit. Training and input format changed together. These comparisons cannot isolate the effect of instruction tuning.
= Robustness checks
*Tagger errors.* Four annotators labeled 100 generated units in the original batch. Twenty were shared. We used the most frequent human label, excluding two ties. The tagger agreed on 75/98 units. Pairwise human agreement on shared items was 83% (Fleiss’ $kappa = 0.67$).
#tab((2fr,1fr,1fr,1fr),[Human label],[Tagged statement],[Tagged opinion],[Total],
[Statement],[14],[1],[15],[Opinion],[7],[30],[37])
Merging statements and opinions in both pooled distributions preserved C1's first-place rank in all 12 comparisons. C2 ranked last in four, C3 in three and C4 in five. The small validation sample cannot estimate error rates for each newer model.

*Alignment.* We subtracted distant cross-speaker similarity at odd lags of at least five turns from adjacent cross-speaker cosine similarity, using mean Google News word2vec vectors. We paired each corrected score with its human counterpart. With the first 15 words, all 48 pointwise intervals lay above zero. Requiring both turns to contain at least three words and differ by at most a factor of two left 24 above zero. Eligibility changes across filters. We treat alignment as a sensitivity analysis.

*Overlap.* Of 2,731,144 within-turn 12-word windows in the main cells, 24 matched Switchboard exactly across 11 calls. None matched the selected P2 excerpts. Removing the whole matched topic from each affected four-architecture comparison preserved all 36 contrast directions. Exact matches cannot establish training-set exposure or exclude paraphrase.
= Conclusion
A single writer produced the least divergent act distribution in these text simulations. Shorter turns and explicit listener actions each addressed part of the task, yet brief standalone feedback remained scarce. The evaluation covers one domain and omits acoustic timing and overlap. Whether people perceive these differences remains open.
#pagebreak()
#set heading(numbering:none)
= References and supplementary results
#link("https://doi.org/10.1111/cogs.70106")[Mayor, Eric, Lucas M. Bietti and Adrian Bangerter (2025). Can Large Language Models Simulate Spoken Human Conversations? _Cognitive Science_ 49(9), e70106.]

#link("https://aclanthology.org/2025.hcinlp-1.25/")[Maitra, Arunima, Dorothea French and Katharina von der Wense (2025). Dialogue Acts as a Lens on Human–LLM Interaction. Analyzing Conversational Norms in Model-Generated Responses. _ACL Anthology_, 2025.hcinlp-1.25.]

#link("https://compprag.christopherpotts.net/swda.html")[Potts, Christopher. The Switchboard Dialog Act Corpus. Corpus documentation and distribution.]

#let rows=csv("conditions.csv",row-type:dictionary)
#let fmt(v,n)=str(calc.round(float(v),digits:n))
#let summary(model,title)=block[
  #v(6pt)
  #text(weight:"bold",size:12pt,fill:teal,title)
  #let cells=rows.filter(r=>r.model==model).map(r=>(
    r.condition,fmt(r.mean_jsd,3),fmt(r.ci_low,3)+"–"+fmt(r.ci_high,3),fmt(r.pooled_jsd,3),fmt(r.merged_jsd,3),fmt(r.mean_words_per_turn,1),fmt(r.standalone_pct_all_turns,2),fmt(r.turn_opener_pct_all_turns,2)
  )).flatten()
  #set text(size:9pt)
  #table(columns:(1.15fr,1fr,1.7fr,1fr,1fr,1fr,1fr,1fr),align:(x,y)=>if x==0 {left} else {right},inset:3pt,stroke:none,fill:(x,y)=>if y==0 {rgb("#d6eae7")} else if calc.even(y){rgb("#f0f4f7")},
    [Cell],[Mean],[95% interval],[Pooled],[Merged],[Words],[Solo %],[Start %],..cells)
]
#note[Mean and interval refer to per-call divergence. Pooled combines all units in a cell. Merged combines statements and opinions before calculating pooled divergence. Words gives the mean of per-call words per turn. Solo and Start give lexical standalone and opener shares of all turns. Human benchmarks are 14.44 words, 24.81% solo and 15.91% start. Each cell has 50 calls.]
#summary("vicuna-mistral","Vicuna")
#summary("olmo-qwen","OLMo")
#pagebreak()
= Supplementary results continued
#summary("qwen-gemma","Qwen")
#summary("gemma","Gemma")
#note[P3 adds explicit permission for a short listener response. These exploratory cells are excluded from the main factorial models. All P2 overlap checks use the two seeded style excerpts for the corresponding target. The overlap screen lowercases text, retains English letter and digit runs and never crosses a turn boundary.]
#note[The eight lexical forms are “uh-huh”, “okay” or “ok”, “oh”, “yeah”, “right”, “mm-hmm”, “I see” and “sure”, including spelling variants. The rule can miss paraphrases and count agreement as acknowledgment. The CSV supplement retains other positions and tagger counts. No human transcript text appears in the public tables.]
#image("probes.png",width:100%)
#note[*Figure 2.* Paired mean changes and 95% bootstrap intervals. The right panel weights calls equally (human mean 23.97%). Even the highest main-cell rate, Gemma C1-P2, was 19.03 points below the human mean (95% interval 16.34 to 21.56 points below). The A5 option was 23.88 points below (21.65 to 26.05).]

