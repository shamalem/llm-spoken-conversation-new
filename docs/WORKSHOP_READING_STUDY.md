# Blinded reading study

This is an exploratory text discrimination pilot. No participants have been enrolled. The four annotators who labeled dialogue acts completed a different task.

## Design

Each reader sees 16 pairs on 16 distinct target IDs. Each pair contains one human excerpt and one generated excerpt on the same topic. Eight use OLMo C1-P1 and eight use the mixed OLMo–Qwen A5-B system. This compares two complete systems. The partner, generation procedure and prompt details differ.

Each excerpt contains six alternating turns from the interior of the call. The script selects windows of 50–165 words, excludes several possible identity cues, lowercases text and standardizes speaker labels and punctuation for both sources. This removes some genuine conversational evidence. Remaining differences in length and disfluency are available to readers. Eligibility favors calls with sustained alternating speech. Findings apply to the sampled text excerpts.

The sample and order use seed 20261226. Forms A and B exchange left and right for every item. Within each form and system four human excerpts are first and four are second. Each person sees only one form.

## Local administration

1. Review the selected excerpts for personal details and confirm the study's consent, corpus access and data-handling arrangements with the research team before use. The automated filter cannot guarantee de-identification. Keep source texts and the key private.
2. Alternate form A and form B between readers. Open the assigned form locally on a study computer. Never show the researcher key or expose the folder to participants.
3. Explain that participation is voluntary, one excerpt per pair is human, and a guess is welcome. Provide no feedback while the reader is choosing. Readers may stop by closing the form.
4. After the last item, save the response CSV with a unique anonymous study code in a separate private responses folder. Record one completed response per reader. Do not collect names in the file. Keep the form assignment and answer key fixed during collection.

## Scoring plan

Primary outcome is each reader's proportion correct across all 16 pairs. Report mean accuracy and its 95% reader-bootstrap interval against the 50% forced-choice benchmark. Report the two eight-item system scores descriptively. Readers share the same items, so the interval conditions on these excerpts. A larger study should sample more items and model repeated readers and topics. Never treat all item responses as independent.

From the repository root, the build command reproduces the two offline forms and separate key under `_private/workshop-study`. Do not rebuild mid-study. The scoring command expects one file per reader. The filenames below illustrate the expected inputs.

```sh
python -m analysis.workshop_study build _private/workshop-backups/olmo3-7b-instruct _private/mixed-512/_private/production/mixed-B
python -m analysis.workshop_study score _private/responses/001.csv _private/responses/002.csv
```

Files must contain form, item and choice columns. The scorer validates 16 distinct items, a known single form and L/R choices. It reports aggregate statistics locally. The offline form has no network submission.
