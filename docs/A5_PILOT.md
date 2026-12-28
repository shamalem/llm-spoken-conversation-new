# A5 prototype

A5 uses one checkpoint for two agents with separate personas. The simulated call
starts with an open floor. On each step, both agents see the same spoken prefix
from their own perspective and make independent decisions. The speaker generates
roughly one clause at a time, and the listener can hear it before deciding how
to react at the next opportunity. An acknowledgment leaves control with the
speaker. A bid for the floor succeeds when it is open or when the speaker yields.
A seeded draw resolves competing bids on an open floor. Neither agent sees what
its partner proposed until those words are spoken.

An open-floor tie produces speech only from the winning bidder. When a speaker
continues, one listener bid can be deferred. Two consecutive deferred bids pass
the floor to the listener at the end of the second speech chunk. A backchannel
can be heard without changing who holds the floor. When a speaker yields, the
listener takes the floor only if they chose to take it. If either caller chooses to end the call,
both agents generate a short farewell before the call closes.

A substantive speech chunk ends at its first question mark. The listener gets
the floor automatically on the next step. They can answer, ask for clarification,
or audibly pass. The asker waits through that response. The trace records the
transfer in `question_handoff`. Backchannels and unspoken bids cannot trigger it.

The model first selects a legal action from a constrained set of option
letters. A separate call generates only the words for an action that actually
gets airtime. Each caller sees their own persona, the topic instructions, and
the full transcript marked as `You` and `Partner`. The decision prompt identifies
who currently has the floor and explains what each available action does.
The same prompt structure applies to every topic.
For substantive follow-ups, the same model checks proposed speech against the
caller’s persona and earlier statements. It can reject a clear contradiction
and request one new generation.

The simulation operates at text chunk boundaries. Decisions on a step cannot
react to each other until the next step. The trace records competing bids and
deferred bids, with no acoustic duration or overlap estimates.

An action selection uses one token. The speech call has a 64-token default
budget, and the speaker can continue across multiple decisions. For this
prototype, a backchannel has an eight-word limit and cannot contain a question.
Outputs outside those bounds get one retry.

## Run the demo or a pilot

```bash
python -m generation.a5 --demo
python -m generation.a5 --preflight-only
```

The demo uses scripted decisions and needs neither the corpus nor model weights.
The corpus check uses the first development ID from the sampling manifest. On a
CUDA host configured for the [workshop runs](AGENT_RUNS.md), the following command
generates one development call with two Qwen agents:

```bash
python -m generation.a5 --model Qwen/Qwen3.5-9B --precision nf4
```

Use `--ids` to select the same development conversations for all pilot conditions.
For the comparison with C3-P1 and C3-P3, use `--seed-greeting` to match their
scripted opening. By default the agents choose who greets first. Use a separate
`--out-root` when the run settings change.

## Read the result

Each call is saved in `_private/pilots/a5/C5-P1/` by default. The file contains:

- `steps` with what both agents chose, floor ownership, and the outcome.
- `events` with spoken phrases, backchannels, and a floor ID. When the original
  speaker continues after a backchannel, those phrases still share the same floor ID.
- `turns` with a linear transcript. Adjacent chunks from the same contribution are joined.
  A backchannel remains a distinct entry and may split the original speaker's text in this view.
- `ended_by` with the stop reason. A call can end by hangup, an idle limit,
  or a step limit. An action whose speech fails twice is marked `unspoken`
  in the step trace.

The pilot checks whether agents can open the call, listen for several chunks,
acknowledge without taking the floor, hand off, and close. Inspect the transcript
and decisions together before using dialogue-act scores. For C3 comparisons,
count standalone backchannels with the same text-based definition in each
condition and use A5's floor IDs to inspect whether the original speaker continued.
