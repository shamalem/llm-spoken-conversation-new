"""A5's simulated phone line. Both decisions use the same public prefix."""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass

from generation.cleaning import LABELS
from generation.turnwise import SEED_TURNS, Turn

OPTIONS = {
    "open": ("wait", "take", "hangup"),
    "speaker": ("continue", "yield", "hangup"),
    "listener": ("listen", "backchannel", "take", "hangup"),
    "respond": ("answer", "pass", "clarify", "hangup"),
}
MAX_DEFERRED_BIDS = 2


@dataclass(frozen=True)
class Action:
    name: str
    text: str = ""


@dataclass(frozen=True)
class Event:
    speaker: str
    text: str
    kind: str
    floor_id: int


Decide = Callable[[str, str, tuple[Event, ...], int], Action | None]
Speak = Callable[[str, str, tuple[Event, ...]], str]


def simulate(
    decide: Decide,
    *,
    seed: int,
    max_steps: int,
    max_idle: int,
    seed_greeting: bool = False,
    speak: Speak | None = None,
    feedback: Decide | None = None,
) -> tuple[list[Event], list[dict], str]:
    """Return the public speech events, step trace, and stop reason.

    An acknowledgment doesn't claim the floor. A bid during occupied speech
    succeeds only if the holder yields. A spoken question ends the current
    contribution and passes the floor to the other caller for the next step.
    On an open floor a seeded draw breaks simultaneous bids.
    """
    rng = random.Random(seed)
    openings = SEED_TURNS if seed_greeting else ()
    events = [Event(speaker, text, "seed", i) for i, (speaker, text) in enumerate(openings)]
    trace = []
    holder = None
    floor_id = len(events) - 1
    idle = 0
    pending_answer = False
    deferred_bids = 0
    for step in range(1, max_steps + 1):
        prefix = tuple(events)
        decisions = {}
        for speaker in LABELS:
            if pending_answer:
                role = "respond" if speaker == holder else "listener"
            else:
                role = (
                    "open" if holder is None else ("speaker" if speaker == holder else "listener")
                )
            action = (
                Action("listen")
                if pending_answer and speaker != holder
                else decide(speaker, role, prefix, idle)
            )
            decisions[speaker] = (
                action if action is not None and action.name in OPTIONS[role] else None
            )

        entry = {
            "step": step,
            "holder_before": holder,
            "holder_after": holder,
            "actions": {s: a.name if a else "invalid" for s, a in decisions.items()},
            "events": [],
            "resolution": "quiet",
        }
        trace.append(entry)
        if any(action is None for action in decisions.values()):
            entry["resolution"] = "invalid_action"
            return events, trace, "invalid_action"
        if any(action.name == "hangup" for action in decisions.values()):
            if speak is not None:
                closer = next(s for s, action in decisions.items() if action.name == "hangup")
                other = next(s for s in LABELS if s != closer)
                for offset, (speaker, action) in enumerate(
                    ((closer, "goodbye"), (other, "return_goodbye")), 1
                ):
                    if text := speak(speaker, action, tuple(events)):
                        events.append(Event(speaker, text, "speech", floor_id + offset))
                    else:
                        entry.setdefault("unspoken", []).append(speaker)
                entry["events"] = list(range(len(prefix), len(events)))
            entry["holder_after"] = None
            entry["resolution"] = "hangup"
            return events, trace, "agent_hangup"

        def emit(
            speaker: str, kind: str, action: Action, current_floor: int, prefix=prefix, entry=entry
        ) -> None:
            # A denied bid never triggers speech generation. Both decisions and their
            # utterances use the same prefix, regardless of the order in which we emit.
            text = speak(speaker, action.name, prefix) if speak is not None else action.text
            if text:
                if kind == "speech" and "?" in text:
                    text = text.split("?", 1)[0] + "?"
                events.append(Event(speaker, text, kind, current_floor))
            else:
                entry.setdefault("unspoken", []).append(speaker)

        if pending_answer:
            emit(holder, "speech", decisions[holder], floor_id)
            pending_answer = len(events) == len(prefix)
            entry["resolution"] = (
                decisions[holder].name if not pending_answer else "response_unspoken"
            )
        elif holder is not None:
            listener = next(speaker for speaker in LABELS if speaker != holder)
            reaction = decisions[listener]
            if (
                feedback
                and decisions[holder].name == "continue"
                and prefix
                and prefix[-1].speaker == holder
                and prefix[-1].kind == "speech"
                and not (reaction.name == "take" and deferred_bids + 1 >= MAX_DEFERRED_BIDS)
            ):
                signal = feedback(listener, "listener", prefix, idle)
                if signal is None or signal.name not in ("listen", "backchannel"):
                    entry["resolution"] = "invalid_action"
                    return events, trace, "invalid_action"
                entry["feedback"] = signal.name
                if signal.name == "backchannel" and reaction.name != "backchannel":
                    emit(listener, "backchannel", signal, floor_id)
            if reaction.name == "backchannel":
                emit(listener, "backchannel", reaction, floor_id)
            if decisions[holder].name == "continue":
                emit(holder, "speech", decisions[holder], floor_id)
                entry["resolution"] = "bid_deferred" if reaction.name == "take" else "held"
            else:
                holder = None
                entry["resolution"] = "yielded"

        if holder is None:
            bids = [speaker for speaker, action in decisions.items() if action.name == "take"]
            if bids:
                holder = rng.choice(bids)
                floor_id += 1
                emit(holder, "speech", decisions[holder], floor_id)
                entry["resolution"] = "competing_bids" if len(bids) > 1 else "claimed"

        if (
            len(events) > len(prefix)
            and events[-1].kind == "speech"
            and events[-1].text.endswith("?")
        ):
            asker = events[-1].speaker
            holder = next(speaker for speaker in LABELS if speaker != asker)
            floor_id += 1
            pending_answer = True
            entry["question_handoff"] = {"from": asker, "to": holder}

        if entry["resolution"] == "bid_deferred" and not pending_answer:
            deferred_bids += 1
            if deferred_bids >= MAX_DEFERRED_BIDS:
                holder = next(speaker for speaker in LABELS if speaker != holder)
                floor_id += 1
                entry["resolution"] = "repeated_bid_handoff"
                deferred_bids = 0
        else:
            deferred_bids = 0

        entry["holder_after"] = holder
        entry["events"] = list(range(len(prefix), len(events)))
        idle = 0 if entry["events"] else idle + 1
        if idle >= max_idle:
            return events, trace, "idle_limit"
    return events, trace, "step_limit"


def transcript(events: list[Event]) -> list[Turn]:
    """Merge adjacent chunks sharing a floor; retain acknowledgments as spoken events."""
    turns: list[Turn] = []
    previous = None
    for event in events:
        if (
            previous is not None
            and event.kind == previous.kind == "speech"
            and event.floor_id == previous.floor_id
        ):
            speaker, text = turns[-1]
            turns[-1] = (speaker, f"{text} {event.text}")
        else:
            turns.append((event.speaker, event.text))
        previous = event
    return turns
