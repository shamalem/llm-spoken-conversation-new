"""Regression tests for A5 coordination without model weights."""

import pytest

from generation.a5.agent import choose_action, context_for, decision_prompt, speak_words
from generation.a5.floor import Action, Event, simulate, transcript
from generation.cleaning import LABELS
from prompts.templates import Persona, assign_cards

A, B = LABELS


def test_listener_can_acknowledge_while_waiting_to_take_floor():
    decisions = iter(
        [Action("take", "So"), Action("wait"), Action("continue", "anyway"), Action("take")]
    )
    events, trace, _ = simulate(
        lambda *_: next(decisions),
        seed=1,
        max_steps=2,
        max_idle=3,
        feedback=lambda *_: Action("backchannel", "Uh-huh."),
    )
    assert [event.speaker for event in events] == [A, B, A]
    assert len({event.floor_id for event in events}) == 1
    assert trace[-1]["resolution"] == "bid_deferred"
    assert trace[-1]["feedback"] == "backchannel"


def test_question_does_not_trigger_listener_signal():
    decisions = iter([Action("take", "How?"), Action("wait"), Action("answer", "Like this.")])
    events, _, _ = simulate(
        lambda *_: next(decisions),
        seed=1,
        max_steps=2,
        max_idle=3,
        feedback=lambda *_: pytest.fail("unwanted feedback"),
    )
    assert transcript(events) == [(A, "How?"), (B, "Like this.")]


def run(*pairs, max_idle=3):
    choices = dict(zip(LABELS, map(iter, zip(*pairs, strict=True)), strict=True))
    return simulate(
        lambda speaker, *_: next(choices[speaker]),
        seed=123,
        max_steps=len(pairs),
        max_idle=max_idle,
    )


def test_backchannel_keeps_floor_and_deferred_bid_never_becomes_speech():
    events, steps, ending = run(
        (Action("take", "I grew up there,"), Action("wait")),
        (Action("continue", "near the big pond."), Action("backchannel", "Uh-huh.")),
        (Action("continue", "We went there most days."), Action("take", "This is private.")),
        (Action("yield"), Action("take", "Did you swim there?")),
        (Action("answer", "Sometimes."), Action("listen")),
        (Action("hangup"), Action("listen")),
    )
    assert ending == "agent_hangup"
    assert [step["resolution"] for step in steps] == [
        "claimed",
        "held",
        "bid_deferred",
        "claimed",
        "answer",
        "hangup",
    ]
    assert [event.floor_id for event in events] == [0, 0, 0, 0, 1, 2]
    assert [event.kind for event in events] == [
        "speech",
        "backchannel",
        "speech",
        "speech",
        "speech",
        "speech",
    ]
    assert transcript(events) == [
        (A, "I grew up there,"),
        (B, "Uh-huh."),
        (A, "near the big pond. We went there most days."),
        (B, "Did you swim there?"),
        (A, "Sometimes."),
    ]


def test_spoken_question_cuts_off_chunk_and_passes_floor_to_answerer():
    events, steps, _ = run(
        (Action("take", "Do you have a dog? I can tell you about mine."), Action("wait")),
        (Action("listen"), Action("answer", "Yes, an older rescue.")),
    )
    assert steps[0]["question_handoff"] == {"from": A, "to": B}
    assert steps[0]["holder_after"] == steps[1]["holder_before"] == B
    assert transcript(events) == [(A, "Do you have a dog?"), (B, "Yes, an older rescue.")]
    assert [event.floor_id for event in events] == [0, 1]


def test_question_handoff_does_not_emit_a_bid_made_before_the_question():
    events, steps, _ = run(
        (Action("take", "I have a dog."), Action("wait")),
        (Action("continue", "What about you?"), Action("take", "An earlier point.")),
        (Action("listen"), Action("answer", "I have a cat.")),
    )
    assert steps[1]["resolution"] == "bid_deferred"
    assert steps[1]["question_handoff"] == {"from": A, "to": B}
    assert transcript(events) == [(A, "I have a dog. What about you?"), (B, "I have a cat.")]


def test_acknowledgments_and_losing_bids_cannot_trigger_question_handoff():
    events, steps, _ = run(
        (Action("take", "I usually have cats."), Action("take", "Can I jump in?")),
        (Action("continue", "I grew up with them."), Action("backchannel", "Really?")),
    )
    assert all("question_handoff" not in step for step in steps)
    assert steps[-1]["holder_after"] == A
    assert "Can I jump in?" not in [event.text for event in events]


def test_question_recipient_can_pass_aloud_and_asker_waits():
    calls = []

    def decide(speaker, role, *_):
        calls.append((speaker, role))
        if role == "respond":
            return Action("pass", "I’d rather not say.")
        return Action("take", "Where do you live?") if speaker == A else Action("wait")

    events, trace, _ = simulate(decide, seed=1, max_steps=2, max_idle=3)
    assert calls == [(A, "open"), (B, "open"), (B, "respond")]
    assert trace[1]["actions"] == {A: "listen", B: "pass"}
    assert transcript(events) == [(A, "Where do you live?"), (B, "I’d rather not say.")]


def test_listener_gets_floor_after_two_deferred_bids():
    events, trace, _ = run(
        (Action("take", "I drive downtown."), Action("wait")),
        (Action("continue", "It takes an hour."), Action("take", "Earlier bid.")),
        (Action("continue", "Traffic is tough."), Action("take", "Another bid.")),
        (Action("listen"), Action("continue", "I take the train.")),
    )
    assert trace[1]["resolution"] == "bid_deferred"
    assert trace[2]["resolution"] == "repeated_bid_handoff"
    assert trace[2]["holder_after"] == trace[3]["holder_before"] == B
    assert transcript(events) == [
        (A, "I drive downtown. It takes an hour. Traffic is tough."),
        (B, "I take the train."),
    ]


def test_rejects_contradiction_before_it_enters_the_dialogue():
    replies = iter(["I've never had a dog.", "I used to have a collie."])
    counters = {
        "cap_hits": 0,
        "speech_retries": 0,
        "unspoken_actions": 0,
        "contradiction_rejections": 0,
    }

    def engine(*_args, **_kwargs):
        return next(replies), {"hit_token_cap": False}

    text = speak_words(
        engine,
        ("You used to own a dog.", ""),
        "continue",
        {},
        counters,
        check=lambda proposal: "never" not in proposal,
    )
    assert text == "I used to have a collie."
    assert counters["contradiction_rejections"] == counters["speech_retries"] == 1


def test_gpu_speech_path_generates_and_records_a_reciprocal_goodbye():
    seen = []

    def speak(speaker, action, prefix):
        seen.append((speaker, action, len(prefix)))
        return "Nice talking to you. Bye." if speaker == A else "You too. Take care."

    events, trace, ending = simulate(
        lambda speaker, *_: Action("hangup" if speaker == A else "wait"),
        seed=1,
        max_steps=1,
        max_idle=3,
        speak=speak,
    )
    assert seen == [(A, "goodbye", 0), (B, "return_goodbye", 1)]
    assert trace[0]["events"] == [0, 1]
    assert ending == "agent_hangup" and len(events) == 2


def test_both_agents_act_on_the_same_prefix_and_losing_bid_is_private():
    seen = []

    def choose(speaker, role, events, idle):
        seen.append((role, events, idle))
        return Action("take", f"{speaker} speaks.")

    events, trace, ending = simulate(choose, seed=123, max_steps=1, max_idle=3)
    again = simulate(choose, seed=123, max_steps=1, max_idle=3)
    assert seen[:2] == [("open", (), 0)] * 2
    assert trace[0]["resolution"] == "competing_bids"
    assert trace[0]["events"] == [0]
    assert len(events) == 1 and events[0].speaker == trace[0]["holder_after"]
    assert (events, trace, ending) == again


def test_agents_can_both_stay_quiet_and_the_same_speaker_can_reclaim():
    events, trace, ending = run(
        (Action("take", "So I went home."), Action("wait")),
        (Action("yield"), Action("listen")),
        (Action("take", "Oh, one more thing."), Action("wait")),
        (Action("yield"), Action("listen")),
        (Action("wait"), Action("wait")),
        max_idle=2,
    )
    assert [event.speaker for event in events] == [A, A]
    assert [event.floor_id for event in events] == [0, 1]
    assert trace[-1]["holder_after"] is None
    assert ending == "idle_limit"


@pytest.mark.parametrize(
    ("topic", "instruction"),
    [("Pets", "Find out what pets they have."), ("Weather", "Compare the weather where you live.")],
)
def test_topic_instructions_and_full_conversation_with_role_specific_options(topic, instruction):
    me = Persona(A, "man", 50, "college")
    partner = Persona(B, "woman", 33, "high school")
    assign_cards(me, partner, 2121)
    events = (
        Event(B, "Hello there.", "speech", 0),
        Event(A, "Hi! How are you?", "speech", 1),
        Event(B, "Pretty well.", "speech", 2),
        Event(B, "How about you?", "speech", 2),
    )
    context = context_for(me, topic, instruction, events)
    system, user = decision_prompt(context, "listener", 0)
    assert me.card_first_person() in system["content"]
    assert partner.card_first_person() not in system["content"]
    assert instruction in system["content"]
    assert "Private facts about you" not in system["content"]
    assert user["content"].splitlines()[:5] == [
        "Full conversation so far:",
        'Partner: "Hello there."',
        'You: "Hi! How are you?"',
        'Partner: "Pretty well."',
        'Partner: "How about you?"',
    ]
    assert "Your partner holds the floor." in user["content"]
    assert "A. LISTEN — say nothing" in user["content"]
    assert "B. BACKCHANNEL — give a brief sign" in user["content"]
    assert "C. TAKE — try to take the floor for a real turn" in user["content"]
    assert "CONTINUE" not in user["content"]

    _, speaker = decision_prompt(context, "speaker", 0)
    assert "You hold the floor." in speaker["content"]
    assert (
        "A. CONTINUE — speak while you have the floor, by answering a question"
        in speaker["content"]
    )
    assert "B. YIELD — stop speaking and release the floor" in speaker["content"]


def test_only_successful_bid_generates_words():
    generated = []

    def speak(speaker, action, events):
        generated.append((speaker, action, events))
        return "I have a dog."

    events, trace, _ = simulate(
        lambda *_: Action("take"), seed=5, max_steps=1, max_idle=3, speak=speak
    )
    chosen = trace[0]["holder_after"]
    assert generated == [(chosen, "take", ())]
    assert transcript(events) == [(chosen, "I have a dog.")]


@pytest.mark.parametrize(
    ("a_action", "b_action", "owner", "resolution"),
    [
        ("wait", "wait", None, "quiet"),
        ("wait", "take", B, "claimed"),
        ("wait", "hangup", None, "hangup"),
        ("take", "wait", A, "claimed"),
        ("take", "take", A, "competing_bids"),
        ("take", "hangup", None, "hangup"),
        ("hangup", "wait", None, "hangup"),
        ("hangup", "take", None, "hangup"),
        ("hangup", "hangup", None, "hangup"),
    ],
)
def test_open_floor_action_pairs(a_action, b_action, owner, resolution):
    events, steps, _ = run((Action(a_action, "A words"), Action(b_action, "B words")))
    assert steps[0]["resolution"] == resolution
    assert steps[0]["holder_after"] == owner
    assert [event.speaker for event in events] == ([owner] if owner else [])


@pytest.mark.parametrize(
    ("speaker_action", "listener_action", "owner", "audible", "resolution"),
    [
        ("continue", "listen", A, (A,), "held"),
        ("continue", "backchannel", A, (B, A), "held"),
        ("continue", "take", A, (A,), "bid_deferred"),
        ("continue", "hangup", None, (), "hangup"),
        ("yield", "listen", None, (), "yielded"),
        ("yield", "backchannel", None, (B,), "yielded"),
        ("yield", "take", B, (B,), "claimed"),
        ("yield", "hangup", None, (), "hangup"),
        ("hangup", "listen", None, (), "hangup"),
        ("hangup", "backchannel", None, (), "hangup"),
        ("hangup", "take", None, (), "hangup"),
        ("hangup", "hangup", None, (), "hangup"),
    ],
)
def test_occupied_floor_action_pairs(speaker_action, listener_action, owner, audible, resolution):
    events, steps, _ = run(
        (Action("take", "Opening."), Action("wait")),
        (Action(speaker_action, "A words"), Action(listener_action, "B words")),
    )
    assert steps[1]["resolution"] == resolution
    assert steps[1]["holder_after"] == owner
    assert tuple(event.speaker for event in events[1:]) == audible


def test_action_unavailable_for_current_role_is_rejected():
    events, trace, ending = run((Action("yield"), Action("take", "Unsaid.")))
    assert trace[0]["actions"] == {A: "invalid", B: "take"}
    assert ending == "invalid_action"
    assert events == []


def test_speech_failure_is_logged_and_does_not_crash():
    choices = iter((Action("take"), Action("wait"), Action("continue"), Action("listen")))
    _, steps, ending = simulate(
        lambda *_: next(choices), seed=5, max_steps=2, max_idle=2, speak=lambda *_: ""
    )
    assert all(step["unspoken"] == [A] for step in steps)
    assert ending == "idle_limit"


def test_open_floor_model_generation_can_only_emit_allowed_choice_tokens():
    torch = pytest.importorskip("torch")

    class Processor:
        chat_template = "template"
        pad_token_id = None
        eos_token_id = 0

        def encode(self, letter, **kwargs):
            return [ord(letter)]

        def apply_chat_template(self, messages, **kwargs):
            return {"input_ids": torch.tensor([[42]])}

    class Model:
        device = torch.device("cpu")

        def generate(self, input_ids, **kwargs):
            allowed = kwargs["prefix_allowed_tokens_fn"](0, input_ids)
            assert allowed == [ord("A"), ord("B"), ord("C")]
            assert kwargs["max_new_tokens"] == 1
            return torch.tensor([[42, ord("B")]])

    assert choose_action(Model(), Processor(), [], "open", 0.8) == Action("take")


def test_question_is_retried_for_backchannel_without_word_limit():
    replies = iter(["What breed?", "Yeah, I see what you mean."])
    counters = {"cap_hits": 0, "speech_retries": 0, "unspoken_actions": 0}

    def engine(*_args, **_kwargs):
        return next(replies), {"hit_token_cap": False}

    text = speak_words(
        engine, ("You are a caller.", "Partner: I have a dog."), "backchannel", {}, counters
    )
    assert text == "Yeah, I see what you mean."
    assert counters == {"cap_hits": 0, "speech_retries": 1, "unspoken_actions": 0}
