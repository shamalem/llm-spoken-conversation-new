"""Choose a floor action separately from generating its audible words."""

from __future__ import annotations

import json

from generation.a5.floor import OPTIONS, Action, Event
from generation.cleaning import LABELS, clean_single_turn, looks_like_closing, strip_meta_artifacts
from prompts.templates import Persona, _p1_style, _peer_guard, _topic_clause

ACTION_GUIDANCE = {
    "wait": "leave the floor open and say nothing",
    "take": "try to take the floor for a real turn, such as a reply, question, or new point",
    "hangup": "end the call if you wish, even now",
    "continue": "speak while you have the floor, by answering a question or continuing your thought",
    "yield": "stop speaking and release the floor so your partner can respond",
    "listen": "say nothing and let your partner keep speaking",
    "backchannel": "give a brief sign you are following, without answering or taking the floor",
    "answer": "respond directly, even with a single word",
    "clarify": "ask for clarification of the question",
    "pass": "say you are unsure or prefer to move on, then let the conversation continue",
}
SPEECH_GUIDANCE = {
    "take": "Add one relevant point or ask one question. Leave room for the other person.",
    "continue": "Say the next short part of your own thought. Stay with the point you were making.",
    "backchannel": "Give just a brief acknowledgment. Avoid a new point or a question.",
    "answer": "Answer your partner's most recent question directly. A short answer is fine.",
    "clarify": "Ask a short clarifying question.",
    "pass": "Briefly say why you cannot answer that question or would rather move on.",
    "goodbye": "Wrap up this phone call in one short sentence with a friendly spoken farewell.",
    "return_goodbye": "Respond naturally to your partner's farewell and say goodbye in one short sentence.",
}


def context_for(
    me: Persona, topic: str, sb_prompt: str, events: tuple[Event, ...]
) -> tuple[str, str]:
    system = (
        f"You are {me.describe()} on a telephone call with an ordinary stranger you just met. "
        f"{me.card_first_person()} {_topic_clause(topic, sb_prompt, 'P1')} "
        f"{_p1_style()} {_peer_guard()} "
        "Speak only for yourself, one thought at a time. Keep your own facts consistent with "
        "what you have already said. Treat only Partner lines as things your partner has said. "
        "A spoken question passes the floor to the other caller so they can answer."
    )
    spoken = "\n".join(
        f"{'You' if event.speaker == me.label else 'Partner'}: "
        f"{json.dumps(event.text, ensure_ascii=False)}"
        for event in events
    )
    return system, "Full conversation so far:\n" + (spoken or "(The phone just connected.)")


def decision_prompt(
    context: tuple[str, str], role: str, idle: int, choices=None
) -> list[dict[str, str]]:
    system, spoken = context
    options = "\n".join(
        f"{letter}. {action.upper()} — {ACTION_GUIDANCE[action]}."
        for letter, action in zip("ABCD", choices or OPTIONS[role], strict=False)
    )
    floor = {
        "open": "The floor is open.",
        "speaker": "You hold the floor.",
        "listener": "Your partner holds the floor.",
        "respond": "Your partner just asked you a question. You have the floor to respond.",
    }
    return [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": (
                f"{spoken}\n\nCurrent situation: {floor[role]} Quiet intervals: {idle}.\n"
                f"Choose what you want to do now. Answer with just the option letter.\n{options}\n"
                "Your choice:"
            ),
        },
    ]


def choose_action(
    model, processor, messages, role: str, temperature: float, choices=None
) -> Action:
    """Sample only from the one-token letters representing legal actions."""
    choice = select_option(
        model, processor, messages, choices or OPTIONS[role], temperature=temperature
    )
    return Action(choice)


def select_option(model, processor, messages, options, *, temperature: float | None = None) -> str:
    import torch

    tokenizer = getattr(processor, "tokenizer", processor)
    choices = {}
    for letter, action in zip("ABCD", options, strict=False):
        ids = tokenizer.encode(letter, add_special_tokens=False)
        if len(ids) != 1 or ids[0] in choices:
            raise ValueError(f"Expected a distinct single token for decision letter {letter}.")
        choices[ids[0]] = action
    template = (
        {"enable_thinking": False}
        if getattr(model, "_conversation_family", "") in ("qwen3_5", "gemma4")
        else {}
    )
    if getattr(processor, "chat_template", None):
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            **template,
        )
    else:
        from generation.model_utils import _vicuna_format

        inputs = processor(_vicuna_format(messages), return_tensors="pt")
    inputs = {key: value.to(model.device) for key, value in inputs.items()}
    sampling = (
        {"do_sample": True, "temperature": temperature, "top_k": 0, "top_p": 1.0}
        if temperature is not None
        else {"do_sample": False}
    )
    with torch.inference_mode():
        result = model.generate(
            **inputs,
            max_new_tokens=1,
            **sampling,
            prefix_allowed_tokens_fn=lambda *_: list(choices),
            pad_token_id=tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id,
        )
    return choices[int(result[0, -1])]


def consistent_reply(model, processor, context: tuple[str, str], text: str) -> bool:
    persona, spoken = context
    messages = [
        {
            "role": "system",
            "content": (
                "Check whether a caller contradicts their own earlier statements or persona. "
                "Only reject an explicit contradiction. New facts and different wording are allowed."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Caller background:\n{persona}\n\n{spoken}\n\n"
                f"Proposed next words for You: {json.dumps(text, ensure_ascii=False)}\n"
                "A. Consistent or unclear. B. Explicit contradiction. Answer with just A or B."
            ),
        },
    ]
    return (
        select_option(model, processor, messages, ("consistent", "contradiction")) == "consistent"
    )


def speak_words(
    engine,
    context: tuple[str, str],
    action: str,
    decoding: dict,
    counters: dict,
    *,
    check=None,
    brief=False,
) -> str:
    system, spoken = context
    for attempt in range(2):
        correction = (
            " Give only words you would say aloud and keep your previous details consistent."
            if attempt
            else ""
        )
        guidance = SPEECH_GUIDANCE[action]
        if brief and action == "backchannel":
            guidance = "You are still listening. Make just a one or two word sound of acknowledgment. No opinion, fact, answer, or question."
        elif brief and action in ("take", "continue", "answer"):
            guidance += " Use a single short spoken clause. Avoid repeating earlier points."
        prompt = (
            f"{spoken}\n\n{guidance} Reply with only your spoken words, "
            f"without a speaker label or an action name.{correction}"
        )
        reply, info = engine(
            [{"role": "system", "content": system}, {"role": "user", "content": prompt}], **decoding
        )
        counters["cap_hits"] += int(info["hit_token_cap"])
        text, multiple = clean_single_turn(reply, LABELS)
        text = strip_meta_artifacts(text)
        valid = bool(text) and not multiple
        if action == "backchannel":
            valid = valid and "?" not in text and (not brief or len(text.split()) <= 2)
        elif action in ("goodbye", "return_goodbye"):
            valid = valid and looks_like_closing(text) and "?" not in text
        elif valid and check is not None and not check(text):
            counters["contradiction_rejections"] += 1
            valid = False
        if valid:
            return text
        counters["speech_retries"] += int(attempt == 0)
    counters["unspoken_actions"] += 1
    return ""
