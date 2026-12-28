"""Run the A5 incremental-listening prototype or its weight-free scripted demo."""

from __future__ import annotations

import dataclasses
import functools
import hashlib
from pathlib import Path

from generation.a5.agent import (
    choose_action,
    consistent_reply,
    context_for,
    decision_prompt,
    speak_words,
)
from generation.a5.floor import OPTIONS, Action, simulate, transcript
from generation.cleaning import LABELS
from generation.config import TURNWISE
from generation.run_context import ROOT, bind_run, seed_conversation, traced_engine
from generation.runner import base_parser, prepare_job
from generation.sampling import load_dev_ids
from generation.turnwise import SEED_TURNS


def demo():
    a, b = LABELS
    choices = {
        a: iter(
            [
                Action("take", "We moved out there when I was ten,"),
                Action("continue", "and my dad still commuted into town."),
                Action("continue", "We barely saw him until dinner."),
                Action("yield"),
                Action("answer", "At first, no. It grew on me."),
                Action("yield"),
                Action("take", "You too. Bye."),
                Action("hangup"),
            ]
        ),
        b: iter(
            [
                Action("wait"),
                Action("backchannel", "Mm-hm."),
                Action("take", "Where was that?"),
                Action("take", "Did you like living there?"),
                Action("take", "Anyway, I should go. Nice talking to you."),
                Action("yield"),
                Action("listen"),
            ]
        ),
    }
    events, trace, ending = simulate(
        lambda speaker, *_: next(choices[speaker]), seed=0, max_steps=8, max_idle=3
    )
    print("Scripted A5 conversation")
    for speaker, text in transcript(events):
        print(f"{speaker}: {text}")
    print()
    for step in trace:
        actions = ", ".join(f"{speaker}={action}" for speaker, action in step["actions"].items())
        handoff = step.get("question_handoff")
        outcome = step["resolution"]
        if handoff:
            outcome += f", question passes floor to {handoff['to']}"
        print(f"Step {step['step']}  {actions}  [{outcome}]")
    print(f"Ended by {ending}")


def main(argv: list[str] | None = None) -> None:
    parser = base_parser(__doc__)
    parser.set_defaults(prompt="P1", out_root=str(ROOT / "_private" / "pilots" / "a5"))
    parser.add_argument(
        "--demo", action="store_true", help="show a scripted dialogue without weights"
    )
    parser.add_argument("--model", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--max-steps", type=int, default=80)
    parser.add_argument("--separate-feedback", action="store_true")
    parser.add_argument(
        "--brief-feedback",
        action="store_true",
        help="Separate feedback, with at most one short receipt per floor.",
    )
    parser.add_argument("--max-idle", type=int, default=3)
    parser.add_argument("--max-speech-tokens", "--max-action-tokens", type=int, default=512)
    parser.add_argument(
        "--seed-greeting",
        action="store_true",
        help="start with C3's scripted greeting for comparison",
    )
    parser.add_argument("--mixed", choices=["A", "B"])
    args = parser.parse_args(argv)
    if args.mixed:
        if args.separate_feedback or args.brief_feedback:
            parser.error("Mixed runs use independent simultaneous decisions")
        args.model = "allenai/Olmo-3-7B-Instruct"
        args.revision = "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc"
        args.revision_b = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
        args.seed_greeting = True
        args.out_root = str(Path(args.out_root) / ("mixed-" + args.mixed))
    if args.brief_feedback:
        args.separate_feedback = True
    if args.demo:
        demo()
        return
    if args.prompt != "P1":
        parser.error("The A5 prototype uses P1 only.")
    if min(args.max_steps, args.max_idle, args.max_speech_tokens) < 1 or args.n < 0:
        parser.error("Step, idle and token limits must be positive, and --n must be nonnegative.")
    if not args.ids and not args.n:
        args.ids = str(load_dev_ids()[0])
    job = prepare_job("C5", args)
    if args.preflight_only:
        print("A5 corpus and ID preflight passed.")
        return

    models = dict.fromkeys(LABELS, args.model)
    if args.mixed:
        models[LABELS[1]] = "Qwen/Qwen3.5-9B"
    decoding = {
        "max_new_tokens": args.max_speech_tokens,
        "min_new_tokens": 0,
        "temperature": TURNWISE.temperature,
        "top_p": TURNWISE.top_p,
    }
    # A5 lives in a subpackage so additions here don't invalidate C1–C4 run manifests.
    fingerprint = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        fingerprint.update(path.name.encode())
        fingerprint.update(path.read_bytes().replace(b"\r\n", b"\n"))
    settings = {
        **decoding,
        "decision_protocol": "separate_feedback_v1"
        if args.separate_feedback
        else "reserved_answers_fair_bids_checked_speech",
        "max_steps": args.max_steps,
        "max_idle": args.max_idle,
        "seed_greeting": args.seed_greeting,
        "a5_source_sha256": fingerprint.hexdigest(),
    }
    if args.brief_feedback:
        settings["decision_protocol"] = "separate_feedback_v2"
    if args.mixed:
        settings["decision_protocol"] = "mixed-" + args.mixed
    resolved = bind_run(job, args, models, settings)
    if not job.todo:
        return
    from generation.model_utils import chat, load_model

    model, processor = load_model(
        args.model,
        device=args.device,
        revision=resolved[LABELS[0]]["revision"],
        precision=args.precision,
    )
    pairs = dict.fromkeys(LABELS, (model, processor))
    if args.mixed:
        pairs[LABELS[1]] = load_model(
            models[LABELS[1]],
            device=args.device,
            revision=resolved[LABELS[1]]["revision"],
            precision=args.precision,
        )

    for cno in job.todo:
        seed = seed_conversation(job, args, cno)
        a, b, topic, sb_prompt = job.speakers(cno)
        engines = {
            speaker: traced_engine(functools.partial(chat, *pairs[speaker]), job, cno, speaker)
            for speaker in LABELS
        }
        counters = {
            "cap_hits": 0,
            "speech_retries": 0,
            "unspoken_actions": 0,
            "contradiction_rejections": 0,
        }
        personas = {a.label: a, b.label: b}

        def decide(
            speaker, role, events, idle, personas=personas, topic=topic, sb_prompt=sb_prompt
        ):
            context = context_for(personas[speaker], topic, sb_prompt, events)
            model, processor = pairs[speaker]
            choices = OPTIONS[role]
            if args.mixed == "A" and role == "listener":
                choices = ("listen", "take", "hangup")
            if args.separate_feedback:
                choices = tuple(x for x in choices if x != "backchannel")
                if any(
                    len({e.floor_id for e in events if e.speaker == s and e.kind == "speech"}) < 3
                    for s in LABELS
                ):
                    choices = tuple(x for x in choices if x != "hangup")
            return choose_action(
                model,
                processor,
                decision_prompt(context, role, idle, choices),
                role,
                TURNWISE.temperature,
                choices,
            )

        def feedback(
            speaker, role, events, idle, personas=personas, topic=topic, sb_prompt=sb_prompt
        ):
            system, spoken = context_for(personas[speaker], topic, sb_prompt, events)
            if args.brief_feedback and any(
                e.kind == "backchannel" and e.floor_id == events[-1].floor_id for e in events
            ):
                return Action("listen")
            choices = ("listen", "backchannel")
            context = (
                system,
                spoken
                + "\nYour partner is continuing. Decide whether a quiet signal of understanding fits here. Stay silent if it would interrupt or repeat your last signal.",
            )
            return choose_action(
                model,
                processor,
                decision_prompt(context, role, idle, choices),
                role,
                TURNWISE.temperature,
                choices,
            )

        def speak(
            speaker,
            action,
            events,
            personas=personas,
            topic=topic,
            sb_prompt=sb_prompt,
            engines=engines,
            counters=counters,
        ):
            context = context_for(personas[speaker], topic, sb_prompt, events)
            check = (
                functools.partial(consistent_reply, *pairs[speaker], context)
                if any(event.speaker == speaker and event.kind == "speech" for event in events)
                else None
            )
            return speak_words(
                engines[speaker],
                context,
                action,
                decoding,
                counters,
                check=check,
                brief=args.brief_feedback,
            )

        events, trace, ending = simulate(
            decide,
            seed=seed,
            max_steps=args.max_steps,
            max_idle=args.max_idle,
            seed_greeting=args.seed_greeting,
            speak=speak,
            feedback=feedback if args.separate_feedback else None,
        )
        turns = transcript(events)
        job.save(
            cno,
            {
                "condition": job.condition,
                "architecture": "C5",
                "prompt_level": "P1",
                "models": models,
                "conversation_no": cno,
                "topic": topic,
                "turns": turns,
                "n_turns": len(turns),
                "seed_turns": len(SEED_TURNS) if args.seed_greeting else 0,
                "events": [dataclasses.asdict(event) for event in events],
                "steps": trace,
                "ended_by": ending,
                "quality_counters": counters,
                "decoding": settings,
                "conversation_seed": seed,
            },
        )
        print(f"  saved {cno}  turns={len(turns)}  steps={len(trace)}  ended_by={ending}")


if __name__ == "__main__":
    main()
