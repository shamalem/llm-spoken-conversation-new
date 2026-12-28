"""OLMo Base C3-P1. Two independent persona views with C2 line stopping."""

import functools
import hashlib
from pathlib import Path

from generation.base_c2 import MODEL, REV, complete
from generation.cleaning import LABELS
from generation.run_context import bind_run
from generation.runner import (
    add_turnwise_args,
    base_parser,
    prepare_job,
    run_turnwise_job,
    turnwise_decoding,
)
from prompts.templates import build_agent


def build(speaker, a, b, topic, sb_prompt, history, cno):
    me, partner = (a, b) if speaker == a.label else (b, a)
    system = build_agent(
        "P1", me, partner, topic, sb_prompt, history, max_turns=40, conversation_no=cno
    )[0]["content"]
    head, sep, status = system.partition(
        "Reply with only what you say next, as a single spoken turn"
    )
    if not sep or speaker not in LABELS:
        raise ValueError("Unexpected P1 format")
    status = status.partition("no speaker label.")[2].strip()
    lines = [f"{s}: {' '.join(t.split())}" for s, t in history]
    return "\n".join(
        [head.rstrip(), f"You are {speaker}.", status, "Transcript:", *lines, speaker + ":"]
    )


def main():
    parser = base_parser(__doc__)
    add_turnwise_args(parser)
    parser.set_defaults(prompt="P1", revision=REV, device="cuda:0", out_root="_private/base-c3-v2")
    args = parser.parse_args()
    if (args.prompt, args.revision, args.max_turns) != ("P1", REV, 40):
        parser.error("This adapter requires the frozen Base revision and P1 with 40 turns")
    job = prepare_job("C3", args)
    if job.input_hash != "b6c743a7e596a438c9fbe6c2bc36815249bf9fa7f99f3468c7a7daa17af1a18f":
        raise ValueError("Metadata differs from original run")
    for cno in job.target_ids:
        from generation.turnwise import SEED_TURNS

        build(LABELS[0], *job.speakers(cno), list(SEED_TURNS), cno)
    if args.preflight_only:
        return
    bind_run(
        job,
        args,
        dict.fromkeys(LABELS, MODEL),
        dict(
            turnwise_decoding(args),
            adapter="plain-transcript-line-v2",
            view_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        ),
    )
    if not job.todo:
        return
    from generation.model_utils import chat, load_model

    model, tok = load_model(MODEL, args.device, revision=REV, plain=True, precision=args.precision)
    engine = functools.partial(complete, functools.partial(chat, model, tok))
    run_turnwise_job(
        job,
        args,
        engines=dict.fromkeys(LABELS, engine),
        build_messages=build,
        model_info={"models": dict.fromkeys(LABELS, MODEL)},
    )


if __name__ == "__main__":
    main()
