"""OLMo Base C2-P1, single writer completing one transcript line per step."""

import functools
import re

from generation.cleaning import LABELS
from generation.run_context import bind_run
from generation.runner import (
    add_turnwise_args,
    base_parser,
    prepare_job,
    run_turnwise_job,
    turnwise_decoding,
)
from prompts.templates import build_c2, render_transcript

MODEL = "allenai/Olmo-3-1025-7B"
REV = "a81bae42db3975be1671e27b9c9a56da1a9f980f"
MARK = re.compile(r"[\r\n]|(?<!\w)(?:(?i:participant|speaker)[ _-]?[AaBb]|[AB])[ \t]*:")


def boundary(text):
    return MARK.search(text)


def build(speaker, a, b, topic, sb_prompt, history, cno):
    prompt = build_c2(
        "P1", a, b, topic, sb_prompt, history, speaker, max_turns=40, conversation_no=cno
    )[0]["content"]
    head, sep, tail = prompt.rpartition("Conversation so far:\n")
    remaining = tail.removeprefix(render_transcript(history)).strip().splitlines()
    if not sep or not remaining[-1].startswith("Write ONLY"):
        raise ValueError("Unexpected P1 format")
    status = " ".join(remaining[:-1])
    lines = [f"{s}: {' '.join(t.split())}" for s, t in history]
    return "\n".join([head.rstrip(), status, "Transcript:", *lines, speaker + ":"])


def complete(engine, prompt, **kwargs):
    text, info = engine(prompt, plain=True, **kwargs)
    match = boundary(text)
    if match:
        info["transcript_boundary"] = match.group()
        text = text[: match.start()].strip()
        info["extra_speaker"] = match.group() not in ("\r", "\n")
    return text, info


def main():
    parser = base_parser(__doc__)
    add_turnwise_args(parser)
    parser.set_defaults(prompt="P1", revision=REV, device="cuda:0", out_root="_private/base-c2-v2")
    args = parser.parse_args()
    if (args.prompt, args.revision, args.max_turns) != ("P1", REV, 40):
        parser.error("This adapter requires the frozen Base revision and P1 with 40 turns")
    job = prepare_job("C2", args)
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
        dict(turnwise_decoding(args), adapter="plain-transcript-line-v2"),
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
        model_info={"model": MODEL},
    )


if __name__ == "__main__":
    main()
