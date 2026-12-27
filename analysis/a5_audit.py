"""Summarize listener opportunities and observable contributions."""

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from analysis.backchannel_positions import classify_turn
from generation.a5.floor import Event, transcript
from generation.cleaning import LABELS
from generation.sampling import load_dev_ids, load_target_ids


def metrics(record):
    events = [Event(**e) for e in record["events"]]
    turns = transcript(events)
    if [list(t) for t in turns] != record["turns"]:
        raise ValueError("Event replay failed")
    turns = turns[record["seed_turns"] :]
    signals = [i for i, e in enumerate(events) if e.kind == "backchannel"]
    resumed = sum(
        0 < i < len(events) - 1
        and events[i - 1].speaker == events[i + 1].speaker != events[i].speaker
        and events[i - 1].floor_id == events[i].floor_id == events[i + 1].floor_id
        and events[i - 1].kind == events[i + 1].kind == "speech"
        for i in signals
    )
    counts = Counter(s for s, _ in turns)
    return {
        "target_id": record["conversation_no"],
        "turns": len(turns),
        "words": sum(len(t.split()) for _, t in turns),
        "ending": record["ended_by"],
        "steps": len(record["steps"]),
        "fewer_than_five": int(len(turns) < 5),
        "minority_turns": min(counts[s] for s in LABELS),
        "signals": len(signals),
        "resumed": resumed,
        "lexical_standalone": sum(classify_turn(t) == "standalone" for _, t in turns),
        "questions": sum("question_handoff" in t for t in record["steps"]),
        "repeats": len(turns) - len({t for _, t in turns}),
        **record["quality_counters"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", action="append", required=True)
    parser.add_argument("--production", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ids = set(load_target_ids() if args.production else load_dev_ids())
    rows = []
    for spec in args.dataset:
        name, path = spec.split("=", 1)
        folder = Path(path) / "C5-P1"
        manifest = json.loads((folder / "run_manifest.meta").read_text("utf8"))
        if {int(p.stem) for p in folder.glob("*.json")} != ids:
            raise ValueError(f"Incomplete {name}")
        for c in sorted(ids):
            d = json.loads((folder / f"{c}.json").read_text("utf8"))
            if d["conversation_no"] != c or d["run_id"] != manifest["run_id"]:
                raise ValueError(f"Mixed run {name} {c}")
            rows.append({"variant": name, **metrics(d)})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data = pd.DataFrame(rows)
    data.to_csv(args.out, index=False)
    print(data.groupby("variant").sum(numeric_only=True).drop(columns="target_id").T)


if __name__ == "__main__":
    main()
