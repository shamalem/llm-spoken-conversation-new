"""Audit independent listener decisions, excluding forced waits after questions."""

import argparse
import json
from pathlib import Path

import pandas as pd

from analysis.a5_audit import metrics
from generation.cleaning import LABELS
from generation.sampling import load_dev_ids, load_target_ids


def decisions(d):
    counts = {s: {"opportunities": 0, "chosen": 0, "spoken": 0, "resumed": 0} for s in LABELS}
    pending = False
    events = d["events"]
    for step in d["steps"]:
        holder = step["holder_before"]
        if holder and not pending:
            other = next(s for s in LABELS if s != holder)
            r = counts[other]
            r["opportunities"] += 1
            r["chosen"] += int(step["actions"][other] == "backchannel")
            for i in step["events"]:
                if events[i]["kind"] != "backchannel":
                    continue
                assert events[i]["speaker"] == other and step["actions"][other] == "backchannel"
                r["spoken"] += 1
                if (
                    0 < i < len(events) - 1
                    and events[i - 1]["speaker"] == events[i + 1]["speaker"] == holder
                    and events[i - 1]["floor_id"]
                    == events[i]["floor_id"]
                    == events[i + 1]["floor_id"]
                ):
                    r["resumed"] += 1
        pending = "question_handoff" in step or step["resolution"] == "response_unspoken"
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--production", action="store_true")
    args = parser.parse_args()
    ids = load_target_ids() if args.production else load_dev_ids()
    base = args.root / "production" if args.production else args.root / "pilots" / "a5"
    rows = []
    actions = []
    for variant in ("A", "B"):
        folder = base / ("mixed-" + variant) / "C5-P1"
        m = json.loads((folder / "run_manifest.meta").read_text("utf8"))
        assert m["identity"]["decoding"]["decision_protocol"] == "mixed-" + variant
        assert {int(f.stem) for f in folder.glob("*.json")} == set(ids)
        for c in ids:
            d = json.loads((folder / f"{c}.json").read_text("utf8"))
            assert d["conversation_no"] == c and d["run_id"] == m["run_id"]
            assert [d["models"][s] for s in LABELS] == [
                "allenai/Olmo-3-7B-Instruct",
                "Qwen/Qwen3.5-9B",
            ]
            result = metrics(d)
            counts = decisions(d)
            assert sum(r["spoken"] for r in counts.values()) == result["signals"]
            if variant == "A":
                assert not any(r["chosen"] for r in counts.values())
            trace = args.root / "generation_raw" / m["run_id"] / f"{c}.jsonl"
            raw = (
                [json.loads(line) for line in trace.read_text("utf8").splitlines()]
                if trace.exists()
                else []
            )
            assert len(raw) >= len(d["events"]) - d["seed_turns"]
            rows.append({"variant": variant, **result, "attempts": len(raw)})
            for s, r in counts.items():
                actions.append(
                    {"variant": variant, "target_id": c, "listener": d["models"][s], **r}
                )
    args.out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows).to_csv(args.out / "calls.csv", index=False)
    pd.DataFrame(actions).to_csv(args.out / "listener.csv", index=False)
    print(pd.DataFrame(actions).drop(columns="target_id").groupby(["variant", "listener"]).sum())


if __name__ == "__main__":
    main()
