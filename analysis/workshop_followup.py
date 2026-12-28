"""Matched, conversation-level OLMo comparisons with a fixed human reference."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.backchannel_positions import analyze, classify_turn
from analysis.evaluate_generated import load_conversations, load_switchboard_reference
from generation.sampling import load_target_ids


def measures(calls):
    rows = []
    for call in calls:
        turns = [text for _, text in call["turns"]]
        rows.append(
            {
                "target_id": call["conversation_no"],
                "turns": len(turns),
                "words": np.mean([len(t.split()) for t in turns]),
                "standalone": 100 * np.mean([classify_turn(t) == "standalone" for t in turns]),
                "opener": 100 * np.mean([classify_turn(t) == "turn_opener" for t in turns]),
            }
        )
    frame = pd.DataFrame(rows).set_index("target_id", verify_integrity=True)
    if set(frame.index) != set(load_target_ids()):
        raise ValueError("Incomplete targets")
    return frame.sort_index()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ["base", "instruct", "out"]:
        p.add_argument("--" + arg, type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ref = Path("results/workshop-paired-statistics/common/olmo-qwen/per_conversation.csv")
    reference = pd.read_csv(ref)
    frames = {"Human": measures(load_switchboard_reference())}
    paths = {
        "C2": args.instruct / "C2-P1",
        "C3": args.instruct / "C3-P1",
        "Base-C2": args.base / "C2-P1",
        "Base-C3": args.base / "C3-P1",
    }
    analyze(paths, args.out)
    for name, path in paths.items():
        frame = measures(load_conversations(path))
        if name in ("C2", "C3"):
            scores = reference[reference.condition == name + "-P1"]
        else:
            scores = pd.read_csv(Path("results") / (name.lower() + "-tags.csv"))
        frame["jsd"] = scores.set_index("target_id", verify_integrity=True).jsd
        if frame.isna().any().any():
            raise ValueError(name)
        frames[name] = frame
    pd.concat(frames, names=["model"]).to_csv(args.out / "calls.csv")
    rows = []
    draws = np.random.default_rng(20261225).integers(0, 50, (10000, 50))
    for a, b in [
        ("Base-C2", "C2"),
        ("Base-C3", "C3"),
        ("Base-C3", "Base-C2"),
        ("Base-C2", "Human"),
        ("Base-C3", "Human"),
    ]:
        for metric in frames[b]:
            x, y = frames[a][metric], frames[b][metric]
            delta = (x - y).to_numpy()
            lo, hi = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
            rows.append(
                [a, b, metric, x.mean(), y.mean(), delta.mean(), lo, hi, int((delta < 0).sum())]
            )
    pd.DataFrame(
        rows,
        columns=[
            "first",
            "second",
            "metric",
            "mean_first",
            "mean_second",
            "difference",
            "low",
            "high",
            "lower_calls",
        ],
    ).to_csv(args.out / "comparisons.csv", index=False)


if __name__ == "__main__":
    main()
