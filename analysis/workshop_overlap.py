"""Screen within-turn 8- and 12-word matches without publishing any speech."""

import argparse
import re
from pathlib import Path

import pandas as pd

from analysis.evaluate_generated import load_conversations
from analysis.swda import fewshot_examples, iter_conversation_files, parse_conversation
from generation.sampling import load_target_ids


def grams(text, n):
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    for i in range(len(tokens) - n + 1):
        yield " ".join(tokens[i : i + n])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("datasets", nargs="+", help="batch=folder")
    p.add_argument("--out", type=Path, default=Path("results/workshop-paper"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sizes = (8, 12)
    corpus = {n: set() for n in sizes}
    files = list(iter_conversation_files())
    assert len(files) == 1155
    for f in files:
        for _, turn in parse_conversation(f):
            for n in sizes:
                corpus[n].update(grams(turn, n))
    selected = {i: fewshot_examples(i) for i in load_target_ids()}
    if not all(
        len(pair) == 2 and all(e["text"].strip() for e in pair) for pair in selected.values()
    ):
        raise ValueError("P2 overlap requires two real excerpts per target")
    examples = {
        (i, n): {
            g
            for e in selected[i]
            for t in e["text"].splitlines()
            for g in grams(t.partition(":")[2], n)
        }
        for i in load_target_ids()
        for n in sizes
    }
    rows = []
    for spec in args.datasets:
        model, folder = spec.split("=", 1)
        for c in load_conversations(Path(folder)):
            if c["condition"][-2:] not in ("P0", "P1", "P2", "P3"):
                continue
            i = c["conversation_no"]
            for n in sizes:
                windows = [g for _, t in c["turns"] for g in grams(t, n)]
                rows.append(
                    {
                        "model": model,
                        "condition": c["condition"],
                        "target_id": i,
                        "n": n,
                        "turns": len(c["turns"]),
                        "words": sum(len(t.split()) for _, t in c["turns"]),
                        "windows": len(windows),
                        "matched": sum(g in corpus[n] for g in windows),
                        "example": sum(g in examples[i, n] for g in windows),
                        "outside_example": sum(
                            g in corpus[n] and g not in examples[i, n] for g in windows
                        ),
                    }
                )
        print(model, len(rows), flush=True)
    frame = pd.DataFrame(rows)
    assert len(frame) == 5400
    keys = ["model", "condition", "n"]
    assert not frame.duplicated([*keys, "target_id"]).any()
    assert all(set(g.target_id) == set(load_target_ids()) for _, g in frame.groupby(keys))
    frame.to_csv(args.out / "overlap_calls.csv", index=False)
    for col in ["matched", "example", "outside_example"]:
        frame[col + "_calls"] = (frame[col] > 0).astype(int)
    frame.drop(columns="target_id").groupby(keys).sum().to_csv(args.out / "overlap.csv")


if __name__ == "__main__":
    main()
