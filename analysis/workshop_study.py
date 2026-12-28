"""Build private blinded paired transcripts or score offline study responses."""

import argparse
import csv
import itertools
import json
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.evaluate_generated import load_conversations, load_switchboard_reference

ROOT = Path("_private/workshop-study")


def windows(turns):
    result = []
    for i in range(2, len(turns) - 7):
        chunk = turns[i : i + 6]
        if any(a[0] == b[0] for a, b in itertools.pairwise(chunk)):
            continue
        if any(
            re.search(
                r"@|https?|\d|participant[ab]|\[|\{|<|\b(?:my name|i live|i work at|call me|i'm from)\b",
                t,
                re.I,
            )
            for _, t in chunk
        ):
            continue
        normalized = [
            " ".join(re.findall(r"[a-z]+(?:'[a-z]+)?", t.lower().replace("’", "'")))
            for _, t in chunk
        ]
        size = sum(len(t.split()) for t in normalized)
        if all(normalized) and 50 <= size <= 165:
            result.append((i, normalized))
    return result


def build(writer, agent):
    rng = random.Random(20261226)
    human = {c["conversation_no"]: windows(c["turns"]) for c in load_switchboard_reference()}
    groups = {}
    for name, folder, condition in [("C1-P1", writer, "C1-P1"), ("A5-B", agent, "C5-P1")]:
        groups[name] = {}
        for c in load_conversations(folder):
            if c["condition"] != condition:
                continue
            i = c["conversation_no"]
            if not human[i]:
                continue
            candidates = windows(c["turns"])
            if candidates:
                groups[name][i] = candidates
    used = set()
    trials = []
    for name in sorted(groups, key=lambda n: len(groups[n])):
        candidates = sorted(set(groups[name]) - used)
        if len(candidates) < 8:
            raise ValueError(f"Only {len(candidates)} eligible topics for {name}")
        for i in rng.sample(candidates, 8):
            used.add(i)
            h, real = rng.choice(human[i])
            g, fake = rng.choice(groups[name][i])
            trials.append((name, i, h, g, real, fake))
    rng.shuffle(trials)
    ROOT.mkdir(exist_ok=True, parents=True)
    key = []
    flips = {k: rng.sample([0, 1] * 4, 8) for k in groups}
    sides = [flips[t[0]].pop() for t in trials]
    for form in ("A", "B"):
        prompts = []
        for j, (name, i, h, g, real, fake) in enumerate(trials):
            index = sides[j] ^ (form == "B")
            key.append(
                {
                    "form": form,
                    "item": j + 1,
                    "condition": name,
                    "target": i,
                    "human_start": h,
                    "generated_start": g,
                    "correct": "LR"[index],
                }
            )
            prompts.append([fake, real] if index else [real, fake])
        template = Path("analysis/study_form.html").read_text("utf8")
        (ROOT / f"form-{form}.html").write_text(
            template.replace("FORM_CODE", form).replace("TRIAL_ARRAY", json.dumps(prompts)),
            encoding="utf8",
        )
    pd.DataFrame(key).to_csv(ROOT / "researcher-key.csv", index=False)


def score(files):
    key = pd.read_csv(ROOT / "researcher-key.csv")
    records = []
    for j, path in enumerate(files):
        with path.open(encoding="utf8") as f:
            answers = pd.DataFrame(csv.DictReader(f))
        if (
            list(answers.columns) != ["form", "item", "choice"]
            or len(answers) != 16
            or answers.form.nunique() != 1
            or not answers.choice.isin(["L", "R"]).all()
        ):
            raise ValueError(f"Invalid response file {path.name}")
        answers["item"] = answers["item"].astype(int)
        checked = answers.merge(key, on=["form", "item"], validate="one_to_one")
        if len(checked) != 16:
            raise ValueError("Incomplete or unknown form")
        checked["reader"] = j
        checked["hit"] = checked.choice == checked.correct
        records.append(checked)
    data = pd.concat(records)
    rng = np.random.default_rng(512)
    for condition in ["overall", "C1-P1", "A5-B"]:
        sample = data if condition == "overall" else data[data.condition == condition]
        readers = sample.groupby("reader").hit.mean().to_numpy()
        print(condition, len(readers), "readers", readers.mean(), "accuracy")
        if len(readers) > 1:
            print(
                "Reader bootstrap interval",
                np.quantile(
                    rng.choice(readers, (10000, len(readers))).mean(axis=1), [0.025, 0.975]
                ),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="mode", required=True)
    builder = sub.add_parser("build")
    builder.add_argument("writer", type=Path)
    builder.add_argument("agent", type=Path)
    scorer = sub.add_parser("score")
    scorer.add_argument("files", nargs="+", type=Path)
    args = p.parse_args()
    if args.mode == "build":
        build(args.writer, args.agent)
    else:
        if len({path.resolve() for path in args.files}) != len(args.files):
            p.error("Repeated response file")
        score(args.files)
