"""Compare lexical listener feedback at the same turn granularity in both corpora.

Run with labelled input directories, for example:

    python -m analysis.backchannel_positions --dataset Vicuna=data/generated \
        --dataset Olmo=_private/workshop-backups/olmo3-7b-instruct \
        --out-dir results/backchannel_positions

Only aggregate and numeric per-conversation results are written.
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

from analysis.dialogue_acts import FINE_TO_COARSE, sentence_units
from analysis.evaluate_generated import (
    BACKCHANNEL_LEXICON,
    BACKCHANNEL_PHRASES,
    load_conversations,
    load_switchboard_reference,
)
from generation.sampling import load_target_ids

CATEGORIES = ("standalone", "turn_opener", "elsewhere")
TOKEN = r"\b(?:" + "|".join(phrase for _, phrase in BACKCHANNEL_PHRASES) + r")\b"
STANDALONE = re.compile(rf"{TOKEN}(?:[\s,.!?]+(?:and\s+)?{TOKEN})*[\s,.!?]*", re.I)
OPENER = re.compile(TOKEN, re.I)


def classify_turn(text: str) -> str | None:
    """Classify a turn once, using lexical candidates rather than functional act tags."""
    text = " ".join(text.split())
    if STANDALONE.fullmatch(text):
        return "standalone"
    opener = OPENER.match(text)
    if opener and re.search(r"\w", text[opener.end() :]):
        return "turn_opener"
    if any(pattern.search(text) for pattern in BACKCHANNEL_LEXICON.values()):
        return "elsewhere"
    return None


def conversation_counts(model: str, conversation: dict) -> dict:
    texts = [text.strip() for _, text in conversation["turns"] if text.strip()]
    counts = Counter(classify_turn(text) for text in texts)
    return {
        "model": model,
        "condition": conversation["condition"],
        "conversation_no": conversation["conversation_no"],
        "turns": len(texts),
        **{category: counts[category] for category in CATEGORIES},
    }


def tagged_position_counts(
    turns: list[tuple[str, str]], units: list[str], fine_labels: list[str]
) -> dict:
    """Locate common-segmentation backchannel tags within the original turns."""
    counts = Counter()
    offset = 0
    if len(units) != len(fine_labels):
        raise ValueError("Unit and label counts differ")
    for _, text in turns:
        segments = sentence_units(text)
        end = offset + len(segments)
        if units[offset:end] != segments:
            raise ValueError("Tagged units do not match the cleaned turn segmentation")
        position = classify_turn(text)
        for index, label in enumerate(fine_labels[offset:end]):
            if FINE_TO_COARSE[label] != "Backchannel":
                continue
            if position == "standalone":
                counts["tagged_standalone"] += 1
            elif index == 0 and (position == "turn_opener" or len(segments) > 1):
                counts["tagged_opener"] += 1
            else:
                counts["tagged_other"] += 1
        offset = end
    if offset != len(units):
        raise ValueError("Unmatched tagged units")
    return {
        "units": len(units),
        **{name: counts[name] for name in ("tagged_standalone", "tagged_opener", "tagged_other")},
    }


def summarize(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[row["model"], row["condition"]].append(row)

    summaries = []
    for (model, condition), calls in groups.items():
        turns = sum(call["turns"] for call in calls)
        counts = {category: sum(call[category] for call in calls) for category in CATEGORIES}
        marked = sum(counts.values())
        summaries.append(
            {
                "model": model,
                "condition": condition,
                "calls": len(calls),
                "turns": turns,
                **counts,
                **{
                    f"{category}_pct_all_turns": 100 * count / turns if turns else None
                    for category, count in counts.items()
                },
                **{
                    f"{category}_pct_marked_turns": 100 * count / marked if marked else None
                    for category, count in counts.items()
                },
            }
        )
    return summaries


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(datasets: dict[str, Path], out_dir: Path) -> list[dict]:
    targets = set(load_target_ids())
    rows = [conversation_counts("Switchboard", call) for call in load_switchboard_reference()]
    for model, directory in datasets.items():
        calls = load_conversations(directory)
        seen = defaultdict(list)
        for call in calls:
            seen[call["condition"]].append(call["conversation_no"])
            rows.append(conversation_counts(model, call))
        if not seen:
            raise ValueError(f"No conversations found for {model} in {directory}")
        for condition, ids in seen.items():
            if len(ids) != len(targets) or set(ids) != targets:
                raise ValueError(f"{model} {condition} does not contain the 50 matched IDs")

    summaries = summarize(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "backchannel_positions_per_conversation.csv", rows)
    write_csv(out_dir / "backchannel_positions_summary.csv", summaries)
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", action="append", required=True, metavar="LABEL=PATH")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    datasets = {}
    for spec in args.dataset:
        label, separator, path = spec.partition("=")
        if not separator or not label or not path or label in datasets or label == "Switchboard":
            parser.error(f"Invalid or duplicate dataset: {spec}")
        datasets[label] = Path(path)
    for row in analyze(datasets, args.out_dir):
        print(
            f"{row['model']:20} {row['condition']:6} {row['calls']:3} calls  "
            f"standalone {row['standalone_pct_all_turns']:6.2f}%  "
            f"opener {row['turn_opener_pct_all_turns']:6.2f}%"
        )


if __name__ == "__main__":
    main()
