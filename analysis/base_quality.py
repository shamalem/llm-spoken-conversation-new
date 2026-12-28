"""Audit stored OLMo Base and Instruct P1 turns without editing transcripts."""

import argparse
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.evaluate_generated import load_conversations
from generation.sampling import load_target_ids

LINE_LABEL = re.compile(r"^\s*[AB]\s*:", re.I | re.M)
LABEL = re.compile(r"\b(?:[AB]|Participant\s*[_-]?[AB]?)\s*:", re.I)


def flags(text):
    tokens = text.lower().split()
    grams = Counter(zip(tokens, tokens[1:], tokens[2:], tokens[3:], strict=False))
    repeated = len(tokens) >= 20 and (sum(grams.values()) - len(grams)) / (len(tokens) - 3) >= 0.5
    return {
        "line_label": bool(LINE_LABEL.search(text)),
        "speaker_label": bool(LABEL.search(text)),
        "colon_dense": len(tokens) >= 10 and text.count(":") >= len(tokens) * 0.1,
        "repetition": repeated,
    }


def format_checks(turns):
    """Count repeated utterances after removing parenthesized line numbers."""
    lines = [re.sub(r"^\s*\(\d+\)\s*", "", t).strip() for _, t in turns]
    usable = [t for t in lines if t]
    unique = list(dict.fromkeys(usable))
    return {
        "numbered": sum(bool(re.match(r"^\s*\(\d+\)", t)) for _, t in turns),
        "exact_repeats": len(usable) - len(unique),
        "without_numbers": np.mean([len(t.split()) for t in usable]) if usable else np.nan,
        "unique_turns": np.mean([len(t.split()) for t in unique]) if unique else np.nan,
    }


def audit(path, model, architectures=("C2", "C3")):
    for arch in architectures:
        condition = f"{arch}-P1"
        calls = load_conversations(path / condition)
        if len(calls) != 50 or {c["conversation_no"] for c in calls} != set(load_target_ids()):
            raise ValueError(f"Invalid target coverage for {model} {arch}")
        for call in calls:
            counters = call["quality_counters"]
            turns = pd.DataFrame(
                [{"words": len(text.split()), **flags(text)} for _, text in call["turns"]],
                columns=["words", *flags("")],
            )
            marks = turns.drop(columns="words")
            clean = turns.loc[~marks.any(axis=1), "words"]
            yield dict(
                model=model,
                architecture=arch,
                target_id=call["conversation_no"],
                end=call["ended_by"],
                turns=len(turns),
                mean=turns.words.mean(),
                median=turns.words.median(),
                token_hits=counters.get("hit_token_cap", 0),
                multi=counters.get("multi_turn_emissions", 0),
                **marks.sum().to_dict(),
                flagged=len(turns) - len(clean),
                retained=len(clean),
                screened_mean=clean.mean(),
                **(format_checks(call["turns"]) if architectures == ("C2",) else {}),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--instruct", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--c2-only", action="store_true")
    args = parser.parse_args()
    arches = ("C2",) if args.c2_only else ("C2", "C3")
    data = pd.DataFrame(
        [*audit(args.base, "Base", arches), *audit(args.instruct, "Instruct", arches)]
    )
    args.out.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.out / "call_audit.csv", index=False)
    summaries = []
    comparisons = []
    for (model, arch), calls in data.groupby(["model", "architecture"]):
        totals = calls[
            [
                "turns",
                "token_hits",
                "multi",
                "line_label",
                "speaker_label",
                "colon_dense",
                "repetition",
                "flagged",
                "retained",
            ]
        ].sum()
        summaries.append(
            dict(
                model=model,
                architecture=arch,
                **totals.to_dict(),
                calls_with_hits=(calls.token_hits > 0).sum(),
                calls_with_flags=(calls.flagged > 0).sum(),
                turn_cap=(calls.end == "turn_cap").sum(),
                mean_words=calls["mean"].mean(),
            )
        )
    for arch, group in data.groupby("architecture"):
        base = group[group.model == "Base"].set_index("target_id")
        instruct = group[group.model == "Instruct"].set_index("target_id")
        metrics = ["mean", "median", "screened_mean", "no_token_hits"]
        if args.c2_only:
            metrics.extend(["without_numbers", "unique_turns"])
        for metric in metrics:
            column = "mean" if metric == "no_token_hits" else metric
            pair = pd.concat(
                [base[column], instruct[column]], axis=1, keys=["Base", "Instruct"]
            ).dropna()
            if metric == "no_token_hits":
                pair = pair.loc[(base.token_hits == 0) & (instruct.token_hits == 0)]
            diff = pair.Base - pair.Instruct
            if len(diff):
                boot = (
                    np.random.default_rng(20261218)
                    .choice(diff.to_numpy(), (10000, len(diff)))
                    .mean(axis=1)
                )
                lo, hi = np.quantile(boot, [0.025, 0.975])
                comparisons.append(
                    {
                        "architecture": arch,
                        "metric": metric,
                        "n": len(diff),
                        "base": pair.Base.mean(),
                        "instruct": pair.Instruct.mean(),
                        "difference": diff.mean(),
                        "ci_low": lo,
                        "ci_high": hi,
                        "shorter": (diff < 0).sum(),
                    }
                )
    pd.DataFrame(summaries).to_csv(args.out / "summary.csv", index=False)
    pd.DataFrame(comparisons).to_csv(args.out / "paired.csv", index=False)


if __name__ == "__main__":
    main()
