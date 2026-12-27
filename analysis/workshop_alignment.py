"""Common alignment method adapted from Sham's alignment_baseline.py (PR 10)."""

import argparse
import re
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from analysis.evaluate_generated import load_conversations, load_switchboard_reference
from generation.sampling import load_target_ids

matplotlib.use("Agg")
import matplotlib.pyplot as plt

WORD = re.compile(r"[a-zA-Z']+")


def vectors(path, wanted):
    """Stream the original binary model, retaining only the requested words."""
    result = {}
    with path.open("rb", buffering=8 * 1024 * 1024) as handle:
        count, width = map(int, handle.readline().split())
        for _ in range(count):
            word = bytearray()
            while (char := handle.read(1)) != b" ":
                if not char:
                    raise EOFError("Truncated vector header")
                if char != b"\n":
                    word.extend(char)
            raw = handle.read(4 * width)
            if len(raw) != 4 * width:
                raise EOFError("Truncated vector")
            key = word.decode("utf8", errors="replace")
            if key in wanted:
                result.setdefault(key, np.frombuffer(raw, dtype="<f4"))
    return result


def scores(turns, kv):
    speakers = np.array([speaker for speaker, _ in turns])
    words = [WORD.findall(text.lower()) for _, text in turns]
    lengths = np.array(list(map(len, words)))
    i, j = np.triu_indices(len(turns), 1)
    lag = j - i
    distant = (lag >= 5) & (lag % 2 == 1)
    for variant in ("full", "first15", "matched"):
        embedding = np.zeros((len(turns), len(next(iter(kv.values())))), dtype=np.float32)
        for k, tokens in enumerate(words):
            if variant == "first15":
                tokens = tokens[:15]
            found = [kv[token] for token in tokens if token in kv]
            if found:
                mean = np.mean(found, axis=0)
                norm = np.linalg.norm(mean)
                if norm:
                    embedding[k] = mean / norm
        valid = embedding.any(axis=1)
        eligible = valid[i] & valid[j]
        if variant == "matched":
            shorter = np.minimum(lengths[i], lengths[j])
            eligible &= (shorter >= 3) & (2 * shorter >= np.maximum(lengths[i], lengths[j]))
        similarity = (embedding @ embedding.T)[i, j].astype(float)
        for rule in ("odd_lag", "cross_speaker"):
            mask = eligible if rule == "odd_lag" else eligible & (speakers[i] != speakers[j])
            a = similarity[mask & (lag == 1)]
            b = similarity[mask & distant]
            if len(a) and len(b):
                yield {
                    "rule": rule,
                    "variant": variant,
                    "adjacent": a.mean(),
                    "baseline": b.mean(),
                    "corrected": a.mean() - b.mean(),
                    "n_adj": len(a),
                    "n_base": len(b),
                }


def summarize(frame):
    rows = []
    rng = np.random.default_rng(20261224)
    for (rule, variant), group in frame.groupby(["rule", "variant"]):
        human = group[group.model == "Human"].set_index("target_id").corrected
        for (model, condition), calls in group.groupby(["model", "condition"]):
            aligned = calls.set_index("target_id").join(human.rename("human"), how="inner")
            delta = (aligned.corrected - aligned.human).to_numpy()
            if not len(delta):
                raise ValueError(f"No paired observations for {condition}")
            low, high = np.quantile(
                rng.choice(delta, (10000, len(delta))).mean(axis=1), [0.025, 0.975]
            )
            rows.append(
                {
                    "model": model,
                    "condition": condition,
                    "rule": rule,
                    "variant": variant,
                    "n": len(delta),
                    "adjacent": aligned.adjacent.mean(),
                    "baseline": aligned.baseline.mean(),
                    "corrected": aligned.corrected.mean(),
                    "human": aligned.human.mean(),
                    "difference": delta.mean(),
                    "ci_low": low,
                    "ci_high": high,
                }
            )
    return pd.DataFrame(rows)


def plot(table, out):
    names = list(
        dict.fromkeys(
            [m for m in ["Vicuna", "Qwen", "OLMo", "Gemma", "Base"] if m in set(table.model)]
            + [m for m in table.model.unique() if m != "Human"]
        )
    )
    rows = table.groupby("model").condition.nunique().max()
    fig, axes = plt.subplots(
        1,
        len(names),
        figsize=(max(9, 2.8 * len(names)), max(3.6, rows * 0.375)),
        layout="constrained",
        sharex=True,
        squeeze=False,
    )
    for ax, model in zip(axes[0], names, strict=True):
        group = table[(table.model == model) & (table.rule == "cross_speaker")]
        conditions = sorted(group.condition.unique())
        ax.axvline(0, color="#6c7884", ls="--", lw=1)
        for k, (variant, label, color) in enumerate(
            [
                ("full", "Full turns", "#626e83"),
                ("first15", "First 15 words", "#137976"),
                ("matched", "Similar lengths", "#bc522b"),
            ]
        ):
            data = group[group.variant == variant].set_index("condition").reindex(conditions)
            ax.errorbar(
                data.difference,
                np.arange(len(data)) + (k - 1) * 0.22,
                xerr=[data.difference - data.ci_low, data.ci_high - data.difference],
                fmt="o",
                ms=3.5,
                color=color,
                label=label,
            )
        ax.set_yticks(range(len(conditions)), conditions, fontsize=8)
        ax.set_ylim(max(1.6, len(conditions) - 0.4), -0.6)
        ax.set_title(model, loc="left", weight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.15)
    fig.suptitle(
        "Adjacent minus distant similarity, relative to matched human calls", weight="bold"
    )
    fig.supxlabel(
        "Difference in cosine similarity with 95% paired bootstrap intervals", fontsize=10
    )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False
    )
    fig.savefig(out / "alignment.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vectors", type=Path, required=True)
    parser.add_argument("--dataset", action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    groups = {"Human": load_switchboard_reference()}
    for spec in args.dataset:
        name, folder = spec.split("=", 1)
        groups[name] = load_conversations(Path(folder))
    targets = set(load_target_ids())
    for model, calls in groups.items():
        for condition in {c["condition"] for c in calls}:
            ids = [c["conversation_no"] for c in calls if c["condition"] == condition]
            if set(ids) != targets or len(ids) != len(targets):
                raise ValueError(f"Incomplete {model} {condition}")
    wanted = {
        word
        for calls in groups.values()
        for call in calls
        for _, text in call["turns"]
        for word in WORD.findall(text.lower())
    }
    kv = vectors(args.vectors, wanted)
    rows = []
    for model, calls in groups.items():
        for call in calls:
            for row in scores(call["turns"], kv):
                rows.append(
                    dict(
                        model=model,
                        condition=call["condition"],
                        target_id=call["conversation_no"],
                        **row,
                    )
                )
        print(model, len(calls), flush=True)
    frame = pd.DataFrame(rows)
    table = summarize(frame)
    args.out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out / "per_call.csv", index=False)
    table.to_csv(args.out / "summary.csv", index=False)
    plot(table, args.out)


if __name__ == "__main__":
    main()
