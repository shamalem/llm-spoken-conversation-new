"""Combine the frozen workshop inputs, retaining the distinction between calls and units."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.dialogue_acts import js_divergence
from generation.sampling import load_target_ids

R = Path("results")
D = R / "workshop-paired-statistics"
OUT = R / "workshop-paper"
MODELS = {"vicuna-mistral": "Vicuna", "olmo-qwen": "OLMo", "qwen-gemma": "Qwen", "gemma": "Gemma"}


def merge_acts(p):
    return np.r_[sum(p[:2]), p[2:]]


def listener_gaps():
    """Compare call-weighted feedback for all systems with the same 50 human IDs."""
    name = "backchannel_positions_per_conversation.csv"
    main = pd.read_csv(R / "workshop-backchannels" / name)
    base = pd.read_csv(R / "workshop-base-v2" / name)
    a5 = pd.read_csv(R / "workshop-a5/production/positions.csv").rename(
        columns={"target_id": "conversation_no"}
    )
    a5["model"] = "A5-" + a5.model
    ids = sorted(load_target_ids())
    draws = np.random.default_rng(20261226).integers(len(ids), size=(20000, len(ids)))

    def rate(g):
        g = g.set_index("conversation_no").sort_index()
        assert list(g.index) == ids and (g.turns > 0).all()
        return 100 * g.standalone.to_numpy() / g.turns.to_numpy()

    human = rate(main[main.model == "Switchboard"])
    systems = pd.concat(
        [
            main[main.model.str.lower().isin(MODELS)],
            base[base.model.str.startswith("Base-")],
            a5[a5.model != "A5-SB"],
        ]
    )
    rows = []
    for (model, condition), g in systems.groupby(["model", "condition"]):
        simulated = rate(g)
        delta = simulated - human
        low, high = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
        rows.append(
            {
                "model": model,
                "condition": condition,
                "human_pct": human.mean(),
                "generated_pct": simulated.mean(),
                "difference_pp": delta.mean(),
                "low": low,
                "high": high,
                "lower_than_human": (delta < 0).sum(),
            }
        )
    assert len(rows) == 58
    pd.DataFrame(rows).to_csv(OUT / "listener_gaps.csv", index=False)
    plot_probes(pd.DataFrame(rows))


def plot_probes(gaps):
    lengths = pd.read_csv(R / "workshop-base-v2/paired.csv").query("metric=='mean'")
    gaps = gaps.set_index(["model", "condition"]).loc[
        [
            ("Gemma", "C1-P2"),
            ("Base-C2", "C2-P1"),
            ("Base-C3", "C3-P1"),
            ("A5-A", "C5-P1"),
            ("A5-B", "C5-P1"),
        ]
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.8), layout="constrained")
    for ax, labels, values, lo, hi, title, unit in [
        (
            axes[0],
            ["C2 writer", "C3 roles"],
            lengths.difference,
            lengths.ci_low,
            lengths.ci_high,
            "Turn length · Base minus Instruct",
            "Words per turn",
        ),
        (
            axes[1],
            ["Gemma C1-P2", "Base C2", "Base C3", "A5 control", "A5 option"],
            gaps.difference_pp,
            gaps.low,
            gaps.high,
            "Standalone feedback · model minus human",
            "Percentage points",
        ),
    ]:
        y = np.arange(len(labels))
        ax.axvline(0, ls="--", color="#738294", lw=1)
        ax.errorbar(values, y, xerr=[values - lo, hi - values], fmt="o", capsize=4, color="#00716b")
        ax.set_yticks(y, labels)
        ax.set_ylim(len(labels) - 0.4, -0.6)
        ax.set_xlabel(unit)
        ax.set_title(title, weight="bold", fontsize=11)
        ax.spines[["right", "left", "top"]].set_visible(False)
        ax.grid(axis="x", alpha=0.2)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"probes.{ext}", dpi=240)
    plt.close(fig)


def compile_data():
    ref = (
        pd.read_csv(D / "human_segmentation_comparison.csv")
        .query("segmentation=='common'")
        .set_index("act")
        .share
    )
    cols = list(ref.index)
    assert cols[:2] == ["Statement", "Opinion"]
    data = (
        pd.read_csv(D / "condition_segmentation_comparison.csv")
        .query("segmentation=='common'")
        .copy()
    )
    for i, row in data.iterrows():
        p = row[cols].to_numpy(float)
        assert np.isclose(js_divergence(p, ref.values), row.pooled_jsd)
        data.loc[i, "merged_jsd"] = js_divergence(merge_acts(p), merge_acts(ref.values))
    assert (data.merged_jsd <= data.pooled_jsd + 1e-10).all()
    keys = ["model", "condition"]
    lex = pd.read_csv(R / "workshop-backchannels/backchannel_positions_summary.csv")
    lex.model = lex.model.str.lower()
    tags = pd.read_csv(D / "tagged_backchannel_positions_summary.csv")
    table = (
        data[[*keys, "pooled_jsd", "merged_jsd"]]
        .merge(lex, on=keys, validate="1:1")
        .merge(tags, on=keys, validate="1:1")
    )
    overlap = pd.read_csv(OUT / "overlap_calls.csv").query("n==12").copy()
    overlap["wpt"] = overlap.words / overlap.turns
    stats = []
    contrasts = []
    for model in MODELS:
        root = D / "common" / model
        calls = pd.read_csv(root / "per_conversation.csv")
        checks = overlap[overlap.model == model]
        assert len(calls) == len(checks)
        calls = calls.merge(checks, on=["target_id", "condition"], validate="1:1")
        assert len(calls) == len(checks)
        boot = pd.read_csv(root / "paired_bootstrap.csv").set_index("comparison")
        for condition, g in calls.groupby("condition"):
            assert set(g.target_id) == set(load_target_ids()) and np.isclose(
                g.jsd.mean(), boot.loc[condition, "estimate"]
            )
            stats.append(
                {
                    "model": model,
                    "condition": condition,
                    "mean_words_per_turn": g.wpt.mean(),
                    "mean_jsd": g.jsd.mean(),
                    "ci_low": boot.loc[condition, "ci_low"],
                    "ci_high": boot.loc[condition, "ci_high"],
                    "excluded_calls": sum(g.matched > 0),
                    "retained_mean_jsd": g[g.matched == 0].jsd.mean(),
                    "audit_turns": g.turns.sum(),
                }
            )
        for prompt, g in calls.groupby("prompt"):
            if prompt == "P3":
                continue
            pivot = g.pivot(index="target_id", columns="architecture", values="jsd")
            clean = pivot.drop(index=g[g.matched > 0].target_id.unique())
            assert pivot.shape == (50, 4) and not pivot.isna().any().any()
            for arch in ["C2", "C3", "C4"]:
                comp = boot.loc[f"{arch}-{prompt} minus C1-{prompt}"]
                contrasts.append(
                    {
                        "model": model,
                        "prompt": prompt,
                        "architecture": arch,
                        **comp.to_dict(),
                        "retained_pairs": len(clean),
                        "screened_difference": (clean[arch] - clean.C1).mean(),
                    }
                )
    table = table.merge(pd.DataFrame(stats), on=keys, validate="1:1")
    assert len(table) == 54 and (table.turns == table.audit_turns).all()
    table.drop(columns="audit_turns").to_csv(OUT / "conditions.csv", index=False)
    pd.DataFrame(contrasts).to_csv(OUT / "contrasts.csv", index=False)
    return table


def plot(table):
    plt.rcParams.update({"font.size": 10, "svg.fonttype": "none", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 4, figsize=(12, 4), sharey=True, layout="constrained")
    for ax, (model, title) in zip(axes, MODELS.items(), strict=True):
        frame = table[table.model == model].set_index("condition")
        for j, color in enumerate(["#35549B", "#0A796B", "#BA4D24"]):
            g = frame.loc[[f"C{i}-P{j}" for i in range(1, 5)]]
            ax.errorbar(
                np.arange(4) + (j - 1) * 0.19,
                g.mean_jsd,
                yerr=[g.mean_jsd - g.ci_low, g.ci_high - g.mean_jsd],
                fmt=["o", "s", "^"][j],
                color=color,
                capsize=2,
                label=f"P{j}",
                ms=5,
            )
        ax.set_xticks(range(4), ["C1", "C2", "C3", "C4"])
        ax.set_title(title, weight="bold")
        ax.set_ylim(bottom=0, top=table.ci_high.max() + 0.02)
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Mean per-call Jensen–Shannon divergence")
    axes[-1].legend(frameon=False, ncol=3, loc="upper center", columnspacing=0.4, handletextpad=0.2)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"structure.{ext}", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    listener_gaps()
    plot(compile_data())
