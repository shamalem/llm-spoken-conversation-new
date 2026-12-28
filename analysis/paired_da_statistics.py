"""Paired conversation-level dialogue-act divergence statistics.

Compute distances from a validated DialogTag cache, or analyze a numeric table
of existing per-call distances. The same target IDs are resampled together.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from analysis import dialogue_acts as da
from generation.sampling import load_target_ids

MAIN_PROMPTS = ("P0", "P1", "P2")


def distances_from_cache(root: Path, cache: Path) -> pd.DataFrame:
    generated = da.load_generated(root)
    gold = da.load_switchboard()
    loaded = da._load_cache(cache, generated, gold, "distilbert-base-uncased")
    if loaded is None:
        raise ValueError("DialogTag cache identity, units, or condition coverage does not match")
    human, _ = loaded
    reference = da.distribution(human, "coarse")
    return pd.DataFrame(
        {
            "condition": call.condition,
            "target_id": call.conversation_no,
            "n_units": len(call.fine_labels),
            "jsd": da.js_divergence(da.distribution([call], "coarse"), reference),
        }
        for call in generated
    )


def load_distances(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path).rename(columns={"conversation_no": "target_id", "distance": "jsd"})
    return frame.loc[frame.condition != "SB", ["condition", "target_id", "n_units", "jsd"]].copy()


def validate(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame[["architecture", "prompt"]] = frame.condition.str.split("-", expand=True)
    targets = set(load_target_ids())
    for condition, group in frame.groupby("condition"):
        if len(group) != len(targets) or set(group.target_id) != targets:
            raise ValueError(f"{condition} does not have exactly the 50 matched IDs")
    if not frame.jsd.between(0, 1).all() or not (frame.n_units > 0).all():
        raise ValueError("Invalid divergence or unit count")
    return frame


def factorial_variance(values: np.ndarray) -> np.ndarray:
    """Balanced architecture × prompt sum-of-squares shares, vectorized over draws.

    Last three axes are architecture, prompt, and matched conversation. In the
    balanced design these are the unadjusted Type-II ANOVA eta-squared estimates.
    """
    grand = values.mean(axis=(-3, -2, -1), keepdims=True)
    arch = values.mean(axis=(-2, -1), keepdims=True)
    prompt = values.mean(axis=(-3, -1), keepdims=True)
    cell = values.mean(axis=-1, keepdims=True)
    n_arch, n_prompt, n_call = values.shape[-3:]
    axes = (-3, -2, -1)
    total = ((values - grand) ** 2).sum(axis=axes)
    arch_ss = ((arch - grand) ** 2).sum(axis=axes) * n_prompt * n_call
    prompt_ss = ((prompt - grand) ** 2).sum(axis=axes) * n_arch * n_call
    interaction_ss = ((cell - arch - prompt + grand) ** 2).sum(axis=axes) * n_call
    components = np.stack((arch_ss, prompt_ss, interaction_ss, arch_ss - prompt_ss), axis=-1)
    return np.divide(
        components, total[..., None], out=np.zeros_like(components), where=total[..., None] > 0
    )


def interval_row(label: str, estimate: float, draws: np.ndarray) -> dict:
    low, high = np.quantile(draws, (0.025, 0.975))
    return {"comparison": label, "estimate": estimate, "ci_low": low, "ci_high": high}


def analyze(frame: pd.DataFrame, out: Path, reps: int = 10_000) -> None:
    frame = validate(frame)
    matrix = frame.pivot(index="target_id", columns="condition", values="jsd").sort_index()
    if matrix.isna().any().any():
        raise ValueError("Incomplete paired design")
    values = matrix.to_numpy()
    indices = np.random.default_rng(20261218).integers(0, len(matrix), (reps, len(matrix)))
    means = values[indices].mean(axis=1)
    summaries = [
        interval_row(condition, values[:, i].mean(), means[:, i])
        for i, condition in enumerate(matrix.columns)
    ]
    for condition in matrix.columns:
        architecture, prompt = condition.split("-")
        reference = f"C1-{prompt}" if prompt in MAIN_PROMPTS else f"{architecture}-P1"
        if condition == reference or reference not in matrix:
            continue
        left, right = matrix.columns.get_loc(condition), matrix.columns.get_loc(reference)
        summaries.append(
            interval_row(
                f"{condition} minus {reference}",
                (values[:, left] - values[:, right]).mean(),
                means[:, left] - means[:, right],
            )
        )

    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "per_conversation.csv", index=False)
    pd.DataFrame(summaries).to_csv(out / "paired_bootstrap.csv", index=False)

    main = frame[frame.prompt.isin(MAIN_PROMPTS)].copy()
    architectures = sorted(main.architecture.unique())
    if len(architectures) < 2 or set(main.prompt) != set(MAIN_PROMPTS):
        return
    expected = [f"{arch}-{prompt}" for arch in architectures for prompt in MAIN_PROMPTS]
    if not set(expected).issubset(matrix.columns):
        raise ValueError("Factorial analysis requires all main architecture × prompt cells")

    cube = matrix[expected].to_numpy().T.reshape(len(architectures), len(MAIN_PROMPTS), len(matrix))
    point = factorial_variance(cube)
    # Work in chunks to bound memory while retaining the same bootstrap draws.
    boot = np.concatenate(
        [
            factorial_variance(np.moveaxis(cube[..., draw], -2, 0))
            for draw in np.array_split(indices, 20)
        ]
    )
    terms = ("architecture", "prompt", "interaction", "architecture minus prompt")
    pd.DataFrame([interval_row(term, point[i], boot[:, i]) for i, term in enumerate(terms)]).to_csv(
        out / "variance_shares.csv", index=False
    )

    main["log_units"] = np.log(main.n_units)
    tests = []
    for specification, formula in (
        ("plain", "jsd ~ C(architecture, Sum) * C(prompt, Sum)"),
        ("length_controlled", "jsd ~ C(architecture, Sum) * C(prompt, Sum) + log_units"),
    ):
        model = smf.ols(formula, main).fit(cov_type="cluster", cov_kwds={"groups": main.target_id})
        for term, result in model.wald_test_terms(scalar=True).table.iterrows():
            tests.append(
                {
                    "specification": specification,
                    "term": term,
                    "chi2": float(result["statistic"]),
                    "df": int(result["df_constraint"]),
                    "p_value": float(result["pvalue"]),
                }
            )
    pd.DataFrame(tests).to_csv(out / "clustered_wald_tests.csv", index=False)


def plot_comparison(folders: dict[str, Path], destination: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"P0": "#66788b", "P1": "#196b77", "P2": "#bd7534"}
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.2), sharey=True, layout="constrained")
    for axis, (label, folder) in zip(axes.flat, folders.items(), strict=True):
        data = pd.read_csv(folder / "paired_bootstrap.csv").set_index("comparison")
        architectures = [arch for arch in ("C1", "C2", "C3", "C4") if f"{arch}-P0" in data.index]
        for index, prompt in enumerate(MAIN_PROMPTS):
            rows = data.loc[[f"{arch}-{prompt}" for arch in architectures]]
            mean = rows.estimate.to_numpy()
            axis.errorbar(
                np.arange(len(architectures)) + (index - 1) * 0.16,
                mean,
                yerr=[mean - rows.ci_low, rows.ci_high - mean],
                fmt="o",
                color=colors[prompt],
                capsize=3,
                label=prompt,
            )
        axis.set_xticks(np.arange(4), ["C1", "C2", "C3", "C4"])
        axis.set_xlim(-0.4, 3.4)
        axis.set_ylim(bottom=0)
        axis.set_title(label, loc="left", fontsize=11, fontweight="bold")
        axis.grid(axis="y", alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.supylabel("Mean per-call Jensen–Shannon divergence (95% paired CI)")
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--per-call", type=Path)
    source.add_argument("--cache", type=Path)
    parser.add_argument("--generated-root", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.cache:
        if not args.generated_root:
            parser.error("--cache requires --generated-root")
        frame = distances_from_cache(args.generated_root, args.cache)
    else:
        frame = load_distances(args.per_call)
    analyze(frame, args.out_dir)


if __name__ == "__main__":
    main()
