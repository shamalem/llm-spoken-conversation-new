"""Recompute the paper's additional checks from numeric histograms, without transcripts."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import rel_entr
from scipy.stats import hypergeom

DATA = Path(__file__).resolve().parent / "data"
BATCHES = ["vicuna-mistral", "olmo-qwen", "qwen-gemma", "gemma"]
ARCH = ["C1", "C2", "C3", "C4"]


def parts(p, q):
    m = (p + q) / 2
    return (rel_entr(p, m) + rel_entr(q, m)) / (2 * np.log(2))


def expected_jsd(counts, q, k):
    """Exact expectation for sampling k units without replacement per histogram.

    Each category has a univariate hypergeometric marginal. Linearity of
    expectation permits summing over marginals, despite their dependence.
    """
    counts = np.asarray(counts, dtype=int)
    n = counts.sum(axis=1)
    k = np.asarray(k, dtype=int)
    if np.any(k > n) or np.any(k < 1):
        raise ValueError("Invalid sample size")
    out = []
    for start in range(0, len(k), 128):
        size = k[start : start + 128, None, None]
        pop = n[start : start + 128, None, None]
        matches = counts[start : start + 128, :, None]
        x = np.arange(size.max() + 1)
        w = hypergeom.pmf(x, pop, matches, size)
        assert np.allclose(w.sum(axis=-1), 1)
        out.extend((w * parts(x / size, q[:, None])).sum(axis=(1, 2)))
    return np.array(out)


def simultaneous(deltas, topics):
    """Approximate simultaneous 95% intervals via a centered cluster bootstrap."""
    grp = deltas.groupby(topics).sum().sort_index()
    n = topics.value_counts().sort_index().to_numpy()
    assert len(n) == 48 and sum(n) == 50 and deltas.shape == (50, 36)
    rng = np.random.default_rng(20261226)
    weights = rng.multinomial(len(n), np.ones(len(n)) / len(n), size=50000)
    draws = (weights @ grp.to_numpy()) / (weights @ n)[:, None]
    est = deltas.mean().to_numpy()
    se = draws.std(axis=0, ddof=1)
    critical = np.quantile(np.max(abs(draws - est) / se, axis=1), 0.95)
    return est - critical * se, est + critical * se


def act_checks(calls, acts, q):
    rows = []
    for omit in ["All", "Combined", *acts]:
        orig = calls[acts].to_numpy()
        if omit == "Combined":
            assert acts[:2] == ["Statement", "Opinion"]
            x = np.column_stack((orig[:, :2].sum(axis=1), orig[:, 2:]))
            r = np.r_[q[:2].sum(), q[2:]]
        else:
            mask = np.array([act != omit for act in acts])
            x = orig[:, mask]
            r = q[mask] / q[mask].sum()
        assert (x.sum(axis=1) > 0).all()
        j = parts(x / x.sum(axis=1, keepdims=True), r).sum(axis=1)
        for (batch, prompt, arch), grp in calls.groupby(["batch", "prompt", "arch"]):
            pooled = x[grp.index].sum(axis=0)
            rows.append(
                {
                    "batch": batch,
                    "prompt": prompt,
                    "arch": arch,
                    "specification": omit,
                    "per_call": j[grp.index].mean(),
                    "pooled": parts(pooled / pooled.sum(), r).sum(),
                }
            )
    result = pd.DataFrame(rows)
    for metric in ["per_call", "pooled"]:
        result[metric + "_rank"] = result.groupby(["batch", "prompt", "specification"])[
            metric
        ].rank()
    result.to_csv(DATA / "act_checks.csv", index=False)
    print(
        result[(result.arch == "C1") & (result.per_call_rank == 1)].groupby("specification").size()
    )


def listener_checks(d):
    samples = d[d.batch.str.startswith("A5-")].copy()
    signals = pd.read_csv(DATA / "signals.csv")
    assert len(samples) == 100 and len(signals) == 128
    rows = []
    for screen, flag in [
        ("all", samples.caps < 0),
        ("no_cap", samples.caps > 0),
        ("no_cap_or_artifact", samples.caps + samples.artifact_turns > 0),
    ]:
        valid = samples[~samples.target_id.isin(samples[flag].target_id)]
        events = signals[signals.target_id.isin(valid.target_id)]
        for measure, num, den in [
            ("standalone", "solo", "turns"),
            ("opener", "opener", "turns"),
            ("short", "short", "turns"),
            ("merged_standalone", "merged_solo", "merged_turns"),
            ("merged_opener", "merged_open", "merged_turns"),
        ]:
            rates = (
                valid.assign(rate=100 * valid[num] / valid[den])
                .pivot(index="target_id", columns="batch", values="rate")
                .sort_index()
            )
            diff = (rates["A5-B"] - rates["A5-A"]).to_numpy()
            boot = np.random.default_rng(512).choice(diff, (20000, len(diff))).mean(axis=1)
            low, high = np.quantile(boot, [0.025, 0.975])
            rows.append(
                {
                    "screen": screen,
                    "measure": measure,
                    "n": len(rates),
                    "A": rates["A5-A"].mean(),
                    "B": rates["A5-B"].mean(),
                    "delta": diff.mean(),
                    "low": low,
                    "high": high,
                    "signals": len(events),
                    "signal_words_median": events.words.median(),
                    "signals_short": (events.words <= 3).sum(),
                    "signals_solo": (events.position == "standalone").sum(),
                    "signals_opener": (events.position == "turn_opener").sum(),
                }
            )
    pd.DataFrame(rows).to_csv(DATA / "a5_screens.csv", index=False)


def analyze():
    d = pd.read_csv(DATA / "calls.csv")
    rest = pd.read_csv(DATA / "reference_1105.csv")
    acts = list(rest)
    assert len(acts) == 10 and len(d) == 2950
    hist = d[acts].to_numpy()
    d["units"] = hist.sum(axis=1)
    human = d.batch.eq("Human")
    ref = rest.to_numpy()[0] + hist[human].sum(axis=0)
    assert ref.sum() == 156970 and d[human].units.sum() == 6932
    q = ref / ref.sum()
    q0 = rest.to_numpy()[0] / rest.to_numpy().sum()
    d["arch"] = d.condition.str[:2]
    d["prompt"] = d.condition.str[-2:]
    d["jsd"] = parts(hist / hist.sum(axis=1, keepdims=True), q).sum(axis=1)
    d["turn_limit"] = d.ending.eq("turn_cap")
    d["token_hit"] = d.caps.gt(0)
    d["bad_label"] = d.unknown_speaker.gt(0)
    d["same"] = d.adjacent_same.gt(0)
    d["keep"] = ~(d.token_hit | d.bad_label | d.same)
    keys = ["batch", "condition"]
    d["wpt"] = d.words / d.turns
    for name in ["solo", "opener", "short", "single", "solo_with_return"]:
        d[name + "_pct"] = 100 * d[name] / d.turns
    g = d.groupby(keys)
    features = [
        "turns",
        "short",
        "solo",
        "single",
        "opener",
        "solo_with_return",
        "repeat",
        "token_hit",
        "turn_limit",
        "bad_label",
        "unknown_speaker",
        "same",
        "keep",
        "units",
        "nasal",
        "merged_turns",
        "merged_solo",
        "merged_short",
        "merged_open",
        "artifact_turns",
    ]
    agg = g[features].sum()
    agg["pooled_jsd"] = parts(g[acts].sum().to_numpy() / agg.units.to_numpy()[:, None], q).sum(
        axis=1
    )
    for col in ["jsd", "wpt", "solo_pct", "short_pct", "opener_pct", "solo_with_return_pct"]:
        agg[col] = g[col].mean()
    agg.to_csv(DATA / "diagnostics.csv")
    calls = d[d.batch.isin(BATCHES) & (d.prompt != "P3")].copy()
    act_checks(calls.reset_index(drop=True), acts, q)
    listener_checks(d)
    assert len(calls) == 2400 and (calls.groupby(keys).size() == 50).all()
    h = d[human].set_index("target_id").sort_index()
    samples = []
    for (batch, prompt), df in calls.groupby(["batch", "prompt"]):
        for name, block in [
            ("SB", h),
            *[(a, df[df.arch == a].set_index("target_id").sort_index()) for a in ARCH],
        ]:
            assert block.index.equals(h.index)
            v = block.reset_index().copy()
            v["batch"] = batch
            v["prompt"] = prompt
            v["arch"] = name
            samples.append(v)
    paired = pd.concat(samples, ignore_index=True)
    paired["k"] = paired.groupby(["batch", "prompt", "target_id"]).units.transform("min")
    paired["equal"] = expected_jsd(paired[acts], q0, paired.k)
    paired[["batch", "prompt", "target_id", "arch", "units", "k", "jsd", "equal"]].to_csv(
        DATA / "matched_units.csv", index=False
    )
    contrasts = []
    differences = []
    for (batch, prompt), df in paired.groupby(["batch", "prompt"]):
        mat = df.pivot(index="target_id", columns="arch", values="jsd").sort_index()
        equal = df.pivot(index="target_id", columns="arch", values="equal").sort_index()
        complete = df[(df.arch == "C1") & df.keep].target_id
        clean_short = df[(df.arch == "C1") & df.keep]
        nocap = df.groupby("target_id").token_hit.sum()
        uncapped = mat.loc[nocap[nocap == 0].index]
        for a in ARCH[1:]:
            delta = mat[a] - mat.C1
            differences.append(delta)
            contrasts.append(
                {
                    "batch": batch,
                    "prompt": prompt,
                    "other": a,
                    "difference": delta.mean(),
                    "matched_n_units": df.k.median(),
                    "equal_c1": equal.C1.mean(),
                    "equal_other": equal[a].mean(),
                    "equal_human": equal.SB.mean(),
                    "equal_diff": (equal[a] - equal.C1).mean(),
                    "strict_n": len(complete),
                    "strict_diff": delta.loc[complete].mean(),
                    "strict_short_c1": 100 * clean_short.short.sum() / clean_short.turns.sum(),
                    "nocap_n": len(uncapped),
                    "nocap_diff": (uncapped[a] - uncapped.C1).mean(),
                }
            )
    table = pd.DataFrame(contrasts)
    table["sim_low"], table["sim_high"] = simultaneous(
        pd.concat(differences, axis=1), h.topic_group
    )
    table.to_csv(DATA / "sensitivity.csv", index=False)
    check = pd.read_csv(DATA / "contrasts.csv").rename(
        columns={"model": "batch", "architecture": "other"}
    )
    pair = table.merge(check, on=["batch", "prompt", "other"], validate="1:1")
    assert len(pair) == 36 and np.allclose(pair.difference, pair.estimate)
    published = pd.read_csv(DATA / "conditions.csv").rename(columns={"model": "batch"})
    joined = published.merge(agg.reset_index(), on=keys, validate="1:1", suffixes=("_ref", ""))
    assert len(joined) == 54
    for col, source in [
        ("jsd", "mean_jsd"),
        ("pooled_jsd", "pooled_jsd_ref"),
        ("turns", "turns_ref"),
        ("units", "units_ref"),
        ("solo", "standalone"),
        ("opener", "turn_opener"),
    ]:
        assert np.allclose(joined[col], joined[source])
    print(
        table[
            [
                "batch",
                "prompt",
                "other",
                "difference",
                "equal_diff",
                "strict_diff",
                "nocap_n",
                "sim_low",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print("equal mean scores", paired.groupby("arch").equal.mean())
    print("min k, median k", paired.k.min(), paired.k.median())


if __name__ == "__main__":
    analyze()
