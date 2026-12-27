"""Matched production comparison. Run after mixed_listener and DialogTag export."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.backchannel_positions import classify_turn, conversation_counts
from analysis.evaluate_generated import load_conversations, load_switchboard_reference
from generation.sampling import load_target_ids


def paired(a, b):
    delta = np.asarray(b) - np.asarray(a)
    rng = np.random.default_rng(512)
    low, high = np.quantile(rng.choice(delta, (20000, len(delta))).mean(axis=1), [0.025, 0.975])
    nz = delta[delta != 0]
    n = len(nz)
    if n <= 15:
        signs = 2 * ((np.arange(2**n)[:, None] >> np.arange(n)) & 1) - 1
        correction = 0
    else:
        signs = rng.choice([-1, 1], (50000, n))
        correction = 1
    hits = np.sum(abs(signs @ nz) >= abs(nz.sum()) - 1e-12)
    return {
        "mean_A": np.mean(a),
        "mean_B": np.mean(b),
        "difference": delta.mean(),
        "lower": low,
        "upper": high,
        "p": (hits + correction) / (len(signs) + correction),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    out = args.out
    audit = pd.read_csv(out / "calls.csv")
    frames = {}
    signals = []
    for v in ["SB", "A", "B"]:
        folder = args.root / "production" / f"mixed-{v}"
        calls = load_switchboard_reference() if v == "SB" else load_conversations(folder)
        frame = pd.DataFrame([conversation_counts(v, c) for c in calls]).rename(
            columns={"conversation_no": "target_id"}
        )
        frame = frame.set_index("target_id").sort_index()
        assert list(frame.index) == sorted(load_target_ids())
        frames[v] = frame
        if v == "SB":
            continue
        rows = audit[audit.variant == v].set_index("target_id").sort_index()
        assert rows.turns.equals(frame.turns) and rows.lexical_standalone.equals(frame.standalone)
        frame["words_per_turn"] = rows.words / frame.turns
        for i in frame.index:
            d = json.loads((folder / "C5-P1" / f"{i}.json").read_text("utf8"))
            for j, e in enumerate(d["events"]):
                if e["kind"] == "backchannel":
                    signals.append(
                        {
                            "variant": v,
                            "target_id": i,
                            "event": j,
                            "model": d["models"][e["speaker"]],
                            "words": len(e["text"].split()),
                            "position": classify_turn(e["text"]) or "unmarked",
                        }
                    )
    assert len(signals) == audit.signals.sum()
    pd.DataFrame(signals).to_csv(out / "signals.csv", index=False)
    pd.concat(frames.values()).to_csv(out / "positions.csv")
    for v in "AB":
        tags = pd.read_csv(out / f"tags-{v}.csv").set_index("target_id").sort_index()
        assert tags.index.equals(frames[v].index)
        assert np.allclose(
            tags.Backchannel * tags.units,
            tags[["tagged_standalone", "tagged_opener", "tagged_other"]].sum(axis=1),
        )
        f = frames[v].join(tags.drop(columns="condition"))
        f["standalone_pct"] = 100 * f.standalone / f.turns
        f["opener_pct"] = 100 * f.turn_opener / f.turns
        f["tag_pct"] = 100 * f.Backchannel
        frames[v] = f
    metrics = ["standalone_pct", "opener_pct", "tag_pct", "jsd", "turns", "words_per_turn"]
    pd.DataFrame({k: paired(frames["A"][k], frames["B"][k]) for k in metrics}).T.to_csv(
        out / "paired.csv", index_label="metric"
    )


if __name__ == "__main__":
    main()
