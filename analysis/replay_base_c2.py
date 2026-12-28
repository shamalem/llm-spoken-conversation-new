"""Replay saved OLMo Base C2 attempts and compare the same prompts and targets."""

import argparse
import collections
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from analysis.analyze import conversation_turns
from analysis.base_quality import flags
from analysis.swda import load_metadata
from generation.base_c2 import MODEL, REV
from generation.base_c2 import build as writer
from generation.base_v2.c3 import build as agent
from generation.cleaning import LABELS
from generation.run_context import source_hash
from generation.runner import Job, _converse
from generation.sampling import load_target_ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Rerun private directory")
    parser.add_argument("--original", type=Path, required=True, help="Original C2-P1 directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--architecture", choices=["C2", "C3"], default="C2")
    args = parser.parse_args()
    arch = args.architecture
    build = agent if arch == "C3" else writer
    if not __debug__:
        raise RuntimeError("Replay checks require assertions")
    root = args.root
    orig = args.original
    path = root / f"base-{arch.lower()}-v2/{arch}-P1"
    metrics = []
    job = Job(f"{arch}-P1", path, [], load_metadata())
    manifest = json.loads((path / "run_manifest.meta").read_text(encoding="utf-8"))
    identity = manifest["identity"]
    assert identity["source_sha256"] == source_hash()
    assert identity["models"][LABELS[0]] == {"name": MODEL, "revision": REV}
    ids = load_target_ids()
    files = list(path.glob("*.json"))
    assert {int(p.stem) for p in files} == set(ids)
    tot = collections.Counter()
    for p in sorted(files):
        d = json.loads(p.read_text(encoding="utf-8"))
        o = json.loads((orig / p.name).read_text(encoding="utf-8"))
        c = d["conversation_no"]
        assert d["run_id"] == manifest["run_id"] and d["run"]["identity"] == identity
        for k in [
            "condition",
            "conversation_no",
            "conversation_seed",
            "topic",
            "persona_a",
            "persona_b",
            "sb_prompt",
        ]:
            assert d[k] == o[k], (c, k)
        rows = [
            json.loads(line)
            for line in (root / "generation_raw" / d["run_id"] / f"{c}.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        q = iter(rows)

        def replay(prompt, q=q, **kwargs):
            r = next(q)
            assert prompt == r["messages"] and r["info"]["raw_output"] is not None
            assert prompt.endswith(r["speaker"] + ":")
            assert all(r["decoding"][k] == v for k, v in kwargs.items() if k != "stop_labels")
            return r["response"], r["info"]

        history, end, counters = _converse(
            SimpleNamespace(**d["decoding"]),
            dict.fromkeys(LABELS, replay),
            build,
            {k: v for k, v in d["decoding"].items() if k not in ("temperature", "max_turns")},
            *job.speakers(c),
            c,
        )
        assert (
            next(q, None) is None
            and [list(t) for t in history] == d["turns"]
            and end == d["ended_by"]
            and counters == d["quality_counters"]
        )
        turns = [s for _, s in history[2:]]
        tot.update(
            dict(
                attempts=len(rows),
                turns=len(turns),
                words=sum(len(s.split()) for s in turns),
                flagged=sum(any(flags(s).values()) for s in turns),
                duplicates=len(turns) - len(set(turns)),
                **counters,
            )
        )
        tot[end] += 1
        cleaned = [t for _, t in conversation_turns(d)]
        stripped = [re.sub(r"^\s*\(\d+\)\s*", "", t) for t in cleaned]
        metrics.append(
            {
                "target_id": c,
                "attempts": len(rows),
                "generated": len(turns),
                "exact_repeats": len(turns) - len(set(turns)),
                "numbered": sum(x != y for x, y in zip(cleaned, stripped, strict=True)),
                "mean_no_numbers": pd.Series(
                    [len(t.split()) for t in stripped if t], dtype=float
                ).mean(),
                "newlines": sum("\n" in r["info"]["raw_output"] for r in rows),
            }
        )
    print("Verified", len(files), tot)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
