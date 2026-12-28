"""Rebuild the expanded paper's numeric inputs from the original tagger checkpoint.

The generated files and classifier outputs stay local. Only turn counts, act
histograms, quality counters and ID-level metadata enter the numeric supplement.
"""

import hashlib
import json
import re
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

import pandas as pd

from analysis import dialogue_acts as da
from analysis import swda
from analysis.analyze import conversation_turns
from analysis.backchannel_positions import classify_turn
from generation.sampling import load_target_ids

ROOT = Path("_private/gemma-dialogue-8c49287")
OUT = Path("results/workshop-expanded/data")
PATHS = {
    "vicuna-mistral": Path("data/generated"),
    "olmo-qwen": Path("_private/workshop-backups/olmo3-7b-instruct"),
    "qwen-gemma": ROOT / "data/generated_workshop/qwen35-9b",
    "gemma": ROOT / "extension/data/generated_workshop/gemma4-31b-it",
    "A5-A": Path("_private/mixed-512/_private/production/mixed-A"),
    "A5-B": Path("_private/mixed-512/_private/production/mixed-B"),
    "Base": Path("_private/matched-v2"),
}


def read_tags(db, name, units, identity):
    digest = hashlib.sha256()
    for text in units:
        data = text.encode("utf8")
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    manifest = json.loads(
        db.execute("SELECT manifest FROM manifests WHERE stream=?", (name,)).fetchone()[0]
    )
    if manifest != {"identity": identity, "count": len(units), "stream_sha256": digest.hexdigest()}:
        raise ValueError(f"Different text or classifier in {name}")
    labels = []
    for offset, payload in db.execute(
        "SELECT batch_offset,labels FROM predictions WHERE stream=? ORDER BY batch_offset", (name,)
    ):
        batch = json.loads(payload)
        if offset != len(labels) or len(batch) != min(32, len(units) - offset):
            raise ValueError(f"Incomplete stream {name}")
        labels.extend(da.FINE_TO_COARSE[v] for v in batch)
    assert len(labels) == len(units)
    print(name, len(labels), flush=True)
    return labels


def features(turns):
    sizes = [len(t.split()) for _, t in turns]
    assert all(sizes)
    pos = [classify_turn(t) for _, t in turns]
    labels = [s.replace(" ", "").removeprefix("Participant") for s, _ in turns]
    merged = []
    for s, t in turns:
        if merged and merged[-1][0] == s:
            merged[-1] = (s, merged[-1][1] + " " + t)
        else:
            merged.append((s, t))
    flagged = re.compile(r"\b(?:You|Partner|Participant[AB])\s*:|([a-z]{2,12})\1{4,}", re.I)
    return {
        "artifact_turns": sum(bool(flagged.search(t)) for _, t in turns),
        "merged_turns": len(merged),
        "merged_solo": sum(classify_turn(t) == "standalone" for _, t in merged),
        "merged_short": sum(len(t.split()) <= 3 for _, t in merged),
        "merged_open": sum(classify_turn(t) == "turn_opener" for _, t in merged),
        "nasal": sum(
            bool(re.fullmatch(r"(?:uh-?\s?huh|mm+[\s-]?hmm?)[\s,.!?]*", t.strip(), re.I))
            for _, t in turns
        ),
        "unknown_speaker": sum(s not in ("A", "B") for s in labels),
        "adjacent_same": sum(labels[i] == labels[i - 1] for i in range(1, len(labels))),
        "turns": len(turns),
        "words": sum(sizes),
        "short": sum(n <= 3 for n in sizes),
        "single": sum(n == 1 for n in sizes),
        "solo": pos.count("standalone"),
        "opener": pos.count("turn_opener"),
        "repeat": len(turns) - len({t.lower().strip() for _, t in turns}),
        "solo_with_return": sum(
            pos[i] == "standalone" and turns[i - 1][0] == turns[i + 1][0] != turns[i][0]
            for i in range(1, len(turns) - 1)
        ),
    }


def collect():
    ids = set(load_target_ids())
    meta = swda.load_metadata()
    topics = sorted({meta[i]["topic_description"] for i in ids})
    assert len(ids) == 50 and len(topics) == 48
    rows = []
    actions = []

    def append(batch, condition, i, turns, labels, caps=0, cap_size=0, ending=""):
        freq = Counter(labels)
        rows.append(
            {
                "batch": batch,
                "condition": condition,
                "target_id": i,
                "topic_group": topics.index(meta[i]["topic_description"]) + 1,
                **features(turns),
                "caps": caps,
                "token_limit": cap_size,
                "ending": ending,
                **{act: freq[act] for act in da.COARSE_LABELS},
            }
        )

    identity = json.loads((ROOT / "inventory.json").read_text("utf8"))["model"]
    with closing(
        sqlite3.connect((ROOT / "checkpoints.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        humans = sorted(
            (swda.conversation_no_of(f), swda.parse_conversation(f))
            for f in swda.iter_conversation_files()
        )
        assert len(humans) == 1155
        groups = [[s for _, t in ts for s in da.sentence_units(t)] for _, ts in humans]
        labels = read_tags(db, "common", [s for g in groups for s in g], identity)
        offset = 0
        ref = Counter()
        for (i, ts), units in zip(humans, groups, strict=True):
            tags = labels[offset : offset + len(units)]
            offset += len(units)
            if i in ids:
                append("Human", "SB", i, ts, tags)
            else:
                ref.update(tags)
        jobs = [(k, "generated-" + k, "C") for k in list(PATHS)[:3]]
        jobs.extend(
            [
                ("gemma", "original", ("C1", "C2", "C3")),
                ("gemma", "gemma-c4", "C4"),
                ("A5-A", "mixed512-A", "C5"),
                ("A5-B", "mixed512-B", "C5"),
                ("Base", "base-c2-tags", "C2"),
                ("Base", "base-c3-tags", "C3"),
            ]
        )
        for name, stream, prefix in jobs:
            records = []
            texts = []
            for f in sorted(PATHS[name].glob("*/*.json")):
                if not f.parent.name.startswith(prefix):
                    continue
                source = json.loads(f.read_text("utf8"))
                assert (
                    f.parent.name == source["condition"]
                    and int(f.stem) == source["conversation_no"] in ids
                )
                turns = conversation_turns(source)
                start = len(texts)
                texts.extend(s for _, t in turns for s in da.sentence_units(t))
                records.append((source, turns, start, len(texts)))
                if name == "A5-B":
                    events = source["events"]
                    for j, event in enumerate(events):
                        if event["kind"] != "backchannel":
                            continue
                        before, after = (
                            events[j - 1],
                            events[j + 1] if j + 1 < len(events) else None,
                        )
                        resumes = bool(
                            j
                            and after
                            and before["speaker"] == after["speaker"] != event["speaker"]
                            and before["floor_id"] == event["floor_id"] == after["floor_id"]
                        )
                        actions.append(
                            {
                                "target_id": source["conversation_no"],
                                "event": j,
                                "resumed": int(resumes),
                                "same_before": int(before["speaker"] == event["speaker"]),
                                "same_after": int(
                                    bool(after and after["speaker"] == event["speaker"])
                                ),
                            }
                        )
            if stream == "original":
                native, _ = da._validation_texts(da.load_switchboard())
                texts.extend(native)
            labels = read_tags(db, stream, texts, identity)
            for source, turns, begin, end in records:
                q = source.get("quality_counters", {})
                caps = int(
                    source.get("hit_token_cap", q.get("hit_token_cap", q.get("cap_hits", 0)))
                )
                decode = source["decoding"]
                if name not in ("Base", "A5-A", "A5-B"):
                    assert decode["temperature"] == 0.8 and decode["top_p"] == 0.95
                append(
                    name,
                    source["condition"],
                    source["conversation_no"],
                    turns,
                    labels[begin:end],
                    caps,
                    decode.get("max_new_tokens", 0),
                    source.get("ended_by", ""),
                )
    table = pd.DataFrame(rows)
    assert len(table) == 2950 and (table.groupby(["batch", "condition"]).size() == 50).all()
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "calls.csv", index=False)
    action_data = pd.DataFrame(actions)
    assert len(actions) == 128 and action_data.resumed.sum() == 76
    action_data.to_csv(OUT / "event_sequence.csv", index=False)
    pd.DataFrame([{k: ref[k] for k in da.COARSE_LABELS}]).to_csv(
        OUT / "reference_1105.csv", index=False
    )


if __name__ == "__main__":
    collect()
