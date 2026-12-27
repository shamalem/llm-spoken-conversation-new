"""Small deterministic checks for workshop analyses and blind forms."""

import json

import numpy as np
import pandas as pd
import pytest

from analysis import workshop_study as study
from analysis.a5_results import paired
from analysis.workshop_overlap import grams
from analysis.workshop_summary import merge_acts


def test_sparse_paired_test():
    assert paired([1, 2], [1, 2])["p"] == 1
    assert paired([0, 0, 0, 0], [0, 1, 1, 1])["p"] == 0.25


def test_merge_only_first_two_and_preserve_mass():
    original = np.array([0.12, 0.38, 0.03, 0.47])
    np.testing.assert_allclose(merge_acts(original), [0.5, 0.03, 0.47])
    assert original[0] == 0.12


def test_overlap_respects_turn_boundaries():
    turns = ["Is that, true?", "Yes, it is."]
    assert [g for turn in turns for g in grams(turn, 3)] == ["is that true", "yes it is"]
    assert list(grams("Well... well, well!", 2)) == ["well well", "well well"]


def test_forms_are_blinded_and_swapped(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(study, "ROOT", tmp_path)

    def calls(word, condition):
        return [
            {
                "conversation_no": i,
                "condition": condition,
                "turns": [(j % 2, (word + " ") * 10) for j in range(12)],
            }
            for i in range(18)
        ]

    monkeypatch.setattr(study, "load_switchboard_reference", lambda: calls("human", "SB"))
    monkeypatch.setattr(study, "load_conversations", lambda c: calls("machine", c))
    study.build("C1-P1", "C5-P1")
    key = pd.read_csv(tmp_path / "researcher-key.csv")
    assert key.target.nunique() == 16
    assert (key.groupby(["condition", "form", "correct"]).size() == 4).all()
    for form in "AB":
        text = (tmp_path / f"form-{form}.html").read_text("utf8")
        assert "researcher-key" not in text
        trials = json.loads(text.split("const trials=")[1].split(", answers=")[0])
        for item in key[key.form == form].itertuples():
            assert trials[item.item - 1]["LR".index(item.correct)][0].startswith("human")
    assert (key[key.form == "A"].correct.values != key[key.form == "B"].correct.values).all()
    path = tmp_path / "mock.csv"
    key[key.form == "B"][["form", "item", "correct"]].rename(columns={"correct": "choice"}).to_csv(
        path, index=False
    )
    study.score([path])
    assert "1.0 accuracy" in capsys.readouterr().out
    path.write_text("form,item,choice\nA,1,L\n")
    with pytest.raises(ValueError):
        study.score([path])
