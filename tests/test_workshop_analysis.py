import numpy as np
import pytest

from analysis.backchannel_positions import classify_turn, tagged_position_counts
from analysis.base_quality import flags
from analysis.paired_da_statistics import factorial_variance
from analysis.workshop_alignment import scores


def test_alignment_requires_distant_speaker_change_and_length_match():
    kv = {"yes": np.array([1.0, 0.0]), "no": np.array([0.0, 1.0])}
    turns = [(s, "yes yes yes") for s in "ABABAA"]
    assert {r["rule"] for r in scores(turns, kv)} == {"odd_lag"}
    turns[-1] = ("B", "no")
    rows = [r for r in scores(turns, kv) if r["rule"] == "cross_speaker"]
    assert {r["variant"] for r in rows} == {"full", "first15"}
    assert all(r["n_adj"] == 5 and r["n_base"] == 1 for r in rows)
    assert all(r["corrected"] == pytest.approx(0.8) for r in rows)


def test_base_screen_distinguishes_labels_and_repetition():
    assert flags("Well.\nB: Oh.")["line_label"]
    assert flags("Well. Participant_A: Oh.")["speaker_label"]
    assert flags("one two three four " * 6)["repetition"]
    assert not any(flags("I think we could meet at 3:30.").values())


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Uh-huh, yeah.", "standalone"),
        ("Right?", "standalone"),
        ("Yeah. I think so.", "turn_opener"),
        ("That sounds right.", "elsewhere"),
        ("Surely it works.", None),
        ("Yeahright", None),
    ],
)
def test_lexical_positions(text, expected):
    assert classify_turn(text) == expected


def test_tagged_positions_keep_original_turn_boundaries():
    turns = [("A", "Yeah."), ("B", "Yeah. I agree."), ("A", "I think so. Right.")]
    units = ["Yeah.", "Yeah.", "I agree.", "I think so.", "Right."]
    labels = ["b", "b", "sd", "sd", "b"]
    assert tagged_position_counts(turns, units, labels) == {
        "units": 5,
        "tagged_standalone": 1,
        "tagged_opener": 1,
        "tagged_other": 1,
    }
    with pytest.raises(ValueError, match="segmentation"):
        tagged_position_counts(turns, ["Wrong.", *units[1:]], labels)
    assert (
        tagged_position_counts(
            [("A", "That sounds interesting. I have an example.")],
            ["That sounds interesting.", "I have an example."],
            ["b", "sd"],
        )["tagged_opener"]
        == 1
    )


def test_factorial_variance_shares_and_vectorized_bootstrap():
    # Two architecture levels, two prompt levels, three repeated target IDs.
    arch = np.array([0.0, 2.0])[:, None, None]
    prompt = np.array([0.0, 1.0])[None, :, None]
    id_effect = np.array([-1.0, 0.0, 1.0])[None, None, :]
    values = arch + prompt + id_effect
    expected = np.array([12, 3, 0, 9]) / 23
    np.testing.assert_allclose(factorial_variance(values), expected)
    np.testing.assert_allclose(
        factorial_variance(np.stack([values, values * 2])), np.stack([expected, expected])
    )
