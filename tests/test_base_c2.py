import pytest

from generation.base_c2 import complete
from generation.turnwise import generate_turn


@pytest.mark.parametrize(
    ("raw", "expected", "extra"),
    [
        (" Yeah.\nB: Sure", "Yeah.", False),
        ("Yeah. ParticipantB: I", "Yeah.", True),
        ("Uh-huh. A:", "Uh-huh.", True),
        ("Well, I think so. Maybe.", "Well, I think so. Maybe.", False),
        ("Meet at 2:30.", "Meet at 2:30.", False),
        ("B:", "", True),
    ],
)
def test_plain_turn(raw, expected, extra):
    def engine(prompt, plain):
        assert plain
        return raw, {"raw_output": raw, "hit_token_cap": False}

    text, info = complete(engine, "ParticipantA:")
    assert text == expected
    assert info["raw_output"] == raw
    assert info.get("extra_speaker", False) == extra


def test_inline_label_never_reaches_history():
    counters = {}
    result = generate_turn(
        lambda temp: complete(lambda *a, **kw: ("Sure. B: OK", {"hit_token_cap": False}), ""),
        [],
        temperature=0.8,
        counters=counters,
    )
    assert result == "Sure."
    assert counters["multi_turn_emissions"] == 1
