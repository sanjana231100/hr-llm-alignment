from eval.winrate import aggregate, decide, parse_ab


def test_parse_ab():
    assert parse_ab("A") == "A"
    assert parse_ab("b.") == "B"
    assert parse_ab("Answer: B") == "B"
    assert parse_ab("both are fine") is None
    assert parse_ab("") is None
    assert parse_ab(None) is None


def test_both_orders_must_agree():
    assert decide("A", "B") == "dpo"
    assert decide("B", "A") == "sft"
    assert decide("A", "A") == "tie"
    assert decide("B", "B") == "tie"
    assert decide(None, "B") == "tie"


def test_always_picking_the_first_slot_is_a_tie():
    assert decide("A", "A") == "tie"


def test_win_rate_excludes_ties():
    summary = aggregate(["dpo", "dpo", "sft", "tie", "tie"])
    assert summary["wins"] == 2
    assert summary["losses"] == 1
    assert summary["ties"] == 2
    assert summary["n"] == 5
    assert summary["win_rate"] == 2 / 3


def test_all_ties_have_no_win_rate():
    summary = aggregate(["tie", "tie"])
    assert summary["win_rate"] is None
    assert summary["n"] == 2
