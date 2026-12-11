from eval.winrate import aggregate, compare_pair, comparison_table, decide, parse_ab, summarize_pair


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


def test_x_versus_y_counts_x_when_both_orders_pick_x():
    # First call places X in slot A. Second call places X in slot B.
    # Both orders prefer X: the letters are A, then B.
    assert compare_pair("sft", "base", "A", "B") == "sft"
    assert compare_pair("sft", "base", "B", "A") == "base"
    assert compare_pair("dpo", "base", "A", "B") == "dpo"
    summary = summarize_pair(
        [compare_pair("sft", "base", "A", "B"), compare_pair("sft", "base", "B", "A"), "tie"],
        "sft",
        "base",
    )
    assert summary["left_wins"] == 1
    assert summary["right_wins"] == 1
    rows = comparison_table(
        "sft",
        "base",
        [compare_pair("sft", "base", "A", "B")],
    )
    values = {metric: value for metric, label, value in rows}
    assert values["sft_wins"] == 1
    assert values["base_wins"] == 0
    assert rows[0][1] == "sft_vs_base"
