import pytest

from src.pairs.select import check_num_samples, reference_fallback, select_best_worst
from src.reward.filtering import cap_sorted_pairs, filter_tokenized_pairs, left_truncate
from src.reward.metrics import pairwise_accuracy


def test_left_truncate_keeps_the_end():
    assert left_truncate([1, 2, 3, 4, 5], 3) == [3, 4, 5]
    assert left_truncate([1, 2], 4) == [1, 2]


def test_identical_pairs_are_counted_and_dropped():
    pairs = [
        {"chosen_ids": [1, 2, 3, 9], "rejected_ids": [8, 2, 3, 9]},
        {"chosen_ids": [1, 2, 3], "rejected_ids": [4, 5, 6]},
        {"chosen_ids": [1, 2], "rejected_ids": [1, 2]},
    ]
    kept, stats = filter_tokenized_pairs(pairs, max_length=3)
    assert stats["n_truncated"] == 1
    assert stats["n_identical"] == 2
    assert stats["n_kept"] == 1
    assert kept[0]["chosen_ids"] == [1, 2, 3]
    assert kept[0]["rejected_ids"] == [4, 5, 6]


def test_best_and_worst_need_a_clear_margin():
    scored = [
        {"text": "short", "reward": 0.1},
        {"text": "best", "reward": 1.4},
        {"text": "mid", "reward": 0.4},
        {"text": "worst", "reward": -0.2},
    ]
    selected = select_best_worst(scored, margin_threshold=1.0)
    assert selected["chosen"] == "best"
    assert selected["rejected"] == "worst"
    assert selected["margin"] == pytest.approx(1.6)
    assert select_best_worst(scored, margin_threshold=2.0) is None


def test_equal_rewards_and_identical_text_are_dropped():
    tied = [{"text": "a", "reward": 0.2}, {"text": "b", "reward": 0.2}]
    assert select_best_worst(tied, margin_threshold=0.0) is None
    same = [{"text": "a", "reward": 1.0}, {"text": "a", "reward": 0.0}]
    assert select_best_worst(same, margin_threshold=0.0) is None


def test_tie_break_is_stable():
    scored = [
        {"text": "b", "reward": 1.0},
        {"text": "a", "reward": 1.0},
        {"text": "c", "reward": 0.0},
    ]
    selected = select_best_worst(scored, margin_threshold=0.0)
    assert selected["chosen"] == "b"
    assert selected["rejected"] == "c"


def test_reference_fallback():
    pair = reference_fallback(" the policy", " a guess")
    assert pair["chosen"] == " the policy"
    assert pair["rejected"] == " a guess"
    assert reference_fallback(" same ", "same") is None
    assert reference_fallback("answer", "   ") is None


def test_num_samples_bounds():
    assert check_num_samples(2) == 2
    assert check_num_samples(4) == 4
    with pytest.raises(ValueError):
        check_num_samples(1)
    with pytest.raises(ValueError):
        check_num_samples(5)


def test_cap_keeps_the_hash_sorted_prefix():
    ordered = sorted(
        [{"key": key} for key in ["b", "a", "d", "c"]],
        key=lambda row: row["key"],
    )
    assert [row["key"] for row in cap_sorted_pairs(ordered, 2)] == ["a", "b"]
    again = sorted(
        [{"key": key} for key in ["d", "c", "b", "a"]],
        key=lambda row: row["key"],
    )
    assert [row["key"] for row in cap_sorted_pairs(again, 2)] == ["a", "b"]
    assert cap_sorted_pairs(ordered, None) == ordered
    assert len(cap_sorted_pairs(ordered, 10)) == 4
    with pytest.raises(ValueError):
        cap_sorted_pairs(ordered, 0)


def test_pairwise_accuracy_ignores_ties():
    assert pairwise_accuracy([1.0, 0.0, 0.2], [0.0, 1.0, 0.2]) == pytest.approx(1 / 3)
    assert pairwise_accuracy([], []) is None
