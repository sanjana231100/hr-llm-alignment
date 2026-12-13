from src.formatting import format_dialogue, format_prompt
from src.sft.masking import (
    completion_mask,
    keep_trainable,
    labels_from_mask,
    prepare_completion_example,
)


def test_template_mask_ignores_prompt_and_marker():
    ids = [1, 9, 9, 2, 3, 4]
    mask = completion_mask(ids, [2, 3])
    assert mask == [0, 0, 0, 0, 0, 1]
    assert labels_from_mask(ids, mask) == [-100, -100, -100, -100, -100, 4]


def test_missing_template_masks_everything():
    assert completion_mask([1, 2, 3], [9]) == [0, 0, 0]
    assert labels_from_mask([1, 2, 3], [0, 0, 0]) == [-100, -100, -100]


def test_prefix_fallback_and_truncation_stay_aligned():
    example = prepare_completion_example(
        input_ids=[1, 2, 3, 4, 5],
        template_ids=[9],
        prompt_ids=[1, 2, 3],
        max_length=4,
        eos_id=None,
    )
    assert example["input_ids"] == [1, 2, 3, 4]
    assert example["completion_mask"] == [0, 0, 0, 1]
    assert labels_from_mask(example["input_ids"], example["completion_mask"]) == [-100, -100, -100, 4]


def test_template_used_when_prompt_is_not_a_prefix():
    example = prepare_completion_example(
        input_ids=[1, 9, 9, 2, 3, 4],
        template_ids=[2, 3],
        prompt_ids=[8, 8],
        max_length=None,
        eos_id=None,
    )
    assert example["completion_mask"] == [0, 0, 0, 0, 0, 1]


def test_eos_is_part_of_the_completion():
    example = prepare_completion_example(
        input_ids=[1, 2, 3, 4],
        template_ids=[9],
        prompt_ids=[1, 2],
        max_length=None,
        eos_id=7,
    )
    assert example["input_ids"][-1] == 7
    assert example["completion_mask"][-1] == 1


def test_rows_without_completion_tokens_are_dropped():
    kept, dropped = keep_trainable(
        [
            {"completion_mask": [0, 0]},
            {"completion_mask": [0, 1]},
        ]
    )
    assert dropped == 1
    assert len(kept) == 1


def test_dialogue_string_matches_the_sft_template():
    assert format_prompt("Pay?") == "\n\nHuman: Pay?\n\nAssistant:"
    assert format_dialogue("Pay?", "Weekly.") == "\n\nHuman: Pay?\n\nAssistant: Weekly."
