"""Prompt-token masks for completion-only loss.

TRL 0.24 applies the same rule when `completion_only_loss` is set and the batch
has a `completion_mask`: label positions with mask 0 are ignored.
"""


def find_subsequence(sequence: list[int], pattern: list[int]) -> int | None:
    if not pattern or len(pattern) > len(sequence):
        return None
    width = len(pattern)
    for start in range(len(sequence) - width + 1):
        if sequence[start : start + width] == pattern:
            return start
    return None


def completion_mask(input_ids: list[int], template_ids: list[int]) -> list[int]:
    """1 after the response template, 0 on the template and everything before it."""
    start = find_subsequence(list(input_ids), list(template_ids))
    mask = [0] * len(input_ids)
    if start is None:
        return mask
    answer_start = start + len(template_ids)
    for index in range(answer_start, len(input_ids)):
        mask[index] = 1
    return mask


def mask_from_prompt_prefix(input_ids: list[int], prompt_ids: list[int]) -> list[int]:
    ids = list(input_ids)
    prompt = list(prompt_ids)
    if prompt and ids[: len(prompt)] == prompt and len(ids) > len(prompt):
        return [0] * len(prompt) + [1] * (len(ids) - len(prompt))
    return [0] * len(ids)


def prepare_completion_example(
    input_ids: list[int],
    template_ids: list[int],
    prompt_ids: list[int],
    max_length: int | None,
    eos_id: int | None = None,
) -> dict:
    """Build input ids and a completion mask. Prompt tokens stay at 0."""
    ids = list(input_ids)
    if eos_id is not None and (not ids or ids[-1] != eos_id):
        ids.append(eos_id)
    mask = mask_from_prompt_prefix(ids, prompt_ids)
    if not any(mask):
        mask = completion_mask(ids, template_ids)
    if max_length is not None and len(ids) > max_length:
        ids = ids[:max_length]
        mask = mask[:max_length]
    return {"input_ids": ids, "completion_mask": mask}


def labels_from_mask(input_ids: list[int], mask: list[int], ignore_index: int = -100) -> list[int]:
    if len(input_ids) != len(mask):
        raise ValueError("input_ids and mask must be the same length")
    return [token if flag else ignore_index for token, flag in zip(input_ids, mask)]


def keep_trainable(examples: list[dict]) -> tuple[list[dict], int]:
    kept = [example for example in examples if any(example["completion_mask"])]
    return kept, len(examples) - len(kept)
