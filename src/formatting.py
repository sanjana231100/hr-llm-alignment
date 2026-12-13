"""Shared Human/Assistant text used by SFT, the reward model, and DPO."""

ASSISTANT_MARK = "\n\nAssistant:"


def format_prompt(user: str) -> str:
    return f"\n\nHuman: {user}{ASSISTANT_MARK}"


def format_completion(assistant: str) -> str:
    if assistant.startswith(" "):
        return assistant
    return f" {assistant}"


def format_dialogue(user: str, assistant: str) -> str:
    return format_prompt(user) + format_completion(assistant)


def uses_hr_template(text: str) -> bool:
    return "\n\nHuman:" in text and ASSISTANT_MARK in text
