"""Turn a Hub or JSONL row into question text and answer text."""


def qa_from_example(example: dict) -> tuple[str, str] | None:
    messages = example.get("messages")
    if messages:
        users = []
        assistants = []
        for message in messages:
            role = message.get("role")
            content = (message.get("content") or "").strip()
            if role == "user" and content:
                users.append(content)
            elif role == "assistant" and content:
                assistants.append(content)
        if users or assistants:
            return "\n".join(users), "\n".join(assistants)
    if example.get("user") or example.get("assistant"):
        return (example.get("user") or "").strip(), (example.get("assistant") or "").strip()
    if example.get("question") or example.get("answer"):
        return (example.get("question") or "").strip(), (example.get("answer") or "").strip()
    return None
