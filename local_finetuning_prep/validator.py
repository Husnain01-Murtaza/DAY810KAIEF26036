from .pii_checker import detect_pii
from .schema import VALID_ROLES

def validate_messages(record, max_chars=20000):
    errors = []
    warnings = []
    messages = record.get("messages", [])

    if not messages:
        errors.append("No messages.")
        return errors, warnings

    total_chars = 0
    previous = None

    for i, msg in enumerate(messages):
        role = msg.get("role")
        content = msg.get("content", "")

        if role not in VALID_ROLES:
            errors.append(f"Invalid role at message {i}: {role}")

        if not isinstance(content, str) or not content.strip():
            errors.append(f"Empty content at message {i}")

        total_chars += len(content)

        if previous == "assistant" and role == "assistant":
            warnings.append("Consecutive assistant messages.")

        previous = role

    if messages[0].get("role") not in {"system", "user"}:
        errors.append("Conversation should start with system or user.")

    if not any(m.get("role") == "assistant" for m in messages):
        errors.append("Conversation has no assistant response.")

    if total_chars > max_chars:
        warnings.append("Conversation is unusually long.")

    all_text = " ".join(m.get("content", "") for m in messages)
    pii = detect_pii(all_text)
    if pii:
        warnings.append("Potential PII detected: " + ", ".join(pii))

    return errors, warnings
