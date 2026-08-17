import csv
import json
from pathlib import Path

def load_records(path):
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".jsonl":
        records = []
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at line {line_no}: {exc}") from exc
        return records

    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else [data]

    if suffix == ".csv":
        with path.open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    raise ValueError("Supported inputs: .json, .jsonl, .csv")

def normalize_text(value):
    return " ".join(str(value or "").strip().split())

def to_messages(record):
    # Already in chat format
    if isinstance(record.get("messages"), list):
        messages = []
        for msg in record["messages"]:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", "")).strip().lower()
            content = normalize_text(msg.get("content", ""))
            messages.append({"role": role, "content": content})
        return messages

    # Instruction tuning formats
    instruction = record.get("instruction") or record.get("prompt") or record.get("question")
    output = record.get("output") or record.get("response") or record.get("answer")
    extra_input = record.get("input")

    if instruction is not None and output is not None:
        user_text = normalize_text(instruction)
        if extra_input:
            user_text += "\n\n" + normalize_text(extra_input)
        return [
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": normalize_text(output)},
        ]

    raise ValueError("Record does not contain a supported conversation format.")

def clean_records(records):
    cleaned = []
    seen = set()
    dropped = 0

    for record in records:
        messages = to_messages(record)
        messages = [m for m in messages if m["content"]]

        key = json.dumps(messages, sort_keys=True, ensure_ascii=False)
        if not messages or key in seen:
            dropped += 1
            continue

        seen.add(key)
        cleaned.append({"messages": messages})

    return cleaned, dropped
