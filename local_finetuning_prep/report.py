import json
from pathlib import Path

def estimate_tokens(text):
    # Rough English-oriented estimate; use the target tokenizer for exact counts.
    return max(1, round(len(text) / 4))

def build_report(records, errors_count, warnings_count, dropped_count):
    char_counts = []
    token_estimates = []

    for r in records:
        text = "\n".join(m["content"] for m in r["messages"])
        char_counts.append(len(text))
        token_estimates.append(estimate_tokens(text))

    return {
        "examples": len(records),
        "dropped_duplicates_or_empty": dropped_count,
        "validation_errors": errors_count,
        "warnings": warnings_count,
        "average_characters": round(sum(char_counts) / len(char_counts), 2) if char_counts else 0,
        "max_characters": max(char_counts, default=0),
        "estimated_total_tokens": sum(token_estimates),
        "estimated_average_tokens": round(sum(token_estimates) / len(token_estimates), 2) if token_estimates else 0,
        "format": "chat SFT JSONL",
    }

def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
