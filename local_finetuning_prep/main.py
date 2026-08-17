import argparse
import json
from pathlib import Path

from .cleaner import load_records, clean_records
from .validator import validate_messages
from .splitter import split_records
from .report import build_report, save_json

def write_jsonl(records, path):
    Path(path).write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
        encoding="utf-8"
    )

def prepare(input_path, output_dir, validation_ratio=0.1):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw = load_records(input_path)
    cleaned, dropped = clean_records(raw)

    valid = []
    errors_count = 0
    warnings_count = 0
    rejected = []

    for idx, record in enumerate(cleaned):
        errors, warnings = validate_messages(record)
        errors_count += len(errors)
        warnings_count += len(warnings)

        if errors:
            rejected.append({"index": idx, "errors": errors})
        else:
            valid.append(record)

    train, validation = split_records(valid, validation_ratio)

    write_jsonl(train, output_dir / "train.jsonl")
    write_jsonl(validation, output_dir / "validation.jsonl")

    report = build_report(valid, errors_count, warnings_count, dropped)
    report["input_examples"] = len(raw)
    report["accepted_examples"] = len(valid)
    report["rejected_examples"] = len(rejected)
    report["train_examples"] = len(train)
    report["validation_examples"] = len(validation)
    report["rejected_records"] = rejected

    save_json(report, output_dir / "dataset_report.json")
    return report

def main():
    parser = argparse.ArgumentParser(description="Prepare SFT JSONL datasets.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    args = parser.parse_args()

    report = prepare(args.input, args.output_dir, args.validation_ratio)
    print(json.dumps(report, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
