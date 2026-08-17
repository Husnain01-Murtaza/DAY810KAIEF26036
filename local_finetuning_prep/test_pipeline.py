import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parents[1]))

from app.cleaner import to_messages, clean_records
from app.validator import validate_messages
from app.pii_checker import detect_pii
from app.main import prepare

def test_instruction_conversion():
    r = to_messages({"instruction": "Hello", "output": "Hi"})
    assert r[0]["role"] == "user"
    assert r[1]["role"] == "assistant"

def test_validation():
    errors, _ = validate_messages({"messages": [
        {"role": "user", "content": "Question"},
        {"role": "assistant", "content": "Answer"}
    ]})
    assert errors == []

def test_pii_detection():
    assert "email" in detect_pii("Contact test@example.com")

def test_pipeline(tmp_path):
    source = tmp_path / "data.jsonl"
    source.write_text('{"prompt":"Q","response":"A"}\n{"prompt":"Q2","response":"A2"}\n', encoding="utf-8")
    report = prepare(source, tmp_path / "out", 0.5)
    assert report["accepted_examples"] == 2
    assert (tmp_path / "out" / "train.jsonl").exists()
    assert (tmp_path / "out" / "validation.jsonl").exists()
