import re

PATTERNS = {
    "email": re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I),
    "phone": re.compile(r"(?<!\d)(?:\+?\d[\d\s().-]{7,}\d)(?!\d)"),
    "url": re.compile(r"https?://\S+|www\.\S+", re.I),
}

def detect_pii(text: str):
    found = []
    for name, pattern in PATTERNS.items():
        if pattern.search(text or ""):
            found.append(name)
    return found
