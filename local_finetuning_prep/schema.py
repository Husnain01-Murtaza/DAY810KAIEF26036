from dataclasses import dataclass
from typing import List, Dict

VALID_ROLES = {"system", "user", "assistant"}

@dataclass
class RecordResult:
    record: Dict
    errors: List[str]
    warnings: List[str]
