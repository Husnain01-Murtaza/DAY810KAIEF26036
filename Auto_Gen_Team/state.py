from dataclasses import dataclass, field
from typing import List

@dataclass
class TeamState:
    task: str
    plan: str = ""
    code: str = ""
    review: str = ""
    test_result: str = ""
    iteration: int = 0
    status: str = "planning"
    history: List[str] = field(default_factory=list)

    def log(self, message):
        self.history.append(message)
