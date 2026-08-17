import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))

from app.main import AutonomousTeam

def test_add_team():
    state = AutonomousTeam().run("Write an add function")
    assert state.status == "done"
    assert "def add" in state.code

def test_iteration_bound():
    state = AutonomousTeam(max_iterations=1).run("Unknown task")
    assert state.iteration <= 1
