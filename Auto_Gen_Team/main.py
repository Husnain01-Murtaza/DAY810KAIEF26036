from .state import TeamState
from .agents import Planner, Coder, Reviewer, Tester

class AutonomousTeam:
    def __init__(self, max_iterations=3):
        self.planner = Planner()
        self.coder = Coder()
        self.reviewer = Reviewer()
        self.tester = Tester()
        self.max_iterations = max_iterations

    def run(self, task):
        state = TeamState(task=task)
        self.planner.run(state)

        while state.iteration < self.max_iterations and state.status != "done":
            state.iteration += 1
            if state.status == "coding":
                self.coder.run(state)
            if state.status == "reviewing":
                self.reviewer.run(state)
            if state.status == "testing":
                self.tester.run(state)

        if state.status != "done":
            state.status = "stopped"
            state.log("Safety limit reached; workflow stopped.")
        return state

if __name__ == "__main__":
    task = input("Describe a small Python task: ").strip()
    result = AutonomousTeam().run(task)
    print("\nSTATUS:", result.status)
    print("PLAN:", result.plan)
    print("CODE:\n", result.code)
    print("REVIEW:", result.review)
    print("TEST:", result.test_result)
    print("ITERATIONS:", result.iteration)
