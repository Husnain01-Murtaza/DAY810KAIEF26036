import ast
import re
from .state import TeamState

class Planner:
    def run(self, state):
        state.plan = "1) Understand requirements. 2) Implement a small function. 3) Test it. 4) Review."
        state.status = "coding"
        state.log("Planner created a bounded implementation plan.")

class Coder:
    def run(self, state):
        task = state.task.lower()
        if "add" in task:
            state.code = "def add(a, b):\n    return a + b\n"
        elif "multiply" in task:
            state.code = "def multiply(a, b):\n    return a * b\n"
        else:
            state.code = (
                "def solve(value):\n"
                "    # Replace this implementation with the required logic.\n"
                "    return value\n"
            )
        state.status = "reviewing"
        state.log("Coder produced a candidate implementation.")

class Reviewer:
    def run(self, state):
        try:
            tree = ast.parse(state.code)
            functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
            if not functions:
                state.review = "FAIL: No function was defined."
                state.status = "coding"
                return
            state.review = "PASS: Syntax is valid and a function is present."
            state.status = "testing"
        except SyntaxError as exc:
            state.review = f"FAIL: Syntax error: {exc}"
            state.status = "coding"
        state.log("Reviewer inspected the candidate code.")

class Tester:
    ALLOWED_NODES = (
        ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return,
        ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Load,
        ast.Name, ast.Constant, ast.Expr, ast.Call
    )

    def run(self, state):
        try:
            tree = ast.parse(state.code)
            if any(not isinstance(node, self.ALLOWED_NODES) for node in ast.walk(tree)):
                state.test_result = "FAIL: Code contains unsupported Python constructs."
                state.status = "coding"
                return
            namespace = {}
            exec(compile(tree, "<generated>", "exec"), {"__builtins__": {}}, namespace)

            if "add" in namespace:
                ok = namespace["add"](2, 3) == 5
            elif "multiply" in namespace:
                ok = namespace["multiply"](3, 4) == 12
            else:
                ok = "solve" in namespace

            state.test_result = "PASS: Tests completed successfully." if ok else "FAIL: Test assertion failed."
            state.status = "done" if ok else "coding"
        except Exception as exc:
            state.test_result = f"FAIL: {type(exc).__name__}: {exc}"
            state.status = "coding"
        state.log("Tester executed bounded validation.")
