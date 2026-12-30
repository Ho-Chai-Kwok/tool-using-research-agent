import pytest
from pydantic import ValidationError

from research_agent.calculator import CALCULATOR, calculate
from research_agent.llm import ToolCall
from research_agent.tools import ToolRegistry


@pytest.mark.parametrize(
    ("expression", "expected"),
    [("2 + 3 * 4", "14"), (" (2 + 3) * -4", "-20"), ("7 / 2", "3.5")],
)
def test_evaluates_arithmetic(expression: str, expected: str) -> None:
    assert calculate(expression) == expected


@pytest.mark.parametrize(
    ("expression", "message"),
    [
        ("__import__('os')", "only numbers"),
        ("9 ** 9", "only numbers"),
        ("True + 1", "only numbers"),
        ("2 +", "not valid"),
        ("1 / 0", "division by zero"),
        ("1e308 * 10", "too large"),
    ],
)
def test_rejects_anything_else_with_a_clear_error(expression: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        calculate(expression)


def test_calculator_tool_runs_through_the_registry() -> None:
    call = ToolCall("call_1", "calculator", {"expression": "(2 + 3) * 4"})
    assert ToolRegistry([CALCULATOR]).run(call) == "20"


def test_deepest_expression_within_the_cap_still_evaluates() -> None:
    assert CALCULATOR.run({"expression": "-" * 199 + "1"}) == "-1"


@pytest.mark.parametrize("expression", ["", "1" * 201])
def test_calculator_tool_rejects_empty_and_overlong_expressions(expression: str) -> None:
    with pytest.raises(ValidationError, match="expression"):
        CALCULATOR.run({"expression": expression})
