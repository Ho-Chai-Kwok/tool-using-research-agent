import pytest

from research_agent.calculator import calculate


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
