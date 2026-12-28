"""Safe arithmetic for the calculator tool: expressions are parsed, never passed to eval()."""

import ast
import math
import operator

from pydantic import BaseModel, Field

from research_agent.tools import Tool

# No power operator: a short input such as 9**9**9 could hang the process.
_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def _evaluate(node: ast.expr) -> int | float:
    """Walk the syntax tree, accepting only the node types listed here."""
    match node:
        # The type check is exact because bool is a subclass of int.
        case ast.Constant(value=value) if type(value) in (int, float):
            return value  # type: ignore[return-value]
        case ast.UnaryOp(op=ast.USub(), operand=operand):
            return -_evaluate(operand)
        case ast.BinOp(left=left, op=op, right=right) if type(op) in _BINARY:
            result: int | float = _BINARY[type(op)](_evaluate(left), _evaluate(right))
            return result
    raise ValueError("only numbers, + - * / and parentheses are allowed")


def calculate(expression: str) -> str:
    """Return the value as text, or raise a ValueError the model can read."""
    try:
        value = _evaluate(ast.parse(expression.strip(), mode="eval").body)
    except SyntaxError as error:
        raise ValueError("the expression is not valid arithmetic") from error
    except ZeroDivisionError as error:
        raise ValueError("division by zero") from error
    if not math.isfinite(value):
        raise ValueError("the result is too large")
    return str(value)


class CalculatorArgs(BaseModel):
    """What the model must supply to use the calculator."""

    # The cap bounds how deeply an expression can nest and how large its integers can grow.
    expression: str = Field(
        min_length=1,
        max_length=200,
        description="Arithmetic using numbers, + - * / and parentheses, e.g. (2 + 3) * 4",
    )


CALCULATOR = Tool(
    name="calculator",
    description="Evaluate an arithmetic expression exactly as written and return the result.",
    args_model=CalculatorArgs,
    func=lambda args: calculate(args.expression),
)
