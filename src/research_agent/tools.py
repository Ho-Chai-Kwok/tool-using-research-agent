"""Typed tools: each one describes its arguments with a pydantic model."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel


@dataclass(frozen=True)
class Tool[ArgsT: BaseModel]:
    """A function the model may call, with the argument model that guards it."""

    name: str
    description: str
    args_model: type[ArgsT]
    func: Callable[[ArgsT], str]

    @property
    def input_schema(self) -> dict[str, Any]:
        """JSON Schema of the arguments, in the form LLM providers expect."""
        return self.args_model.model_json_schema()

    def run(self, arguments: Mapping[str, Any]) -> str:
        """Validate the model's raw arguments, then call the function with the typed result."""
        # The ValidationError is not caught here: the agent loop decides how to report it.
        return self.func(self.args_model.model_validate(dict(arguments)))
