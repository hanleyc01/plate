"""Abstract base class of interpreters."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Protocol

__all__ = [
    "Interpreter",
    "InterpreterError",
]


class InterpreterError(Exception, ABC):
    "Class of errors raised by an Interpreter."

    ...


class Environment[Name, Value](Protocol):
    """Protocol for interpreter environments."""

    def lookup(self, name: Name) -> Value | None:
        """Look up a name inside of the environment, and return the value if found."""
        ...

    def extend(self, names: Sequence[Name], values: Sequence[Value]) -> None:
        """Extend the environment by associating `(name, value)` for `name` in `names` and `value` in `values`."""
        ...

    def define(self, name: Name, value: Value) -> None:
        """Extend the environment with a definition, to cover potential recursion."""
        ...


class Interpreter[Input, Value](ABC):
    """Abstract base class for interpreters."""

    @abstractmethod
    def eval(
        self,
        program: Input,
    ) -> Value: ...
