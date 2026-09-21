"""Encoding parsed representations as VSAs."""

from dataclasses import dataclass, field
from typing import Any, Literal, assert_never

import numpy as np
import numpy.typing as npt

from .. import memory, syntax, vsa
from . import vsalist as list


@dataclass
class Encoder[V: vsa.VSA[Any]]:
    """Encoder class for transforming `syntax.Program`'s into `VSA`.

    Args:
        vsa_type: The type of `VSA` to encode into.
        dim: The dimension of the `VSA` to encode into.
        cleanup_memory: The `VSACleanup` to use for encoding.
        associative_memory: The `VSAAssociative` used for encoding.
        integer_encoding_scheme: Integer encoding scheme, `list` or `residue` (default: `residue`)
        list_encoding_scheme: List encoding scheme, `rfp` or `kanerva` (default: `kanerva`)
        permutation: Permutation options, `random` or `roll` (default: `random`)
        normalize: Whether or not to normalize lists, `True` or `False` (default: `False`)
        use_pointers: Whether to use pointers in the list encoding, `True` or `False` (default: `True`)
        list: VSA list subtype factory.
        symbols: Codebook of predefined keywords and compiler internals.
    """

    vsa_type: type[V]
    dim: int
    cleanup_memory: memory.VSACleanup[V]
    associative_memory: memory.VSAAssociative[V]
    integer_encoding_scheme: Literal["list", "residue"] = field(
        default="residue"
    )
    list_encoding_scheme: Literal["rfp", "kanerva"] = field(default="kanerva")
    permutation: list.Permutation = field(default="random")
    normalize: bool = field(default=False)
    use_pointers: bool = field(default=True)

    list: list.List[V] = field(init=False)
    symbols: dict[str, V] = field(init=False)

    def __post_init__(self) -> None:
        self.symbols = self.generate_symbols()
        if self.list_encoding_scheme == "rfp":
            self.list = list.RFP(
                self.vsa_type,
                self.dim,
                self.cleanup_memory,
                self.associative_memory,
                self.use_pointers,
                self.symbols["nil"],
            )
        elif self.list_encoding_scheme == "kanerva":
            self.list = list.Kanerva(
                self.vsa_type,
                self.dim,
                self.cleanup_memory,
                self.associative_memory,
                self.use_pointers,
                self.symbols["nil"],
            )

    def generate_symbols(self) -> dict[str, V]:
        """Generate vector symbols for pre-defined keywords and internals"""
        kws = syntax.KEYWORDS + syntax.OPERATORS
        if self.list_encoding_scheme == "rfp":
            kws = kws + ("__left", "__right")

        symbols: dict[str, V] = {}
        for kw in kws:
            # Symbols
            symbols[kw] = self.vsa_type.new(self.dim)

            # Compiler-internal Tags
            symbols["__" + kw] = self.vsa_type.new(self.dim)

        for item in symbols.values():
            _ = self.cleanup_memory.memorize(item)

        return symbols

    def encode_name(self, name: str) -> V:
        if name in self.symbols:
            return self.symbols[name]
        else:
            symbol = self.vsa_type.new(self.dim)
            self.symbols[name] = symbol
            return symbol

    def encode_form(self, form: syntax.Form) -> V:
        match form:
            case syntax.Define(name, value):
                cell = self.list.from_iterable(
                    [self.encode_name(name), self.encode_form(value)]
                )
                return cell + self.symbols["__define"]
            case syntax.DefineBlock(definitions):
                ...
            case syntax.Integer(value):
                ...
            case syntax.Boolean(value):
                ...
            case syntax.Nil():
                ...
            case syntax.Variable(name):
                ...
            case syntax.Quote(datum):
                ...
            case syntax.Quasiquote(template):
                ...
            case syntax.Lambda(parameters, body):
                ...
            case syntax.If(test, consequent, alternative):
                ...
            case syntax.Sequence(forms):
                ...
            case syntax.PrimitiveCall(op, arguments):
                ...
            case syntax.Application(func, args):
                ...
            case _:
                assert_never(form)

    def encode_forms(self, forms: tuple[syntax.Form, ...]) -> V:
        """Encode a sequence of forms as a list, right to left."""
        return self.list.from_iterable(self.encode_form(form) for form in forms)

    # TODO: implement
    def encode(self, program: syntax.Program) -> V:
        match program:
            case syntax.Program(forms):
                return self.encode_forms(forms)
            case _:
                assert_never(program)
