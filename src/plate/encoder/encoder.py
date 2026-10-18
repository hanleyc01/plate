"""Encoding parsed representations as VSAs."""

import builtins
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, assert_never

import numpy as np
import numpy.typing as npt

from .. import memory, syntax, vsa
from . import vsalist as list

# Tags for parts of an encoding that have no node class of their own.
INTERNAL_TAGS = ("__parameters",)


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
        integers: Codebook of the integers encoded so far.
        integer_basis: The residue basis integers are drawn from, empty unless
            `integer_encoding_scheme` is `residue`. Held per encoder rather than
            taken from `TRHC.basis`, which is shared by every TRHC and so can be
            replaced by a basis of another dimension.
    """

    vsa_type: type[V]
    dim: int
    cleanup_memory: memory.VSACleanup[V]
    associative_memory: memory.VSAAssociative[V]
    integer_encoding_scheme: Literal["list", "residue"] = field(default="residue")
    list_encoding_scheme: Literal["rfp", "kanerva"] = field(default="kanerva")
    permutation: list.Permutation = field(default="random")
    normalize: bool = field(default=False)
    use_pointers: bool = field(default=True)

    list: list.List[V] = field(init=False)
    symbols: dict[str, V] = field(init=False)
    integers: dict[int, V] = field(init=False)
    integer_basis: builtins.list[npt.NDArray[np.float64]] = field(init=False)

    def __post_init__(self) -> None:
        self.integers = {}
        self.integer_basis = []

        # A residue integer is drawn from a basis, one base vector per modulus,
        # rather than built out of cells.
        if self.integer_encoding_scheme == "residue":
            rng = np.random.default_rng()
            self.integer_basis = [
                vsa.TRHC.generate_base_vector(rng, modulus, self.dim)
                for modulus in vsa.TRHC.moduli
            ]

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
                permutation=self.permutation,
                normalize=self.normalize,
            )

    def generate_symbols(self) -> dict[str, V]:
        """Generate vector symbols for pre-defined keywords and internals"""
        # The source text a program can write, then one tag per node class.
        names = syntax.KEYWORDS + syntax.OPERATORS + syntax.CONSTANTS
        names = names + tuple(syntax.TAGS.values()) + INTERNAL_TAGS
        if self.list_encoding_scheme == "rfp":
            names = names + ("__left", "__right")

        symbols: dict[str, V] = {}
        for name in names:
            symbols[name] = self.vsa_type.new(self.dim)

        for item in symbols.values():
            _ = self.cleanup_memory.memorize(item)

        return symbols

    def tag(self, node: syntax.Form | syntax.Program) -> V:
        """The vector marking an encoded node with the class it came from."""
        return self.tag_for(type(node))

    def tag_for(self, cls: type) -> V:
        """The vector marking an encoding with the class `cls`."""
        return self.symbols[syntax.TAGS[cls]]

    def encode_name(self, name: str) -> V:
        if name in self.symbols:
            return self.symbols[name]
        else:
            symbol = self.vsa_type.new(self.dim)
            self.symbols[name] = symbol
            return symbol

    def encode_integer(self, value: int) -> V:
        """Encode an integer.

        If `self.integer_encoding_scheme == "list"`, then use a Peano encoding,
        so `0 -> nil`, `1 -> list[nil]`, `2 -> list[1]`, etc. If
        `self.integer_encoding_scheme == "residue"`, then use `TRHC.number`.

        A residue number is a vector like any other, so it is carried in
        `self.vsa_type` rather than in `TRHC`: what makes it a number is its
        data, and the residue operations are statics over arrays.

        The encoding is cached, so that two occurrences of a literal are the
        same vector-symbol. Without the cache a Peano integer would differ
        between occurrences, because `cons` draws a fresh pointer each time.

        Args:
            value (int): The integer to encode.

        Returns:
            The vector-symbol of `value`, memorized so that it can be
            recovered from a noisy copy.

        Raises:
        -   ValueError: If `value` is negative under the Peano encoding, which
            has no way to write one.
        """
        if value in self.integers:
            return self.integers[value]

        if self.integer_encoding_scheme == "residue":
            number = vsa.TRHC.number(value, self.dim, self.integer_basis)
            encoded = self.vsa_type.from_array(number.data)
        else:
            if value < 0:
                raise ValueError(f"the list scheme cannot encode {value}")

            # Peano: every successor is a one-element list of its predecessor.
            encoded = self.list.nil
            for _ in range(value):
                encoded = self.list.from_iterable([encoded])

        self.integers[value] = self.cleanup_memory.memorize(encoded)

        return encoded

    def encode_form(self, form: syntax.Form) -> V:
        """Encode a form into the provided VSA."""
        match form:
            # (define name value) -> list[name, value] + __define
            case syntax.Define(name, value):
                cell = self.list.from_iterable(
                    [self.encode_name(name), self.encode_form(value)]
                )
                return cell + self.tag(form)
            # (begin definition1 definition2 ... definitionn) -> list[definition1, definition2, ..., definitionn] + __define_block
            case syntax.DefineBlock(definitions):
                cells = self.list.from_iterable(
                    self.encode_form(definition) for definition in definitions
                )
                return cells + self.tag(form)
            # n -> encode_int(n) + __integer
            case syntax.Integer(value):
                return self.encode_integer(value) + self.tag(form)
            # b -> if b { #t + __boolean } else { #f + __boolean }
            case syntax.Boolean(value):
                return self.symbols["#t" if value else "#f"] + self.tag(form)
            # () -> nil + __nil
            case syntax.Nil():
                return self.list.nil + self.tag(form)
            # name -> encode_name(name) + __variable
            case syntax.Variable(name):
                return self.encode_name(name) + self.tag(form)
            # (quote d) -> list[encode_datum(d)] + __quote
            case syntax.Quote(datum):
                cell = self.list.from_iterable([self.encode_datum(datum)])
                return cell + self.tag(form)
            # (quasiquote t) -> list[encode_template(t)] + __quasiquote
            case syntax.Quasiquote(template):
                cell = self.list.from_iterable([self.encode_template(template)])
                return cell + self.tag(form)
            # (lambda (x y ...) body) -> list[list[x y ...] + __parameters, body] + __lambda
            case syntax.Lambda(parameters, body):
                names = self.list.from_iterable(
                    self.encode_name(parameter) for parameter in parameters
                )
                cell = self.list.from_iterable(
                    [
                        names + self.symbols["__parameters"],
                        self.encode_form(body),
                    ]
                )
                return cell + self.tag(form)
            # (if (test) consequent alternative) -> list[test, consequent, alternative] + __if
            case syntax.If(test, consequent, alternative):
                cell = self.encode_forms((test, consequent, alternative))
                return cell + self.tag(form)
            # (begin form1 form2 ... formn) -> list[form1, form2, ..., formn] + __sequence
            case syntax.Sequence(forms):
                return self.encode_forms(forms) + self.tag(form)
            # (op arg1 arg2 ... argn) -> list[op, arg1, arg2, ..., argn] + __primitive_call
            case syntax.PrimitiveCall(op, arguments):
                cell = self.list.from_iterable(
                    [
                        self.encode_name(op),
                        *(self.encode_form(argument) for argument in arguments),
                    ]
                )
                return cell + self.tag(form)
            # (func arg1 arg2 ... argn) -> list[func, arg1, arg2, ..., argn] + __application
            case syntax.Application(func, args):
                cell = self.list.from_iterable(
                    [
                        self.encode_form(func),
                        *(self.encode_form(arg) for arg in args),
                    ]
                )
                return cell + self.tag(form)
            case _:
                assert_never(form)

    def encode_datum(self, datum: syntax.Datum) -> V:
        """Encode a datum as the value it stands for.

        A quotation evaluates to its datum, so the datum is encoded as that
        value would be: an integer or boolean exactly as its literal, `()` as
        `nil`, and a symbol as its name, tagged `__symbol` rather than
        `__variable` so that `'x` and `x` stay apart.
        """
        match datum:
            # bool is a subclass of int, so it is tested first.
            # b -> if b { #t + __boolean } else { #f + __boolean }
            case bool():
                return self.symbols["#t" if datum else "#f"] + self.tag_for(
                    syntax.Boolean
                )
            # n -> encode_int(n) + __integer
            case int():
                return self.encode_integer(datum) + self.tag_for(syntax.Integer)
            # s -> encode_name(s) + __symbol
            case syntax.Symbol():
                # The codebook is keyed by plain names, which a Variable of the
                # same name shares, so the Symbol is not stored as the key.
                return self.encode_name(str(datum)) + self.tag_for(syntax.Symbol)
            # () -> nil + __nil
            case ():
                return self.list.nil + self.tag_for(syntax.Nil)
            # (d1 d2 ... dn) -> list[d1, d2, ..., dn] + __list
            case tuple():
                return self.encode_datum_list(datum, self.encode_datum)
            case _:
                assert_never(datum)

    def encode_template(self, template: syntax.Template) -> V:
        """Encode a quasiquote template: a datum, but for its `Unquote` parts.

        An unquoted part is code, so it is encoded as a form and tagged
        `__unquote` to mark where evaluation resumes. Like a quotation, it
        holds its contents in a cell, so that their own tag is not bundled
        alongside it.
        """
        match template:
            # ,e -> list[encode_form(e)] + __unquote
            case syntax.Unquote(expr):
                cell = self.list.from_iterable([self.encode_form(expr)])
                return cell + self.tag_for(syntax.Unquote)
            # () holds no Unquote, so it is a plain datum.
            case ():
                return self.encode_datum(())
            # (t1 t2 ... tn) -> list[t1, t2, ..., tn] + __list
            case tuple():
                return self.encode_datum_list(template, self.encode_template)
            # Anything else holds no Unquote, so it is a plain datum.
            case _:
                return self.encode_datum(template)

    def encode_datum_list[T](
        self, items: tuple[T, ...], encode_item: Callable[[T], V]
    ) -> V:
        """Encode a non-empty list datum, or template, with its items.

        A quoted list and a quasiquoted one are decoded as the same shape, so
        both are written here.
        """
        cells = self.list.from_iterable(encode_item(item) for item in items)
        return cells + self.tag_for(tuple)

    def encode_forms(self, forms: tuple[syntax.Form, ...]) -> V:
        """Encode a sequence of forms as a list, right to left."""
        return self.list.from_iterable(self.encode_form(form) for form in forms)

    def encode(self, program: syntax.Program) -> V:
        """Encode a whole program as a list of its forms."""
        match program:
            case syntax.Program(forms):
                return self.encode_forms(forms) + self.tag(program)
            case _:
                assert_never(program)
