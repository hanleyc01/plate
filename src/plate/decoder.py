"""Decoding vector symbolic representation of abstract syntax back to abstract
syntax."""

import builtins
import math
from dataclasses import dataclass, field
from typing import Any, Final, get_args

import numpy as np

from . import syntax, vsa
from .encoder import encoder as encoding
from .memory import Cleanup, noise_threshold

__all__ = ["DecodeError", "Decoder"]

# The `type` aliases of `syntax` are not types at runtime, so a category is
# tested against the classes of the union its `__value__` stands for. Both of
# these are unions of plain classes, unlike `Form`, whose members are aliases.
EXPRESSIONS: tuple[type[syntax.Expr], ...] = get_args(syntax.Expr.__value__)
DEFINITIONS: tuple[type[syntax.Definition], ...] = get_args(
    syntax.Definition.__value__
)

# How far apart two residue encodings of the same number can be, given that
# `TRHC.number` is deterministic: a recovered number either matches a residue
# exactly or is not a residue encoding at all.
RESIDUE_PERIOD = math.prod(vsa.TRHC.moduli)


class DecodeError(Exception):
    """An encoding that could not be read back.

    Either nothing stored resembles the vector-symbol closely enough to be
    called a match, or what came back does not fit where it was found. Both
    mean the same thing: the encoding degraded past recovery somewhere along
    the way.
    """


@dataclass
class Decoder[V: vsa.VSA[Any]]:
    """Reads an encoding back into the syntax it was made from.

    The vector-symbols of an encoding are drawn at random, so an encoding can
    only be read with the codebook that drew them. That codebook is the
    encoder, which the decoder holds and never modifies.

    Args:
        encoder (Encoder): The encoder whose codebook this decodes against.
    """

    # Final: the decoder is bound to one encoder for its whole life. It marks
    # the reference, not the encoder, which Python has no way to freeze from
    # here; nothing below writes to it.
    encoder: Final[encoding.Encoder[V]]

    _names: list[str] = field(init=False, repr=False, default_factory=list)
    _name_memory: Cleanup[Any] | None = field(
        init=False, repr=False, default=None
    )
    _integers: list[int] = field(init=False, repr=False, default_factory=list)
    _integer_memory: Cleanup[Any] | None = field(
        init=False, repr=False, default=None
    )
    _residues: np.ndarray[Any, Any] | None = field(
        init=False, repr=False, default=None
    )

    @property
    def threshold(self) -> float:
        """How well a match must score to be believed."""
        return noise_threshold(self.encoder.dim)

    # ================= Taking an encoding apart =================

    def strip(self, encoded: V, symbol: V) -> V:
        """Take a bundled part back off, leaving the rest of the bundle."""
        return self.encoder.vsa_type.from_array(encoded.data - symbol.data)

    def node_class(self, encoded: V) -> type:
        """Which node class the tag bundled into `encoded` names.

        Args:
            encoded (VSA): An encoded node.

        Returns:
            The class whose tag `encoded` most resembles.

        Raises:
        -   DecodeError: If no tag resembles it more than chance allows.
        """
        found = max(
            syntax.TAGS,
            key=lambda cls: encoded.sim(self.encoder.symbols[syntax.TAGS[cls]]),
        )
        activation = encoded.sim(self.encoder.symbols[syntax.TAGS[found]])

        if activation <= self.threshold:
            raise DecodeError(
                f"no node tag matches this encoding; the nearest was "
                f"{syntax.TAGS[found]} at {activation:.3f}"
            )

        return found

    def untag(self, encoded: V, cls: type) -> V:
        """An encoded node with the tag of `cls` taken back off."""
        return self.strip(encoded, self.encoder.symbols[syntax.TAGS[cls]])

    def items(self, cell: V, arity: int | None = None) -> list[V]:
        """The elements of an encoded list.

        Args:
            cell (VSA): The vector-symbol of the list.
            arity (int | None): Defaults to `None`, how many elements the
                caller requires. A list that walks back shorter than this has
                lost a cell on the way.

        Returns:
            The elements recovered, in order.

        Raises:
        -   DecodeError: If `arity` is given and that many did not come back.
        """
        recovered = self.encoder.list.to_list(cell)

        if arity is not None and len(recovered) != arity:
            raise DecodeError(
                f"expected {arity} elements, but {len(recovered)} walked back"
            )

        return recovered

    # ================= Codebooks =================

    def _index_names(self) -> tuple[Cleanup[Any], list[str]]:
        """The name codebook, inverted, and kept in step with the encoder.

        `Encoder.encode_name` draws a symbol the first time it meets an
        identifier, so the codebook grows as programs are encoded and an index
        built once would miss every name drawn after it. Rows are appended for
        whatever is new.

        The tags are left out on purpose. They sit in the same dictionary, and
        a noisy vector-symbol that resolved to one would decode as a variable
        named `__define`.
        """
        if self._name_memory is None:
            self._name_memory = Cleanup(
                self.encoder.dim,
                max(1, len(self.encoder.symbols)),
                self.encoder.vsa_type.dtype,
            )

        indexed = set(self._names)
        reserved = set(syntax.TAGS.values()) | set(encoding.INTERNAL_TAGS)
        reserved |= {"__left", "__right"}

        for name, symbol in self.encoder.symbols.items():
            if name not in indexed and name not in reserved:
                _ = self._name_memory.memorize(symbol.data)
                self._names.append(name)

        return self._name_memory, self._names

    def _index_integers(self) -> tuple[Cleanup[Any], list[int]]:
        """The integers the encoder has drawn, inverted, kept in step."""
        if self._integer_memory is None:
            self._integer_memory = Cleanup(
                self.encoder.dim,
                max(1, len(self.encoder.integers)),
                self.encoder.vsa_type.dtype,
            )

        indexed = set(self._integers)

        for value, symbol in self.encoder.integers.items():
            if value not in indexed:
                _ = self._integer_memory.memorize(symbol.data)
                self._integers.append(value)

        return self._integer_memory, self._integers

    def _residue_table(self) -> np.ndarray[Any, Any]:
        """Every residue encoding, as a matrix, built once when first needed.

        A residue encoding repeats every `RESIDUE_PERIOD`, so the whole space
        fits in one matrix. It is what lets a number the encoder never drew —
        the result of residue arithmetic — still be read back.
        """
        if self._residues is None:
            self._residues = np.stack(
                [
                    vsa.TRHC.number(
                        value, self.encoder.dim, self.encoder.integer_basis
                    ).data
                    for value in range(RESIDUE_PERIOD)
                ]
            )

        return self._residues

    def _nearest[T](
        self, memory: Cleanup[Any], rows: list[T], query: V
    ) -> tuple[T, float] | None:
        """The row of `memory` most like `query`, if it is a real match."""
        found = memory.nearest(query.data)

        if found is None:
            return None

        index, activation = found

        return (
            None if activation <= self.threshold else (rows[index], activation)
        )

    # ================= Atoms =================

    def decode_name(self, encoded: V) -> str:
        """The name a symbol stands for.

        Args:
            encoded (VSA): A vector-symbol drawn for a name.

        Returns:
            The keyword, operator, constant or identifier it was drawn for.

        Raises:
        -   DecodeError: If nothing in the codebook matches it.
        """
        found = self._nearest(*self._index_names(), encoded)

        if found is None:
            raise DecodeError("no name in the codebook matches this symbol")

        return found[0]

    def decode_integer(self, encoded: V) -> int:
        """The number a vector-symbol stands for.

        The integers the encoder has drawn are tried first, which covers any
        literal it encoded. Failing that the number is recovered from the
        encoding itself, so that a number no encoder ever drew — one computed
        by residue arithmetic — still reads back.

        Args:
            encoded (VSA): A vector-symbol of a number.

        Returns:
            The number encoded.

        Raises:
        -   DecodeError: If the vector-symbol is neither a drawn integer nor a
            readable encoding of one.
        """
        found = self._nearest(*self._index_integers(), encoded)

        if found is not None:
            return found[0]

        if self.encoder.integer_encoding_scheme == "residue":
            return self._decode_residue(encoded)

        return self._decode_peano(encoded)

    def _decode_residue(self, encoded: V) -> int:
        """Recover a number by finding its residue among all of them."""
        table = self._residue_table()
        norms = np.linalg.norm(table, axis=1) * float(
            np.linalg.norm(encoded.data)
        )
        activations = np.divide(
            table @ encoded.data,
            norms,
            out=np.zeros(RESIDUE_PERIOD),
            where=norms != 0,
        )
        value = int(np.argmax(activations))

        if activations[value] <= self.threshold:
            raise DecodeError(
                f"no residue matches this number; the nearest was {value} at "
                f"{activations[value]:.3f}"
            )

        return value

    def _decode_peano(self, encoded: V) -> int:
        """Recover a number by counting the cells it is nested in."""
        cell, value = encoded, 0

        while not self.encoder.list.is_nil(cell):
            (cell,) = self.items(cell, 1)
            value += 1

            if value > RESIDUE_PERIOD:
                raise DecodeError("this number does not end")

        return value

    def decode_boolean(self, encoded: V) -> bool:
        """Which of the two constants a vector-symbol stands for."""
        true = encoded.sim(self.encoder.symbols["#t"])
        false = encoded.sim(self.encoder.symbols["#f"])

        if max(true, false) <= self.threshold:
            raise DecodeError(
                f"neither constant matches this boolean: #t at {true:.3f}, "
                f"#f at {false:.3f}"
            )

        return true > false

    # ================= Forms =================

    def decode_form(self, encoded: V) -> syntax.Form:
        """Read an encoded form back.

        Args:
            encoded (VSA): An encoded form.

        Returns:
            The form it was encoded from.

        Raises:
        -   DecodeError: If the encoding has degraded past recovery, or holds
            a node that cannot stand where it was found.
        """
        cls = self.node_class(encoded)
        body = self.untag(encoded, cls)

        # A dotted name is a value pattern, so each arm tests the class
        # itself rather than an instance of it.
        match cls:
            # encode_integer(n) + __integer -> n
            case syntax.Integer:
                return syntax.Integer(self.decode_integer(body))
            # #t or #f + __boolean -> b
            case syntax.Boolean:
                return syntax.Boolean(self.decode_boolean(body))
            # nil + __nil -> ()
            case syntax.Nil:
                if not self.encoder.list.is_nil(body):
                    raise DecodeError("a nil that is not the empty list")
                return syntax.Nil()
            # encode_name(name) + __variable -> name
            case syntax.Variable:
                return syntax.Variable(self.decode_name(body))
            # list[name, value] + __define -> (define name value)
            case syntax.Define:
                name, value = self.items(body, 2)
                return syntax.Define(
                    self.decode_name(name), self.expression(value)
                )
            # list[definition...] + __define_block -> (begin definition...)
            case syntax.DefineBlock:
                definitions = tuple(
                    self.definition(item) for item in self.items(body)
                )
                return syntax.DefineBlock(definitions)
            # list[list[x y ...] + __parameters, body] + __lambda
            case syntax.Lambda:
                marked, inner = self.items(body, 2)
                names = self.strip(marked, self.encoder.symbols["__parameters"])
                parameters = tuple(
                    self.decode_name(name) for name in self.items(names)
                )
                return syntax.Lambda(parameters, self.expression(inner))
            # list[test, consequent, alternative] + __if
            case syntax.If:
                test, consequent, alternative = self.items(body, 3)
                return syntax.If(
                    self.expression(test),
                    self.expression(consequent),
                    self.expression(alternative),
                )
            # list[form...] + __sequence -> (begin form...)
            case syntax.Sequence:
                return syntax.Sequence(self.decode_forms(body))
            # list[op, arg...] + __primitive_call -> (op arg...)
            case syntax.PrimitiveCall:
                op, *arguments = self.items(body)
                return syntax.PrimitiveCall(
                    self.decode_name(op),
                    tuple(self.expression(argument) for argument in arguments),
                )
            # list[func, arg...] + __application -> (func arg...)
            case syntax.Application:
                func, *args = self.items(body)
                return syntax.Application(
                    self.expression(func),
                    tuple(self.expression(arg) for arg in args),
                )
            # list[encode_datum(d)] + __quote -> (quote d)
            case syntax.Quote:
                (datum,) = self.items(body, 1)
                return syntax.Quote(self.decode_datum(datum))
            # list[encode_template(t)] + __quasiquote -> (quasiquote t)
            case syntax.Quasiquote:
                (template,) = self.items(body, 1)
                return syntax.Quasiquote(self.decode_template(template))
            case _:
                raise DecodeError(f"{cls.__name__} is not a form")

    def decode_datum(self, encoded: V) -> syntax.Datum:
        """Read back a datum, as `Encoder.encode_datum` wrote it."""
        return self._datum(self.node_class(encoded), encoded)

    def decode_template(self, encoded: V) -> syntax.Template:
        """Read back a quasiquote template, as `Encoder.encode_template` wrote it."""
        cls = self.node_class(encoded)

        match cls:
            case syntax.Unquote:
                (expr,) = self.items(self.untag(encoded, cls), 1)
                return syntax.Unquote(self.expression(expr))
            case builtins.tuple:
                items = self.items(self.untag(encoded, cls))
                return tuple(self.decode_template(item) for item in items)
            case _:
                return self._datum(cls, encoded)

    def _datum(self, cls: type, encoded: V) -> syntax.Datum:
        """Read back a datum whose tag has already been found to be `cls`."""
        body = self.untag(encoded, cls)

        match cls:
            case syntax.Integer:
                return self.decode_integer(body)
            case syntax.Boolean:
                return self.decode_boolean(body)
            case syntax.Symbol:
                return syntax.Symbol(self.decode_name(body))
            case syntax.Nil:
                if not self.encoder.list.is_nil(body):
                    raise DecodeError("a nil that is not the empty list")
                return ()
            case builtins.tuple:
                return tuple(
                    self.decode_datum(item) for item in self.items(body)
                )
            case _:
                raise DecodeError(f"expected a datum, found {cls.__name__}")

    def expression(self, encoded: V) -> syntax.Expr:
        """Read back a form that has to be an expression where it was found."""
        form = self.decode_form(encoded)

        if not isinstance(form, EXPRESSIONS):
            raise DecodeError(f"expected an expression, found {form}")

        return form

    def definition(self, encoded: V) -> syntax.Definition:
        """Read back a form that has to be a definition where it was found."""
        form = self.decode_form(encoded)

        if not isinstance(form, DEFINITIONS):
            raise DecodeError(f"expected a definition, found {form}")

        return form

    def decode_forms(self, cell: V) -> tuple[syntax.Form, ...]:
        """Read back the forms of an encoded list."""
        return tuple(self.decode_form(item) for item in self.items(cell))

    def decode(self, encoded: V) -> syntax.Program:
        """Read an encoded program back.

        Args:
            encoded (VSA): A program, as `Encoder.encode` returned it.

        Returns:
            The program it was encoded from.

        Raises:
        -   DecodeError: If it is not a program, or has degraded past
            recovery.
        """
        cls = self.node_class(encoded)

        if cls is not syntax.Program:
            raise DecodeError(f"expected a program, found {cls.__name__}")

        return syntax.Program(self.decode_forms(self.untag(encoded, cls)))
