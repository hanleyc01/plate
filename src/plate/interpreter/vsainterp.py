"""An interpreter that evaluates programs in their VSA encoding."""

from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal, override

from .. import memory, syntax
from ..decoder import DecodeError, Decoder
from ..encoder.encoder import Encoder
from ..parser import parse
from ..vsa import TRHC, VSA
from .interpreter import Interpreter, InterpreterError


class VSAInterpreterError(InterpreterError):
    """Exception raised by the VSA interpreter."""


@dataclass
class EvalEnvironment[T: VSA[Any]]:
    """The evaluation environment, which contains a local associative memory
    for evaluation contexts, as well as a global definition memory, which
    remains constant throughout the evaluation of the program.

    Implements `interpreter.Environment`, with names and values both
    vector-symbols. A name is the untagged name vector of a variable.
    """

    define_mem: memory.VSAAssociative[T]
    locals_: memory.VSAAssociative[T] | None

    def lookup(self, name: T) -> T | None:
        """The value bound to `name`, in `locals_` first and then
        `define_mem`, or `None` if it is bound in neither.
        """
        if (
            self.locals_ is not None
            and (local := self.locals_.deref(name)) is not None
        ):
            return local

        return self.define_mem.deref(name)

    def extend(self, names: Sequence[T], values: Sequence[T]) -> None:
        """Bind each name to its value in `locals_`, which is created if there
        is none. A name shadows an identical one already bound, because
        associating an identical key replaces its value.

        This modifies the environment, so a function call extends a `copy`.
        """
        if self.locals_ is None:
            self.locals_ = memory.VSAAssociative(
                self.define_mem.vsa, self.define_mem.dim
            )

        for name, value in zip(names, values, strict=True):
            self.locals_.associate(name, value)

    def define(self, name: T, value: T) -> None:
        """Bind `name` to `value` globally, in `define_mem`."""
        self.define_mem.associate(name, value)

    def copy(self) -> EvalEnvironment[T]:
        """An environment sharing `define_mem`, with its own copy of
        `locals_`, so that extending it leaves this one untouched.

        Copying the whole frame costs a copy per level of recursion; chaining
        frames to a parent would avoid it.
        """
        return EvalEnvironment(self.define_mem, deepcopy(self.locals_))


type IntegerOp[T: VSA[Any]] = Callable[[T, T], T]
"""A binary operation over untagged integer encodings."""

type Primitive[T: VSA[Any]] = Callable[[T, EvalEnvironment[T]], T]
"""The implementation of a primitive, given its untagged argument forms."""

SELF_EVALUATING: tuple[type, ...] = (
    syntax.Integer,
    syntax.Boolean,
    syntax.Nil,
    syntax.Symbol,
    tuple,
    syntax.Lambda,
)
"""Node classes whose encoding is already their value. A literal is encoded
exactly as its value is, a datum tag only ever marks a value, and under dynamic
scoping a lambda needs nothing beyond its own encoding to be applied.
"""


class VSAInterpreter[V: VSA[Any]](Interpreter[syntax.Program, V]):
    """Evaluates programs in their VSA encoding.

    Values are vector-symbols, tagged as `Encoder.encode_datum` tags a datum,
    and `decode` reads one back. The global environment lasts as long as the
    interpreter, so a program sees the definitions of the ones evaluated
    before it.

    Args:
    -   encoder (Encoder): The encoder programs are encoded with. Its codebook
            is the one every value is read against.
    """

    def __init__(self, encoder: Encoder[V]) -> None:
        self.encoder: Encoder[V] = encoder
        self.decoder: Decoder[V] = Decoder(encoder)
        self.env: EvalEnvironment[V] = EvalEnvironment(
            memory.VSAAssociative(encoder.vsa_type, encoder.dim), None
        )
        self.primitives: dict[str, Primitive[V]] = {
            "car": self.car_primitive,
            "cdr": self.cdr_primitive,
            "cons": self.cons,
            "eq?": self.eq,
            "atom?": self.atom,
            "int?": self.int_,
            "and": self.and_,
            "+": self.add,
            "-": self.sub,
            "*": self.mul,
            "/": self.div,
        }
        """The `op` of a `syntax.PrimitiveCall`, by name, to its
        implementation. These are the grammar's `_unary_prim` and
        `_binary_prim`.
        """

    @override
    def eval(self, program: syntax.Program) -> V:
        """Encode a program and evaluate it in the global environment.

        Args:
        -   program (syntax.Program): The program to evaluate.

        Returns:
            The value of its last form, see `decode`.

        Raises:
            `VSAInterpreterError`.
        """
        return self.evaluate(self.encoder.encode(program), self.env)

    def is_approx_eq(self, x: V, y: V, floor: float | None = None) -> bool:
        """Approximate equality between two vector symbols.

        Args:
        -   x (VSA): The left-hand side of the comparison.
        -   y (VSA): The right-hand side of the comparison.
        -   floor (float | None): Defaults to `None`, meaning
                `noise_threshold(self.encoder.dim)`, the comparison floor.

        Returns:
            `True` iff the similarity between `x` and `y` is greater than `floor`.
            An anti-correlated pair is not equal.
        """
        if floor is None:
            floor = memory.noise_threshold(self.encoder.dim)
        return self.encoder.vsa_type.similarity(x.data, y.data) > floor

    def node_class(self, expr: V) -> type:
        """Which node class the tag bundled into `expr` names.

        Args:
        -   expr (VSA): An encoded node, or a value tagged like one.

        Returns:
            The class whose tag `expr` most resembles, see `Decoder.node_class`.

        Raises:
            `VSAInterpreterError` if no tag resembles it more than chance allows.
        """
        try:
            return self.decoder.node_class(expr)
        except DecodeError as e:
            raise VSAInterpreterError(str(e)) from e

    def untag(self, expr: V, cls: type) -> V:
        """`expr` with the tag of `cls` taken back off, see `Decoder.untag`."""
        return self.decoder.untag(expr, cls)

    def describe_name(self, name: V) -> str:
        """The name a symbol was drawn for, for error messages, or `"?"`."""
        try:
            return self.decoder.decode_name(name)
        except DecodeError:
            return "?"

    def items(self, cell: V, arity: int | None = None) -> list[V]:
        """The elements of an untagged list cell, see `Decoder.items`.

        Args:
        -   cell (VSA): The untagged list cell.
        -   arity (int | None): Defaults to `None`, how many elements the caller
                requires. A list that walks back shorter has lost a cell.

        Returns:
            The elements recovered, in order.

        Raises:
            `VSAInterpreterError` if `arity` is given and that many did not come
            back.
        """
        recovered = self.encoder.list.to_list(cell)

        if arity is not None and len(recovered) != arity:
            raise VSAInterpreterError(
                f"expected {arity} elements, but {len(recovered)} walked back"
            )

        return recovered

    def boolean(self, value: bool) -> V:
        """The value `#t` or `#f`, tagged as `Encoder.encode_datum` tags it."""
        return self.encoder.symbols[
            "#t" if value else "#f"
        ] + self.encoder.tag_for(syntax.Boolean)

    def nil(self) -> V:
        """The value `nil`, tagged as `Encoder.encode_datum` tags it."""
        return self.encoder.list.nil + self.encoder.tag_for(syntax.Nil)

    def is_nil(self, value: V) -> bool:
        """Whether a value is `nil`. For an untagged list cell, use
        `Encoder.list.is_nil` instead.
        """
        return self.node_class(value) is syntax.Nil

    def truth(self, value: V) -> bool | None:
        """Which boolean a value is, or `None` if it is not a boolean.

        Raises:
            `VSAInterpreterError` if the value is tagged as a boolean but is
            neither `#t` nor `#f`.
        """
        if self.node_class(value) is not syntax.Boolean:
            return None

        try:
            return self.decoder.decode_boolean(
                self.untag(value, syntax.Boolean)
            )
        except DecodeError as e:
            raise VSAInterpreterError(str(e)) from e

    def is_false(self, value: V) -> bool:
        """Whether a value is `#f`."""
        return self.truth(value) is False

    def is_true(self, value: V) -> bool:
        """Whether a value is `#t`."""
        return self.truth(value) is True

    def is_atom(self, value: V) -> bool:
        """Whether a value is atomic, meaning anything but a non-empty list."""
        return self.node_class(value) is not tuple

    def is_function(self, value: V) -> bool:
        """Whether a value is a function, which under dynamic scoping is just its
        `syntax.Lambda` encoding.
        """
        return self.node_class(value) is syntax.Lambda

    def is_int(self, value: V) -> bool:
        """Whether a value is an integer, under either integer encoding scheme."""
        return self.node_class(value) is syntax.Integer

    def car(self, expr: V, eval_env: EvalEnvironment[V]) -> V:
        """Take the head of a list cell, through `Encoder.list.car`.

        Args:
        -   expr (VSA): A vector-symbol list cell.
        -   eval_env (EvalEnv): The encoding environment.

        Returns:
            The head of the cell, cleaned up.

        Raises:
            `VSAInterpreterError` if the head does not clean up to anything stored.
        """
        head = self.encoder.list.car(expr)
        if head is None:
            raise VSAInterpreterError(
                "car: the head of this cell did not resolve"
            )
        return head

    def cdr(self, expr: V, eval_env: EvalEnvironment[V]) -> V:
        """Take the tail of a list cell, through `Encoder.list.cdr`.

        Args:
        -   expr (VSA): A vector-symbol list cell.
        -   eval_env (EvalEnvironment): The encoding environment.

        Returns:
            The tail of the cell, dereferenced or cleaned up.

        Raises:
            `VSAInterpreterError` if the tail does not resolve to anything stored.
        """
        tail = self.encoder.list.cdr(expr)
        if tail is None:
            raise VSAInterpreterError(
                "cdr: the tail of this cell did not resolve"
            )
        return tail

    def arguments(
        self, rand: V, eval_env: EvalEnvironment[V], arity: int
    ) -> list[V]:
        """The values of a primitive's arguments, evaluated left to right.

        Args:
        -   rand (VSA): The untagged list of argument forms.
        -   eval_env (EvalEnvironment): The evaluation environment.
        -   arity (int): How many arguments the primitive takes.

        Returns:
            The value of each argument, in order.
        """
        return [self.evaluate(arg, eval_env) for arg in self.items(rand, arity)]

    def is_truthy(self, value: V) -> bool:
        """Whether a value counts as true. Both `#f` and `nil` count as false."""
        return not (self.is_nil(value) or self.is_false(value))

    def list_cell(self, value: V, who: str) -> V:
        """The untagged cell of a list value, which is `Encoder.list.nil` for
        `nil`.

        Raises:
            `VSAInterpreterError` if the value is not a list.
        """
        cls = self.node_class(value)

        if cls is syntax.Nil:
            return self.encoder.list.nil
        if cls is tuple:
            return self.untag(value, tuple)

        raise VSAInterpreterError(f"{who}: expected a list")

    def pair_cell(self, value: V, who: str) -> V:
        """The untagged cell of a non-empty list value.

        Raises:
            `VSAInterpreterError` if the value is not a non-empty list.
        """
        if self.node_class(value) is not tuple:
            raise VSAInterpreterError(f"{who}: expected a non-empty list")

        return self.untag(value, tuple)

    def list_value(self, cell: V) -> V:
        """An untagged list cell as a value: `nil`, or the cell tagged `__list`."""
        if self.encoder.list.is_nil(cell):
            return self.nil()

        return cell + self.encoder.tag_for(tuple)

    def car_primitive(self, rand: V, eval_env: EvalEnvironment[V]) -> V:
        """`(car x)`: the head of the list `x`."""
        (value,) = self.arguments(rand, eval_env, 1)
        return self.car(self.pair_cell(value, "car"), eval_env)

    def cdr_primitive(self, rand: V, eval_env: EvalEnvironment[V]) -> V:
        """`(cdr x)`: the tail of the list `x`, itself a list."""
        (value,) = self.arguments(rand, eval_env, 1)
        tail = self.cdr(self.pair_cell(value, "cdr"), eval_env)
        return self.list_value(tail)

    def cons(self, rand: V, eval_env: EvalEnvironment[V]) -> V:
        """`(cons x xs)`: the list with head `x` and tail `xs`.

        The tail must be a list. A datum has no dotted pairs, so neither does a
        value, and a pair could not be read back by `Decoder.decode_datum`.

        The head is memorized, so that `car` can clean it up again even when it is
        a value computed at runtime rather than one the encoder drew.

        Args:
        -   rand (VSA): The untagged list of argument forms.
        -   eval_env (EvalEnvironment): The evaluation environment.

        Returns:
            The new list, as a value.

        Raises:
            `VSAInterpreterError` if `xs` is not a list.
        """
        head, tail = self.arguments(rand, eval_env, 2)
        cell = self.encoder.list.cons(
            self.encoder.list.memorize(head), self.list_cell(tail, "cons")
        )
        return cell + self.encoder.tag_for(tuple)

    def and_(self, rand: V, eval_env: EvalEnvironment[V]) -> V:
        """`(and x y)`: whether both arguments are true. Short-circuits, so `y` is
        not evaluated when `x` is false.

        Args:
        -   rand (VSA): The untagged list of argument forms.
        -   eval_env (EvalEnvironment): The evaluation environment.

        Returns:
            `#t` if both arguments are true, otherwise `#f`.
        """
        lhs, rhs = self.items(rand, 2)

        if not self.is_truthy(self.evaluate(lhs, eval_env)):
            return self.boolean(False)

        return self.boolean(self.is_truthy(self.evaluate(rhs, eval_env)))

    def equals(self, lhs: V, rhs: V, eval_env: EvalEnvironment[V]) -> bool:
        """Whether two values are equal, comparing lists element by element.

        Args:
        -   lhs (VSA): The left-hand value.
        -   rhs (VSA): The right-hand value.
        -   eval_env (EvalEnvironment): The evaluation environment.

        Returns:
            `True` if the values are equal.
        """
        lhs_is_atomic = self.is_atom(lhs)
        rhs_is_atomic = self.is_atom(rhs)

        if lhs_is_atomic and rhs_is_atomic:
            # Two values of one class share its tag, which alone would make them
            # look alike, so only the untagged bodies are compared.
            cls = self.node_class(lhs)
            if cls is not self.node_class(rhs):
                return False

            lhs_body, rhs_body = self.untag(lhs, cls), self.untag(rhs, cls)
            if (
                cls is syntax.Integer
                and self.encoder.integer_encoding_scheme == "list"
            ):
                return self.peano_equal(lhs_body, rhs_body)

            return self.is_approx_eq(lhs_body, rhs_body)

        if lhs_is_atomic != rhs_is_atomic:
            return False

        lhs_cell = self.untag(lhs, tuple)
        rhs_cell = self.untag(rhs, tuple)

        heads_equal = self.equals(
            self.car(lhs_cell, eval_env),
            self.car(rhs_cell, eval_env),
            eval_env,
        )
        return heads_equal and self.equals(
            self.list_value(self.cdr(lhs_cell, eval_env)),
            self.list_value(self.cdr(rhs_cell, eval_env)),
            eval_env,
        )

    def eq(self, rand: V, eval_env: EvalEnvironment[V]) -> V:
        """`(eq? x y)`: whether two values are equal, see `equals`.

        Args:
        -   rand (VSA): The untagged list of argument forms.
        -   eval_env (EvalEnvironment): The evaluation environment.

        Returns:
            `#t` if the values are equal, otherwise `#f`.
        """
        lhs, rhs = self.arguments(rand, eval_env, 2)
        return self.boolean(self.equals(lhs, rhs, eval_env))

    def atom(self, rand: V, eval_env: EvalEnvironment[V]) -> V:
        """`(atom? x)`: whether `x` is atomic, meaning anything but a non-empty
        list.

        Args:
        -   rand (VSA): The untagged list of argument forms.
        -   eval_env (EvalEnvironment): The evaluation environment.

        Returns:
            `#t` if the value is atomic, otherwise `#f`.
        """
        (value,) = self.arguments(rand, eval_env, 1)
        return self.boolean(self.is_atom(value))

    def int_(self, rand: V, eval_env: EvalEnvironment[V]) -> V:
        """`(int? x)`: whether `x` is an integer.

        Args:
        -   rand (VSA): The untagged list of argument forms.
        -   eval_env (EvalEnvironment): The evaluation environment.

        Returns:
            `#t` if the value is an integer, otherwise `#f`.
        """
        (value,) = self.arguments(rand, eval_env, 1)
        return self.boolean(self.is_int(value))

    def if_(self, rand: V, eval_env: EvalEnvironment[V]) -> V:
        """Conditional evaluation, `list[test, consequent, alternative]` once
        untagged. Evaluates the test, then the consequent if the test is true and
        the alternative otherwise. Both `#f` and `nil` count as false.

        Args:
        -   rand (VSA): The untagged conditional.
        -   eval_env (EvalEnvironment): The evaluation environment.

        Returns:
            The result of the branch taken.

        Raises:
            `VSAInterpreterError`.
        """
        test, consequent, alternative = self.items(rand, 3)
        condition = self.evaluate(test, eval_env)

        if self.is_nil(condition) or self.is_false(condition):
            return self.evaluate(alternative, eval_env)
        else:
            return self.evaluate(consequent, eval_env)

    def quote(self, rand: V, eval_env: EvalEnvironment[V]) -> V:
        """A quotation, `list[datum]` once untagged, evaluates to its datum.

        `Encoder.encode_datum` writes a datum exactly as the value it stands for,
        so the datum needs no further work.

        Args:
        -   rand (VSA): The untagged quotation.
        -   eval_env (EvalEnvironment): The evaluation environment.

        Returns:
            The quoted datum, as a value.
        """
        (datum,) = self.items(rand, 1)
        return datum

    def expand_template(self, template: V, eval_env: EvalEnvironment[V]) -> V:
        """The value of a quasiquote template, see `Encoder.encode_template`.

        An `__unquote` part is replaced by the value of the form it holds, a
        `__list` part is rebuilt from its expanded items, and anything else holds
        no unquote and so is already a value.

        Args:
        -   template (VSA): An encoded template.
        -   eval_env (EvalEnvironment): The evaluation environment.

        Returns:
            The template, with every unquoted part evaluated.
        """
        cls = self.node_class(template)

        if cls is syntax.Unquote:
            (form,) = self.items(self.untag(template, cls), 1)
            return self.evaluate(form, eval_env)

        if cls is tuple:
            expanded = [
                self.expand_template(item, eval_env)
                for item in self.items(self.untag(template, cls))
            ]
            return self.encoder.list.from_iterable(
                expanded
            ) + self.encoder.tag_for(tuple)

        return template

    def quasiquote(self, rand: V, eval_env: EvalEnvironment[V]) -> V:
        """A quasiquotation, `list[template]` once untagged, evaluates to its
        template with the unquoted parts evaluated.

        Args:
        -   rand (VSA): The untagged quasiquotation.
        -   eval_env (EvalEnvironment): The evaluation environment.

        Returns:
            The expanded template, as a value.
        """
        (template,) = self.items(rand, 1)
        return self.expand_template(template, eval_env)

    def integer_cell(self, value: V, who: str) -> V:
        """The untagged encoding of an integer value.

        Raises:
            `VSAInterpreterError` if the value is not an integer.
        """
        if not self.is_int(value):
            raise VSAInterpreterError(f"{who}: expected an integer")

        return self.untag(value, syntax.Integer)

    def integer_value(self, cell: V) -> V:
        """An untagged integer encoding as a value, tagged `__integer`."""
        return cell + self.encoder.tag_for(syntax.Integer)

    def arithmetic(
        self,
        rand: V,
        eval_env: EvalEnvironment[V],
        who: str,
        peano: IntegerOp[V],
        residue: IntegerOp[V],
    ) -> V:
        """Apply a binary integer operation, in whichever integer encoding scheme
        `self.encoder` uses, to the values of two arguments.

        Args:
        -   rand (VSA): The untagged list of argument forms.
        -   eval_env (EvalEnvironment): The evaluation environment.
        -   who (str): The primitive's name, for error messages.
        -   peano (IntegerOp): The operation over `"list"` integers.
        -   residue (IntegerOp): The operation over `"residue"` integers.

        Returns:
            The result, as an integer value.

        Raises:
            `VSAInterpreterError` if either argument is not an integer.
        """
        lhs, rhs = self.arguments(rand, eval_env, 2)
        x = self.integer_cell(lhs, who)
        y = self.integer_cell(rhs, who)

        op = (
            peano if self.encoder.integer_encoding_scheme == "list" else residue
        )
        return self.integer_value(op(x, y))

    # ================= Peano integers =================
    #
    # Under `"list"`, the encoder writes `0` as `nil` and `succ n` as `list[n]`,
    # so a number is a cell nested as deep as its value, and its predecessor is
    # its `car`. Each operation below works on these untagged cells, iteratively,
    # so that a large number cannot exhaust Python's recursion limit.

    def peano_is_zero(self, x: V) -> bool:
        """Whether a Peano integer is zero."""
        return self.encoder.list.is_nil(x)

    def peano_succ(self, x: V) -> V:
        """`succ x`, which is `list[x]`, as `Encoder.encode_integer` writes it.

        `x` is memorized, so that `peano_pred` can clean it up again.
        """
        return self.encoder.list.cons(
            self.encoder.list.memorize(x), self.encoder.list.nil
        )

    def peano_pred(self, x: V) -> V:
        """The predecessor of a non-zero Peano integer, its `car`.

        Raises:
            `VSAInterpreterError` if the predecessor does not clean up.
        """
        pred = self.encoder.list.car(x)
        if pred is None:
            raise VSAInterpreterError(
                "the predecessor of this integer did not resolve"
            )
        return pred

    def peano_equal(self, x: V, y: V) -> bool:
        """Whether two Peano integers are equal, by counting both down together.

        A computed number is a fresh cell rather than the one the encoder drew for
        a literal, so the two can only be compared by their depth.
        """
        while not (self.peano_is_zero(x) or self.peano_is_zero(y)):
            x, y = self.peano_pred(x), self.peano_pred(y)

        return self.peano_is_zero(x) and self.peano_is_zero(y)

    def list_add(self, x: V, y: V) -> V:
        """Peano addition.

        ```
        add (x, 0)      = x
        add (x, succ y) = succ (add (x, y))
        ```
        """
        while not self.peano_is_zero(y):
            x = self.peano_succ(x)
            y = self.peano_pred(y)

        return x

    def list_sub(self, x: V, y: V) -> V:
        """Truncated Peano subtraction, which stops at zero.

        ```
        sub (x, 0)           = x
        sub (0, y)           = 0
        sub (succ x, succ y) = sub (x, y)
        ```
        """
        while not (self.peano_is_zero(x) or self.peano_is_zero(y)):
            x, y = self.peano_pred(x), self.peano_pred(y)

        return x

    def list_mul(self, x: V, y: V) -> V:
        """Peano multiplication.

        ```
        mul (x, 0)      = 0
        mul (x, succ y) = add (x, mul (x, y))
        ```
        """
        product = self.encoder.list.nil
        while not self.peano_is_zero(y):
            product = self.list_add(product, x)
            y = self.peano_pred(y)

        return product

    def list_div(self, x: V, y: V) -> V:
        """Peano division, which the list integer scheme does not have.

        Raises:
            `VSAInterpreterError`, always.
        """
        raise VSAInterpreterError("/: the list integer scheme has no division")

    # ================= Residue integers =================
    #
    # Under `"residue"`, a number is a `TRHC.number` drawn from the encoder's own
    # basis, carried in `self.encoder.vsa_type`. The residue operations are statics over
    # arrays, so each operation below unwraps, applies one, and wraps the result.
    # `self.encoder.integer_basis` is passed wherever one is needed, never the basis
    # shared on `TRHC`, which can belong to another encoder.

    def rhc_add(self, x: V, y: V) -> V:
        """Residue addition, `TRHC.residue_add`."""
        return self.encoder.vsa_type.from_array(
            TRHC.residue_add(x.data, y.data)
        )

    def rhc_sub(self, x: V, y: V) -> V:
        """Residue subtraction, `TRHC.residue_sub`. The result wraps around modulo
        the period of the moduli, so a "negative" result reads as a large number.
        """
        return self.encoder.vsa_type.from_array(
            TRHC.residue_sub(x.data, y.data)
        )

    def rhc_mul(self, x: V, y: V) -> V:
        """Residue multiplication, `TRHC.residue_mul`."""
        return self.encoder.vsa_type.from_array(
            TRHC.residue_mul(x.data, y.data, self.encoder.integer_basis)
        )

    def rhc_div(self, x: V, y: V) -> V:
        """Residue division, `TRHC.residue_div`, rounded to the nearest whole
        number.

        Raises:
            `VSAInterpreterError` on division by zero.
        """
        quotient = TRHC.residue_div(x.data, y.data, self.encoder.integer_basis)
        if quotient is None:
            raise VSAInterpreterError("/: division by zero")
        return self.encoder.vsa_type.from_array(quotient)

    def add(self, rand: V, eval_env: EvalEnvironment[V]) -> V:
        """Addition of operands.

        The form of the function depends on `Encoder.integer_encoding_scheme`. If
        it is `"list"`, then we will use an
        encoding scheme reminiscent of the [Peano definition](https://en.wikipedia.org/wiki/Peano_axioms),
        or, the [Church encoding](https://en.wikipedia.org/wiki/Church_encoding) of
        the natural numbers.

        If the the encoding scheme is `"residue"`,
        then we will use [Residue Hyperdimensional Computing](https://direct.mit.edu/neco/article/37/1/1/125267/Computing-With-Residue-Numbers-in-High-Dimensional),
        or TRHC.

        Args:
        -   rand (VSA): A vector-symbol of arguments.
        -   eval_env (EvalEnvironment): The evaluation environment.

        Returns:
            The sum of the two numbers, using the encoding scheme provided.

        """
        return self.arithmetic(rand, eval_env, "+", self.list_add, self.rhc_add)

    def sub(self, rand: V, eval_env: EvalEnvironment[V]) -> V:
        """Subtraction of operands.

        The form of the function depends on `Encoder.integer_encoding_scheme`. If
        it is `"list"`, then we will use an
        encoding scheme reminiscent of the [Peano definition](https://en.wikipedia.org/wiki/Peano_axioms),
        or, the [Church encoding](https://en.wikipedia.org/wiki/Church_encoding) of
        the natural numbers.

        If the the encoding scheme is `"residue"`,
        then we will use [Residue Hyperdimensional Computing](https://direct.mit.edu/neco/article/37/1/1/125267/Computing-With-Residue-Numbers-in-High-Dimensional),
        or TRHC.

        Args:
        -   rand (VSA): A vector-symbol of arguments.
        -   eval_env (EvalEnvironment): The evaluation environment.

        Returns:
            The difference of the two numbers, using the encoding scheme provided.

        """
        return self.arithmetic(rand, eval_env, "-", self.list_sub, self.rhc_sub)

    def mul(self, rand: V, eval_env: EvalEnvironment[V]) -> V:
        """Product of operands.

        The form of the function depends on `Encoder.integer_encoding_scheme`. If
        it is `"list"`, then we will use an
        encoding scheme reminiscent of the [Peano definition](https://en.wikipedia.org/wiki/Peano_axioms),
        or, the [Church encoding](https://en.wikipedia.org/wiki/Church_encoding) of
        the natural numbers.

        If the the encoding scheme is `"residue"`,
        then we will use [Residue Hyperdimensional Computing](https://direct.mit.edu/neco/article/37/1/1/125267/Computing-With-Residue-Numbers-in-High-Dimensional),
        or TRHC.

        Args:
        -   rand (VSA): A vector-symbol of arguments.
        -   eval_env (EvalEnvironment): The evaluation environment.

        Returns:
            The product of the two numbers, using the encoding scheme provided.

        """
        return self.arithmetic(rand, eval_env, "*", self.list_mul, self.rhc_mul)

    def div(self, rand: V, eval_env: EvalEnvironment[V]) -> V:
        """Division of operands.

        The form of the function depends on `Encoder.integer_encoding_scheme`. If
        it is `"list"`, then we will use an
        encoding scheme reminiscent of the [Peano definition](https://en.wikipedia.org/wiki/Peano_axioms),
        or, the [Church encoding](https://en.wikipedia.org/wiki/Church_encoding) of
        the natural numbers.

        If the the encoding scheme is `"residue"`,
        then we will use [Residue Hyperdimensional Computing](https://direct.mit.edu/neco/article/37/1/1/125267/Computing-With-Residue-Numbers-in-High-Dimensional),
        or TRHC.

        Args:
        -   rand (VSA): A vector-symbol of arguments.
        -   eval_env (EvalEnvironment): The evaluation environment.

        Returns:
            The fraction of the two numbers, using the encoding scheme provided.

        Raises:
            `VSAInterpreterError` under `"list"`, which has no division, and on
            division by zero.
        """
        return self.arithmetic(rand, eval_env, "/", self.list_div, self.rhc_div)

    def evaluate_define(
        self,
        define_body: V,
        eval_env: EvalEnvironment[V],
    ) -> V:
        """Evaluate a definition, `list[name, value]` once untagged, binding the
        value of `value` to `name` globally, see `EvalEnvironment.define`.

        `name` is the untagged name vector, which is what `lookup` is given once
        it takes the `__variable` tag off a variable.

        Args:
        -   define_body (VSA): The untagged definition.
        -   eval_env (EvalEnvironment): The evaluation environment.

        Returns:
            A `nil` value, as per the specification.

        Raises:
            `VSAInterpreterError`.
        """
        name, value = self.items(define_body, 2)
        eval_env.define(name, self.evaluate(value, eval_env))
        return self.nil()

    def lambda_parts(self, fn: V) -> tuple[list[V], V]:
        """Take a function value apart into its parameters and its body.

        Under dynamic scoping a function is its own `syntax.Lambda` encoding,
        `list[list[x y ...] + __parameters, body] + __lambda`, read the way
        `Decoder.decode_form` reads one.

        Args:
        -   fn (VSA): A function value.

        Returns:
            The untagged name vector of each parameter, in order, and the
            unevaluated body.

        Raises:
            `VSAInterpreterError` if `fn` is not a function, or has degraded past
            recovery.
        """
        if not self.is_function(fn):
            raise VSAInterpreterError("not a procedure")

        marked, body = self.items(self.untag(fn, syntax.Lambda), 2)
        names = self.decoder.strip(marked, self.encoder.symbols["__parameters"])
        return self.items(names), body

    def evaluate_function_application(
        self,
        operator: V,
        operand: V,
        eval_env: EvalEnvironment[V],
    ) -> V:
        """Apply a function value to a list of argument forms.

        The arguments are evaluated in the caller's environment. The body is then
        evaluated in a copy of the caller's environment extended with the
        parameters, which is what makes scoping dynamic: the body sees whatever
        its caller had bound, not what was bound where the lambda was written.
        The caller's environment itself is untouched by whatever the callee
        binds.

        Args:
        -   operator (VSA): A function value, see `lambda_parts`.
        -   operand (VSA): The untagged list of argument forms.
        -   eval_env (EvalEnvironment): The evaluation environment.

        Returns:
            The value of the body.

        Raises:
            `VSAInterpreterError` if the number of arguments does not match the
            number of parameters.
        """
        params, body = self.lambda_parts(operator)
        values = [self.evaluate(arg, eval_env) for arg in self.items(operand)]

        if len(params) != len(values):
            raise VSAInterpreterError(
                f"expected {len(params)} arguments, but got {len(values)}"
            )

        callee_env = eval_env.copy()
        callee_env.extend(params, values)
        return self.evaluate(body, callee_env)

    def lookup(self, name: V, eval_env: EvalEnvironment[V]) -> V:
        """Resolve a variable, see `EvalEnvironment.lookup`.

        Args:
        -   name (VSA): The untagged name vector of the variable.
        -   eval_env (EvalEnvironment): The evaluation environment.

        Returns:
            The value bound to `name`.

        Raises:
            `VSAInterpreterError` if `name` is unbound.
        """
        value = eval_env.lookup(name)
        if value is None:
            raise VSAInterpreterError(
                f"unbound variable: {self.describe_name(name)}"
            )
        return value

    def evaluate_primitive_call(
        self, body: V, eval_env: EvalEnvironment[V]
    ) -> V:
        """Evaluate a primitive call, `list[op, arg...]` once untagged.

        `op` is the untagged name vector of the primitive, so it is matched
        against the primitives' names directly.

        Args:
        -   body (VSA): The untagged primitive call.
        -   eval_env (EvalEnvironment): The evaluation environment.

        Returns:
            The result of applying the primitive to its arguments.

        Raises:
            `VSAInterpreterError` if `op` resembles no primitive.
        """
        op = self.car(body, eval_env)
        rand = self.cdr(body, eval_env)

        name = max(
            self.primitives, key=lambda name: op.sim(self.encoder.symbols[name])
        )
        if op.sim(self.encoder.symbols[name]) <= memory.noise_threshold(
            self.encoder.dim
        ):
            raise VSAInterpreterError(
                f"not a primitive: {self.describe_name(op)}"
            )

        return self.primitives[name](rand, eval_env)

    def evaluate_application(self, body: V, eval_env: EvalEnvironment[V]) -> V:
        """Evaluate an application, `list[func, arg...]` once untagged.

        Args:
        -   body (VSA): The untagged application.
        -   eval_env (EvalEnvironment): The evaluation environment.

        Returns:
            The result of applying the value of `func` to the arguments.

        Raises:
            `VSAInterpreterError` if `func` does not evaluate to a lambda.
        """
        func = self.evaluate(self.car(body, eval_env), eval_env)
        rand = self.cdr(body, eval_env)

        if not self.is_function(func):
            raise VSAInterpreterError("not a procedure")

        return self.evaluate_function_application(func, rand, eval_env)

    def evaluate_sequence(self, body: V, eval_env: EvalEnvironment[V]) -> V:
        """Evaluate a list of forms in order, returning the value of the last.

        Serves `syntax.Sequence`, `syntax.DefineBlock` and `syntax.Program`, which
        are all encoded as a plain list of their forms.

        Args:
        -   body (VSA): The untagged list of forms.
        -   eval_env (EvalEnvironment): The evaluation environment.

        Returns:
            The value of the last form, or `nil` if there are none.
        """
        result = self.nil()
        for form in self.encoder.list.to_list(body):
            result = self.evaluate(form, eval_env)
        return result

    def evaluate(self, expr: V, eval_env: EvalEnvironment[V]) -> V:
        """Evaluate an encoded form, dispatching on the node class of its tag.

        Args:
        -   expr (VSA): An encoded form.
        -   eval_env (EvalEnvironment): The evaluation environment.

        Returns:
            A vector-symbol representing the result of the evaluation.

        Raises:
            `VSAInterpreterError`.
        """
        cls = self.node_class(expr)

        if cls in SELF_EVALUATING:
            return expr

        body = self.untag(expr, cls)

        # A dotted name is a value pattern, so each arm tests the class itself.
        match cls:
            case syntax.Variable:
                return self.lookup(body, eval_env)
            case syntax.Quote:
                return self.quote(body, eval_env)
            case syntax.Quasiquote:
                return self.quasiquote(body, eval_env)
            case syntax.If:
                return self.if_(body, eval_env)
            case syntax.Define:
                return self.evaluate_define(body, eval_env)
            case syntax.PrimitiveCall:
                return self.evaluate_primitive_call(body, eval_env)
            case syntax.Application:
                return self.evaluate_application(body, eval_env)
            case syntax.Sequence | syntax.DefineBlock | syntax.Program:
                return self.evaluate_sequence(body, eval_env)
            case _:
                raise VSAInterpreterError(
                    f"{cls.__name__} cannot be evaluated here"
                )

    def decode(self, value: V) -> syntax.Datum | syntax.Lambda:
        """Read a value back as Python data, through `Decoder`.

        Values are tagged as `Encoder.encode_datum` tags a datum, so every value
        but a function reads back as the datum it would be quoted as: an `int`, a
        `bool`, a `syntax.Symbol`, or a tuple, `()` being `nil`. A function is its
        own `syntax.Lambda` encoding, and reads back as that.

        Args:
        -   value (VSA): A value produced by `evaluate`.

        Returns:
            The datum, or the `syntax.Lambda`, that `value` encodes.

        Raises:
            `VSAInterpreterError` if `value` has degraded past recovery.
        """
        try:
            if self.is_function(value):
                form = self.decoder.decode_form(value)
                assert isinstance(form, syntax.Lambda)
                return form

            return self.decoder.decode_datum(value)
        except DecodeError as e:
            raise VSAInterpreterError(str(e)) from e


def interpret[T: VSA[Any]](
    src: str,
    vsa: type[T],
    dim: int,
    integer_encoding_scheme: Literal["list", "residue"],
) -> syntax.Datum | syntax.Lambda:
    """Interpret a source-level string of the language.

    Args:
    -   src (str): The source level representation of the language.
    -   vsa (type[VSA]): The VSA you want to use in interpretation.
    -   dim (int): The dimensionality of the interpretation.
    -   integer_encoding_scheme (Literal["list", "residue"]): The integer
            encoding scheme used in encoding and interpretation.

    Returns:
        The value of the program's last form, see `VSAInterpreter.decode`.

    Raises:
        `ParseError` if `src` does not parse, and `VSAInterpreterError` if it
        fails to evaluate.
    """
    program = parse(src)

    encoder = Encoder(
        vsa_type=vsa,
        dim=dim,
        cleanup_memory=memory.VSACleanup(vsa, dim),
        associative_memory=memory.VSAAssociative(vsa, dim),
        integer_encoding_scheme=integer_encoding_scheme,
    )
    interpreter = VSAInterpreter(encoder)
    return interpreter.decode(interpreter.eval(program))
