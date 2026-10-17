"""Module containing functions for interpreting and manipulating vector
symbols.
"""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal

from .. import memory, syntax
from ..decoder import DecodeError, Decoder
from ..encoder.encoder import Encoder
from ..parser import parse
from ..vsa import TRHC, VSA
from .interpreter import InterpreterError


class VSAInterpreterError(InterpreterError):
    """Exception raised by the VSA interpreter."""


@dataclass
class EvalEnvironment[T: VSA[Any]]:
    """The evaluation environment, which contains a local associative memory
    for evaluation contexts, as well as a global definition memory, which
    remains constant throughout the evaluation of the program.
    """

    define_mem: memory.VSAAssociative[T]
    locals_: memory.VSAAssociative[T] | None


def is_approx_eq[T: VSA[Any]](
    x: T, y: T, enc_env: Encoder[T], floor: float | None = None
) -> bool:
    """Approximate equality between two vector symbols.

    Args:
    -   x (VSA): The left-hand side of the comparison.
    -   y (VSA): The right-hand side of the comparison.
    -   enc_env (Encoder): The encoding environment.
    -   floor (float | None): Defaults to `None`, meaning
            `noise_threshold(enc_env.dim)`, the comparison floor.

    Returns:
        `True` iff the similarity between `x` and `y` is greater than `floor`.
        An anti-correlated pair is not equal.
    """
    if floor is None:
        floor = memory.noise_threshold(enc_env.dim)
    return enc_env.vsa_type.similarity(x.data, y.data) > floor


def node_class[T: VSA[Any]](expr: T, enc_env: Encoder[T]) -> type:
    """Which node class the tag bundled into `expr` names.

    Args:
    -   expr (VSA): An encoded node, or a value tagged like one.
    -   enc_env (Encoder): The encoding environment.

    Returns:
        The class whose tag `expr` most resembles, see `Decoder.node_class`.

    Raises:
        `VSAInterpreterError` if no tag resembles it more than chance allows.
    """
    try:
        return Decoder(enc_env).node_class(expr)
    except DecodeError as e:
        raise VSAInterpreterError(str(e)) from e


def untag[T: VSA[Any]](expr: T, cls: type, enc_env: Encoder[T]) -> T:
    """`expr` with the tag of `cls` taken back off, see `Decoder.untag`."""
    return Decoder(enc_env).untag(expr, cls)


def describe_name[T: VSA[Any]](name: T, enc_env: Encoder[T]) -> str:
    """The name a symbol was drawn for, for error messages, or `"?"`."""
    try:
        return Decoder(enc_env).decode_name(name)
    except DecodeError:
        return "?"


def items[T: VSA[Any]](
    cell: T, enc_env: Encoder[T], arity: int | None = None
) -> list[T]:
    """The elements of an untagged list cell, see `Decoder.items`.

    Args:
    -   cell (VSA): The untagged list cell.
    -   enc_env (Encoder): The encoding environment.
    -   arity (int | None): Defaults to `None`, how many elements the caller
            requires. A list that walks back shorter has lost a cell.

    Returns:
        The elements recovered, in order.

    Raises:
        `VSAInterpreterError` if `arity` is given and that many did not come
        back.
    """
    recovered = enc_env.list.to_list(cell)

    if arity is not None and len(recovered) != arity:
        raise VSAInterpreterError(
            f"expected {arity} elements, but {len(recovered)} walked back"
        )

    return recovered


def boolean[T: VSA[Any]](value: bool, enc_env: Encoder[T]) -> T:
    """The value `#t` or `#f`, tagged as `Encoder.encode_datum` tags it."""
    return enc_env.symbols["#t" if value else "#f"] + enc_env.tag_for(syntax.Boolean)


def nil[T: VSA[Any]](enc_env: Encoder[T]) -> T:
    """The value `nil`, tagged as `Encoder.encode_datum` tags it."""
    return enc_env.list.nil + enc_env.tag_for(syntax.Nil)


def is_nil[T: VSA[Any]](value: T, enc_env: Encoder[T]) -> bool:
    """Whether a value is `nil`. For an untagged list cell, use
    `Encoder.list.is_nil` instead.
    """
    return node_class(value, enc_env) is syntax.Nil


def truth[T: VSA[Any]](value: T, enc_env: Encoder[T]) -> bool | None:
    """Which boolean a value is, or `None` if it is not a boolean.

    Raises:
        `VSAInterpreterError` if the value is tagged as a boolean but is
        neither `#t` nor `#f`.
    """
    if node_class(value, enc_env) is not syntax.Boolean:
        return None

    try:
        return Decoder(enc_env).decode_boolean(untag(value, syntax.Boolean, enc_env))
    except DecodeError as e:
        raise VSAInterpreterError(str(e)) from e


def is_false[T: VSA[Any]](value: T, enc_env: Encoder[T]) -> bool:
    """Whether a value is `#f`."""
    return truth(value, enc_env) is False


def is_true[T: VSA[Any]](value: T, enc_env: Encoder[T]) -> bool:
    """Whether a value is `#t`."""
    return truth(value, enc_env) is True


def is_atom[T: VSA[Any]](value: T, enc_env: Encoder[T]) -> bool:
    """Whether a value is atomic, meaning anything but a non-empty list."""
    return node_class(value, enc_env) is not tuple


def is_function[T: VSA[Any]](value: T, enc_env: Encoder[T]) -> bool:
    """Whether a value is a function, which under dynamic scoping is just its
    `syntax.Lambda` encoding.
    """
    return node_class(value, enc_env) is syntax.Lambda


def is_int[T: VSA[Any]](value: T, enc_env: Encoder[T]) -> bool:
    """Whether a value is an integer, under either integer encoding scheme."""
    return node_class(value, enc_env) is syntax.Integer


def car[T: VSA[Any]](expr: T, enc_env: Encoder[T], eval_env: EvalEnvironment[T]) -> T:
    """Take the head of a list cell, through `Encoder.list.car`.

    Args:
    -   expr (VSA): A vector-symbol list cell.
    -   enc_env (Encoder): The encoding environment.
    -   eval_env (EvalEnv): The encoding environment.

    Returns:
        The head of the cell, cleaned up.

    Raises:
        `VSAInterpreterError` if the head does not clean up to anything stored.
    """
    head = enc_env.list.car(expr)
    if head is None:
        raise VSAInterpreterError("car: the head of this cell did not resolve")
    return head


def cdr[T: VSA[Any]](expr: T, enc_env: Encoder[T], eval_env: EvalEnvironment[T]) -> T:
    """Take the tail of a list cell, through `Encoder.list.cdr`.

    Args:
    -   expr (VSA): A vector-symbol list cell.
    -   enc_env (Encoder): The encoding environment.
    -   eval_env (EvalEnvironment): The encoding environment.

    Returns:
        The tail of the cell, dereferenced or cleaned up.

    Raises:
        `VSAInterpreterError` if the tail does not resolve to anything stored.
    """
    tail = enc_env.list.cdr(expr)
    if tail is None:
        raise VSAInterpreterError("cdr: the tail of this cell did not resolve")
    return tail


def arguments[T: VSA[Any]](
    rand: T, enc_env: Encoder[T], eval_env: EvalEnvironment[T], arity: int
) -> list[T]:
    """The values of a primitive's arguments, evaluated left to right.

    Args:
    -   rand (VSA): The untagged list of argument forms.
    -   enc_env (Encoder): The encoding environment.
    -   eval_env (EvalEnvironment): The evaluation environment.
    -   arity (int): How many arguments the primitive takes.

    Returns:
        The value of each argument, in order.
    """
    return [evaluate(arg, enc_env, eval_env) for arg in items(rand, enc_env, arity)]


def is_truthy[T: VSA[Any]](value: T, enc_env: Encoder[T]) -> bool:
    """Whether a value counts as true. Both `#f` and `nil` count as false."""
    return not (is_nil(value, enc_env) or is_false(value, enc_env))


def list_cell[T: VSA[Any]](value: T, enc_env: Encoder[T], who: str) -> T:
    """The untagged cell of a list value, which is `Encoder.list.nil` for
    `nil`.

    Raises:
        `VSAInterpreterError` if the value is not a list.
    """
    cls = node_class(value, enc_env)

    if cls is syntax.Nil:
        return enc_env.list.nil
    if cls is tuple:
        return untag(value, tuple, enc_env)

    raise VSAInterpreterError(f"{who}: expected a list")


def pair_cell[T: VSA[Any]](value: T, enc_env: Encoder[T], who: str) -> T:
    """The untagged cell of a non-empty list value.

    Raises:
        `VSAInterpreterError` if the value is not a non-empty list.
    """
    if node_class(value, enc_env) is not tuple:
        raise VSAInterpreterError(f"{who}: expected a non-empty list")

    return untag(value, tuple, enc_env)


def list_value[T: VSA[Any]](cell: T, enc_env: Encoder[T]) -> T:
    """An untagged list cell as a value: `nil`, or the cell tagged `__list`."""
    if enc_env.list.is_nil(cell):
        return nil(enc_env)

    return cell + enc_env.tag_for(tuple)


def car_primitive[T: VSA[Any]](
    rand: T, enc_env: Encoder[T], eval_env: EvalEnvironment[T]
) -> T:
    """`(car x)`: the head of the list `x`."""
    (value,) = arguments(rand, enc_env, eval_env, 1)
    return car(pair_cell(value, enc_env, "car"), enc_env, eval_env)


def cdr_primitive[T: VSA[Any]](
    rand: T, enc_env: Encoder[T], eval_env: EvalEnvironment[T]
) -> T:
    """`(cdr x)`: the tail of the list `x`, itself a list."""
    (value,) = arguments(rand, enc_env, eval_env, 1)
    tail = cdr(pair_cell(value, enc_env, "cdr"), enc_env, eval_env)
    return list_value(tail, enc_env)


def cons[T: VSA[Any]](rand: T, enc_env: Encoder[T], eval_env: EvalEnvironment[T]) -> T:
    """`(cons x xs)`: the list with head `x` and tail `xs`.

    The tail must be a list. A datum has no dotted pairs, so neither does a
    value, and a pair could not be read back by `Decoder.decode_datum`.

    The head is memorized, so that `car` can clean it up again even when it is
    a value computed at runtime rather than one the encoder drew.

    Args:
    -   rand (VSA): The untagged list of argument forms.
    -   enc_env (Encoder): The encoding environment.
    -   eval_env (EvalEnvironment): The evaluation environment.

    Returns:
        The new list, as a value.

    Raises:
        `VSAInterpreterError` if `xs` is not a list.
    """
    head, tail = arguments(rand, enc_env, eval_env, 2)
    cell = enc_env.list.cons(
        enc_env.list.memorize(head), list_cell(tail, enc_env, "cons")
    )
    return cell + enc_env.tag_for(tuple)


def and_[T: VSA[Any]](rand: T, enc_env: Encoder[T], eval_env: EvalEnvironment[T]) -> T:
    """`(and x y)`: whether both arguments are true. Short-circuits, so `y` is
    not evaluated when `x` is false.

    Args:
    -   rand (VSA): The untagged list of argument forms.
    -   enc_env (Encoder): The encoding environment.
    -   eval_env (EvalEnvironment): The evaluation environment.

    Returns:
        `#t` if both arguments are true, otherwise `#f`.
    """
    lhs, rhs = items(rand, enc_env, 2)

    if not is_truthy(evaluate(lhs, enc_env, eval_env), enc_env):
        return boolean(False, enc_env)

    return boolean(is_truthy(evaluate(rhs, enc_env, eval_env), enc_env), enc_env)


def equals[T: VSA[Any]](
    lhs: T, rhs: T, enc_env: Encoder[T], eval_env: EvalEnvironment[T]
) -> bool:
    """Whether two values are equal, comparing lists element by element.

    Args:
    -   lhs (VSA): The left-hand value.
    -   rhs (VSA): The right-hand value.
    -   enc_env (Encoder): The encoding environment.
    -   eval_env (EvalEnvironment): The evaluation environment.

    Returns:
        `True` if the values are equal.
    """
    lhs_is_atomic = is_atom(lhs, enc_env)
    rhs_is_atomic = is_atom(rhs, enc_env)

    if lhs_is_atomic and rhs_is_atomic:
        # Two values of one class share its tag, which alone would make them
        # look alike, so only the untagged bodies are compared.
        cls = node_class(lhs, enc_env)
        if cls is not node_class(rhs, enc_env):
            return False

        lhs_body, rhs_body = untag(lhs, cls, enc_env), untag(rhs, cls, enc_env)
        if cls is syntax.Integer and enc_env.integer_encoding_scheme == "list":
            return peano_equal(lhs_body, rhs_body, enc_env)

        return is_approx_eq(lhs_body, rhs_body, enc_env)

    if lhs_is_atomic != rhs_is_atomic:
        return False

    lhs_cell = untag(lhs, tuple, enc_env)
    rhs_cell = untag(rhs, tuple, enc_env)

    heads_equal = equals(
        car(lhs_cell, enc_env, eval_env),
        car(rhs_cell, enc_env, eval_env),
        enc_env,
        eval_env,
    )
    return heads_equal and equals(
        list_value(cdr(lhs_cell, enc_env, eval_env), enc_env),
        list_value(cdr(rhs_cell, enc_env, eval_env), enc_env),
        enc_env,
        eval_env,
    )


def eq[T: VSA[Any]](rand: T, enc_env: Encoder[T], eval_env: EvalEnvironment[T]) -> T:
    """`(eq? x y)`: whether two values are equal, see `equals`.

    Args:
    -   rand (VSA): The untagged list of argument forms.
    -   enc_env (Encoder): The encoding environment.
    -   eval_env (EvalEnvironment): The evaluation environment.

    Returns:
        `#t` if the values are equal, otherwise `#f`.
    """
    lhs, rhs = arguments(rand, enc_env, eval_env, 2)
    return boolean(equals(lhs, rhs, enc_env, eval_env), enc_env)


def atom[T: VSA[Any]](rand: T, enc_env: Encoder[T], eval_env: EvalEnvironment[T]) -> T:
    """`(atom? x)`: whether `x` is atomic, meaning anything but a non-empty
    list.

    Args:
    -   rand (VSA): The untagged list of argument forms.
    -   enc_env (Encoder): The encoding environment.
    -   eval_env (EvalEnvironment): The evaluation environment.

    Returns:
        `#t` if the value is atomic, otherwise `#f`.
    """
    (value,) = arguments(rand, enc_env, eval_env, 1)
    return boolean(is_atom(value, enc_env), enc_env)


def int_[T: VSA[Any]](rand: T, enc_env: Encoder[T], eval_env: EvalEnvironment[T]) -> T:
    """`(int? x)`: whether `x` is an integer.

    Args:
    -   rand (VSA): The untagged list of argument forms.
    -   enc_env (Encoder): The encoding environment.
    -   eval_env (EvalEnvironment): The evaluation environment.

    Returns:
        `#t` if the value is an integer, otherwise `#f`.
    """
    (value,) = arguments(rand, enc_env, eval_env, 1)
    return boolean(is_int(value, enc_env), enc_env)


def if_[T: VSA[Any]](rand: T, enc_env: Encoder[T], eval_env: EvalEnvironment[T]) -> T:
    """Conditional evaluation, `list[test, consequent, alternative]` once
    untagged. Evaluates the test, then the consequent if the test is true and
    the alternative otherwise. Both `#f` and `nil` count as false.

    Args:
    -   rand (VSA): The untagged conditional.
    -   enc_env (Encoder): The encoding environment.
    -   eval_env (EvalEnvironment): The evaluation environment.

    Returns:
        The result of the branch taken.

    Raises:
        `VSAInterpreterError`.
    """
    test, consequent, alternative = items(rand, enc_env, 3)
    condition = evaluate(test, enc_env, eval_env)

    if is_nil(condition, enc_env) or is_false(condition, enc_env):
        return evaluate(alternative, enc_env, eval_env)
    else:
        return evaluate(consequent, enc_env, eval_env)


def quote[T: VSA[Any]](rand: T, enc_env: Encoder[T], eval_env: EvalEnvironment[T]) -> T:
    """A quotation, `list[datum]` once untagged, evaluates to its datum.

    `Encoder.encode_datum` writes a datum exactly as the value it stands for,
    so the datum needs no further work.

    Args:
    -   rand (VSA): The untagged quotation.
    -   enc_env (Encoder): The encoding environment.
    -   eval_env (EvalEnvironment): The evaluation environment.

    Returns:
        The quoted datum, as a value.
    """
    (datum,) = items(rand, enc_env, 1)
    return datum


def expand_template[T: VSA[Any]](
    template: T, enc_env: Encoder[T], eval_env: EvalEnvironment[T]
) -> T:
    """The value of a quasiquote template, see `Encoder.encode_template`.

    An `__unquote` part is replaced by the value of the form it holds, a
    `__list` part is rebuilt from its expanded items, and anything else holds
    no unquote and so is already a value.

    Args:
    -   template (VSA): An encoded template.
    -   enc_env (Encoder): The encoding environment.
    -   eval_env (EvalEnvironment): The evaluation environment.

    Returns:
        The template, with every unquoted part evaluated.
    """
    cls = node_class(template, enc_env)

    if cls is syntax.Unquote:
        (form,) = items(untag(template, cls, enc_env), enc_env, 1)
        return evaluate(form, enc_env, eval_env)

    if cls is tuple:
        expanded = [
            expand_template(item, enc_env, eval_env)
            for item in items(untag(template, cls, enc_env), enc_env)
        ]
        return enc_env.list.from_iterable(expanded) + enc_env.tag_for(tuple)

    return template


def quasiquote[T: VSA[Any]](
    rand: T, enc_env: Encoder[T], eval_env: EvalEnvironment[T]
) -> T:
    """A quasiquotation, `list[template]` once untagged, evaluates to its
    template with the unquoted parts evaluated.

    Args:
    -   rand (VSA): The untagged quasiquotation.
    -   enc_env (Encoder): The encoding environment.
    -   eval_env (EvalEnvironment): The evaluation environment.

    Returns:
        The expanded template, as a value.
    """
    (template,) = items(rand, enc_env, 1)
    return expand_template(template, enc_env, eval_env)


def integer_cell[T: VSA[Any]](value: T, enc_env: Encoder[T], who: str) -> T:
    """The untagged encoding of an integer value.

    Raises:
        `VSAInterpreterError` if the value is not an integer.
    """
    if not is_int(value, enc_env):
        raise VSAInterpreterError(f"{who}: expected an integer")

    return untag(value, syntax.Integer, enc_env)


def integer_value[T: VSA[Any]](cell: T, enc_env: Encoder[T]) -> T:
    """An untagged integer encoding as a value, tagged `__integer`."""
    return cell + enc_env.tag_for(syntax.Integer)


type IntegerOp[T: VSA[Any]] = Callable[[T, T, Encoder[T]], T]


def arithmetic[T: VSA[Any]](
    rand: T,
    enc_env: Encoder[T],
    eval_env: EvalEnvironment[T],
    who: str,
    peano: IntegerOp[T],
    residue: IntegerOp[T],
) -> T:
    """Apply a binary integer operation, in whichever integer encoding scheme
    `enc_env` uses, to the values of two arguments.

    Args:
    -   rand (VSA): The untagged list of argument forms.
    -   enc_env (Encoder): The encoding environment.
    -   eval_env (EvalEnvironment): The evaluation environment.
    -   who (str): The primitive's name, for error messages.
    -   peano (IntegerOp): The operation over `"list"` integers.
    -   residue (IntegerOp): The operation over `"residue"` integers.

    Returns:
        The result, as an integer value.

    Raises:
        `VSAInterpreterError` if either argument is not an integer.
    """
    lhs, rhs = arguments(rand, enc_env, eval_env, 2)
    x = integer_cell(lhs, enc_env, who)
    y = integer_cell(rhs, enc_env, who)

    op = peano if enc_env.integer_encoding_scheme == "list" else residue
    return integer_value(op(x, y, enc_env), enc_env)


# ================= Peano integers =================
#
# Under `"list"`, the encoder writes `0` as `nil` and `succ n` as `list[n]`,
# so a number is a cell nested as deep as its value, and its predecessor is
# its `car`. Each operation below works on these untagged cells, iteratively,
# so that a large number cannot exhaust Python's recursion limit.


def peano_is_zero[T: VSA[Any]](x: T, enc_env: Encoder[T]) -> bool:
    """Whether a Peano integer is zero."""
    return enc_env.list.is_nil(x)


def peano_succ[T: VSA[Any]](x: T, enc_env: Encoder[T]) -> T:
    """`succ x`, which is `list[x]`, as `Encoder.encode_integer` writes it.

    `x` is memorized, so that `peano_pred` can clean it up again.
    """
    return enc_env.list.cons(enc_env.list.memorize(x), enc_env.list.nil)


def peano_pred[T: VSA[Any]](x: T, enc_env: Encoder[T]) -> T:
    """The predecessor of a non-zero Peano integer, its `car`.

    Raises:
        `VSAInterpreterError` if the predecessor does not clean up.
    """
    pred = enc_env.list.car(x)
    if pred is None:
        raise VSAInterpreterError("the predecessor of this integer did not resolve")
    return pred


def peano_equal[T: VSA[Any]](x: T, y: T, enc_env: Encoder[T]) -> bool:
    """Whether two Peano integers are equal, by counting both down together.

    A computed number is a fresh cell rather than the one the encoder drew for
    a literal, so the two can only be compared by their depth.
    """
    while not (peano_is_zero(x, enc_env) or peano_is_zero(y, enc_env)):
        x, y = peano_pred(x, enc_env), peano_pred(y, enc_env)

    return peano_is_zero(x, enc_env) and peano_is_zero(y, enc_env)


def list_add[T: VSA[Any]](x: T, y: T, enc_env: Encoder[T]) -> T:
    """Peano addition.

    ```
    add (x, 0)      = x
    add (x, succ y) = succ (add (x, y))
    ```
    """
    while not peano_is_zero(y, enc_env):
        x = peano_succ(x, enc_env)
        y = peano_pred(y, enc_env)

    return x


def list_sub[T: VSA[Any]](x: T, y: T, enc_env: Encoder[T]) -> T:
    """Truncated Peano subtraction, which stops at zero.

    ```
    sub (x, 0)           = x
    sub (0, y)           = 0
    sub (succ x, succ y) = sub (x, y)
    ```
    """
    while not (peano_is_zero(x, enc_env) or peano_is_zero(y, enc_env)):
        x, y = peano_pred(x, enc_env), peano_pred(y, enc_env)

    return x


def list_mul[T: VSA[Any]](x: T, y: T, enc_env: Encoder[T]) -> T:
    """Peano multiplication.

    ```
    mul (x, 0)      = 0
    mul (x, succ y) = add (x, mul (x, y))
    ```
    """
    product = enc_env.list.nil
    while not peano_is_zero(y, enc_env):
        product = list_add(product, x, enc_env)
        y = peano_pred(y, enc_env)

    return product


def list_div[T: VSA[Any]](x: T, y: T, enc_env: Encoder[T]) -> T:
    """Peano division, which the list integer scheme does not have.

    Raises:
        `VSAInterpreterError`, always.
    """
    raise VSAInterpreterError("/: the list integer scheme has no division")


# ================= Residue integers =================
#
# Under `"residue"`, a number is a `TRHC.number` drawn from the encoder's own
# basis, carried in `enc_env.vsa_type`. The residue operations are statics over
# arrays, so each operation below unwraps, applies one, and wraps the result.
# `enc_env.integer_basis` is passed wherever one is needed, never the basis
# shared on `TRHC`, which can belong to another encoder.


def rhc_add[T: VSA[Any]](x: T, y: T, enc_env: Encoder[T]) -> T:
    """Residue addition, `TRHC.residue_add`."""
    return enc_env.vsa_type.from_array(TRHC.residue_add(x.data, y.data))


def rhc_sub[T: VSA[Any]](x: T, y: T, enc_env: Encoder[T]) -> T:
    """Residue subtraction, `TRHC.residue_sub`. The result wraps around modulo
    the period of the moduli, so a "negative" result reads as a large number.
    """
    return enc_env.vsa_type.from_array(TRHC.residue_sub(x.data, y.data))


def rhc_mul[T: VSA[Any]](x: T, y: T, enc_env: Encoder[T]) -> T:
    """Residue multiplication, `TRHC.residue_mul`."""
    return enc_env.vsa_type.from_array(
        TRHC.residue_mul(x.data, y.data, enc_env.integer_basis)
    )


def rhc_div[T: VSA[Any]](x: T, y: T, enc_env: Encoder[T]) -> T:
    """Residue division, `TRHC.residue_div`, rounded to the nearest whole
    number.

    Raises:
        `VSAInterpreterError` on division by zero.
    """
    quotient = TRHC.residue_div(x.data, y.data, enc_env.integer_basis)
    if quotient is None:
        raise VSAInterpreterError("/: division by zero")
    return enc_env.vsa_type.from_array(quotient)


def add[T: VSA[Any]](rand: T, enc_env: Encoder[T], eval_env: EvalEnvironment[T]) -> T:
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
    -   enc_env (Encoder): The encoding environment.
    -   eval_env (EvalEnvironment): The evaluation environment.

    Returns:
        The sum of the two numbers, using the encoding scheme provided.

    """
    return arithmetic(rand, enc_env, eval_env, "+", list_add, rhc_add)


def sub[T: VSA[Any]](rand: T, enc_env: Encoder[T], eval_env: EvalEnvironment[T]) -> T:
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
    -   enc_env (Encoder): The encoding environment.
    -   eval_env (EvalEnvironment): The evaluation environment.

    Returns:
        The difference of the two numbers, using the encoding scheme provided.

    """
    return arithmetic(rand, enc_env, eval_env, "-", list_sub, rhc_sub)


def mul[T: VSA[Any]](rand: T, enc_env: Encoder[T], eval_env: EvalEnvironment[T]) -> T:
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
    -   enc_env (Encoder): The encoding environment.
    -   eval_env (EvalEnvironment): The evaluation environment.

    Returns:
        The product of the two numbers, using the encoding scheme provided.

    """
    return arithmetic(rand, enc_env, eval_env, "*", list_mul, rhc_mul)


def div[T: VSA[Any]](rand: T, enc_env: Encoder[T], eval_env: EvalEnvironment[T]) -> T:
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
    -   enc_env (Encoder): The encoding environment.
    -   eval_env (EvalEnvironment): The evaluation environment.

    Returns:
        The fraction of the two numbers, using the encoding scheme provided.

    Raises:
        `VSAInterpreterError` under `"list"`, which has no division, and on
        division by zero.
    """
    return arithmetic(rand, enc_env, eval_env, "/", list_div, rhc_div)


def evaluate_define[T: VSA[Any]](
    define_body: T,
    enc_env: Encoder[T],
    eval_env: EvalEnvironment[T],
) -> T:
    """Evaluate a definition, `list[name, value]` once untagged, binding the
    value of `value` to `name` in `eval_env.define_mem`.

    `name` is the untagged name vector, which is what `lookup` is given once
    it takes the `__variable` tag off a variable.

    Args:
    -   define_body (VSA): The untagged definition.
    -   enc_env (Encoder): The encoding environment.
    -   eval_env (EvalEnvironment): The evaluation environment.

    Returns:
        A `nil` value, as per the specification.

    Raises:
        `VSAInterpreterError`.
    """
    name, value = items(define_body, enc_env, 2)
    eval_env.define_mem.associate(name, evaluate(value, enc_env, eval_env))
    return nil(enc_env)


def lambda_parts[T: VSA[Any]](fn: T, enc_env: Encoder[T]) -> tuple[list[T], T]:
    """Take a function value apart into its parameters and its body.

    Under dynamic scoping a function is its own `syntax.Lambda` encoding,
    `list[list[x y ...] + __parameters, body] + __lambda`, read the way
    `Decoder.decode_form` reads one.

    Args:
    -   fn (VSA): A function value.
    -   enc_env (Encoder): The encoding environment.

    Returns:
        The untagged name vector of each parameter, in order, and the
        unevaluated body.

    Raises:
        `VSAInterpreterError` if `fn` is not a function, or has degraded past
        recovery.
    """
    if not is_function(fn, enc_env):
        raise VSAInterpreterError("not a procedure")

    marked, body = items(untag(fn, syntax.Lambda, enc_env), enc_env, 2)
    names = Decoder(enc_env).strip(marked, enc_env.symbols["__parameters"])
    return items(names, enc_env), body


def extend_frame[T: VSA[Any]](
    locals_: memory.VSAAssociative[T] | None,
    params: list[T],
    values: list[T],
    enc_env: Encoder[T],
) -> memory.VSAAssociative[T]:
    """A new local frame: a copy of `locals_` with each parameter bound to its
    value.

    `locals_` itself is never modified, so a caller's frame is untouched by
    whatever its callee binds. A parameter shadows an identical name already
    bound, because associating an identical key replaces its value.

    Copying the whole frame on every call is the simple approach, and costs a
    copy per level of recursion; chaining frames to a parent would avoid it.

    Args:
    -   locals_ (VSAAssociative | None): The frame to extend, or `None` for an
            empty one.
    -   params (list[VSA]): The untagged name vector of each parameter.
    -   values (list[VSA]): The value of each argument, in the same order.
    -   enc_env (Encoder): The encoding environment.

    Returns:
        The extended frame.
    """
    frame = (
        memory.VSAAssociative(enc_env.vsa_type, enc_env.dim)
        if locals_ is None
        else deepcopy(locals_)
    )

    for param, value in zip(params, values, strict=True):
        frame.associate(param, value)

    return frame


def evaluate_function_application[T: VSA[Any]](
    operator: T,
    operand: T,
    enc_env: Encoder[T],
    eval_env: EvalEnvironment[T],
) -> T:
    """Apply a function value to a list of argument forms.

    The arguments are evaluated in the caller's environment. The body is then
    evaluated in the caller's frame extended with the parameters, which is
    what makes scoping dynamic: the body sees whatever its caller had bound,
    not what was bound where the lambda was written.

    Args:
    -   operator (VSA): A function value, see `lambda_parts`.
    -   operand (VSA): The untagged list of argument forms.
    -   enc_env (Encoder): The encoding environment.
    -   eval_env (EvalEnvironment): The evaluation environment.

    Returns:
        The value of the body.

    Raises:
        `VSAInterpreterError` if the number of arguments does not match the
        number of parameters.
    """
    params, body = lambda_parts(operator, enc_env)
    values = [evaluate(arg, enc_env, eval_env) for arg in items(operand, enc_env)]

    if len(params) != len(values):
        raise VSAInterpreterError(
            f"expected {len(params)} arguments, but got {len(values)}"
        )

    locals_ = extend_frame(eval_env.locals_, params, values, enc_env)
    return evaluate(body, enc_env, EvalEnvironment(eval_env.define_mem, locals_))


def lookup[T: VSA[Any]](
    name: T, enc_env: Encoder[T], eval_env: EvalEnvironment[T]
) -> T:
    """Resolve a variable, in `eval_env.locals_` first, then `define_mem`.

    Args:
    -   name (VSA): The untagged name vector of the variable.
    -   enc_env (Encoder): The encoding environment.
    -   eval_env (EvalEnvironment): The evaluation environment.

    Returns:
        The value bound to `name`.

    Raises:
        `VSAInterpreterError` if `name` is bound in neither.
    """
    if (
        eval_env.locals_ is not None
        and (local := eval_env.locals_.deref(name)) is not None
    ):
        return local

    if (defined := eval_env.define_mem.deref(name)) is not None:
        return defined

    raise VSAInterpreterError(f"unbound variable: {describe_name(name, enc_env)}")


type Primitive = Callable[[VSA[Any], Encoder[Any], EvalEnvironment[Any]], VSA[Any]]

PRIMITIVES: dict[str, Primitive] = {
    "car": car_primitive,
    "cdr": cdr_primitive,
    "cons": cons,
    "eq?": eq,
    "atom?": atom,
    "int?": int_,
    "and": and_,
    "+": add,
    "-": sub,
    "*": mul,
    "/": div,
}
"""The `op` of a `syntax.PrimitiveCall`, by name, to its implementation. These
are the grammar's `_unary_prim` and `_binary_prim`.
"""


def evaluate_primitive_call[T: VSA[Any]](
    body: T, enc_env: Encoder[T], eval_env: EvalEnvironment[T]
) -> T:
    """Evaluate a primitive call, `list[op, arg...]` once untagged.

    `op` is the untagged name vector of the primitive, so it is matched
    against the primitives' names directly.

    Args:
    -   body (VSA): The untagged primitive call.
    -   enc_env (Encoder): The encoding environment.
    -   eval_env (EvalEnvironment): The evaluation environment.

    Returns:
        The result of applying the primitive to its arguments.

    Raises:
        `VSAInterpreterError` if `op` resembles no primitive.
    """
    op = car(body, enc_env, eval_env)
    rand = cdr(body, enc_env, eval_env)

    name = max(PRIMITIVES, key=lambda name: op.sim(enc_env.symbols[name]))
    if op.sim(enc_env.symbols[name]) <= memory.noise_threshold(enc_env.dim):
        raise VSAInterpreterError(f"not a primitive: {describe_name(op, enc_env)}")

    return PRIMITIVES[name](rand, enc_env, eval_env)


def evaluate_application[T: VSA[Any]](
    body: T, enc_env: Encoder[T], eval_env: EvalEnvironment[T]
) -> T:
    """Evaluate an application, `list[func, arg...]` once untagged.

    Args:
    -   body (VSA): The untagged application.
    -   enc_env (Encoder): The encoding environment.
    -   eval_env (EvalEnvironment): The evaluation environment.

    Returns:
        The result of applying the value of `func` to the arguments.

    Raises:
        `VSAInterpreterError` if `func` does not evaluate to a lambda.
    """
    func = evaluate(car(body, enc_env, eval_env), enc_env, eval_env)
    rand = cdr(body, enc_env, eval_env)

    if not is_function(func, enc_env):
        raise VSAInterpreterError("not a procedure")

    return evaluate_function_application(func, rand, enc_env, eval_env)


def evaluate_sequence[T: VSA[Any]](
    body: T, enc_env: Encoder[T], eval_env: EvalEnvironment[T]
) -> T:
    """Evaluate a list of forms in order, returning the value of the last.

    Serves `syntax.Sequence`, `syntax.DefineBlock` and `syntax.Program`, which
    are all encoded as a plain list of their forms.

    Args:
    -   body (VSA): The untagged list of forms.
    -   enc_env (Encoder): The encoding environment.
    -   eval_env (EvalEnvironment): The evaluation environment.

    Returns:
        The value of the last form, or `nil` if there are none.
    """
    result = nil(enc_env)
    for form in enc_env.list.to_list(body):
        result = evaluate(form, enc_env, eval_env)
    return result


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


def evaluate[T: VSA[Any]](
    expr: T, enc_env: Encoder[T], eval_env: EvalEnvironment[T]
) -> T:
    """Evaluate an encoded form, dispatching on the node class of its tag.

    Args:
    -   expr (VSA): An encoded form.
    -   enc_env (Encoder): The encoding environment used in encoding.
    -   eval_env (EvalEnvironment): The evaluation environment.

    Returns:
        A vector-symbol representing the result of the evaluation.

    Raises:
        `VSAInterpreterError`.
    """
    cls = node_class(expr, enc_env)

    if cls in SELF_EVALUATING:
        return expr

    body = untag(expr, cls, enc_env)

    # A dotted name is a value pattern, so each arm tests the class itself.
    match cls:
        case syntax.Variable:
            return lookup(body, enc_env, eval_env)
        case syntax.Quote:
            return quote(body, enc_env, eval_env)
        case syntax.Quasiquote:
            return quasiquote(body, enc_env, eval_env)
        case syntax.If:
            return if_(body, enc_env, eval_env)
        case syntax.Define:
            return evaluate_define(body, enc_env, eval_env)
        case syntax.PrimitiveCall:
            return evaluate_primitive_call(body, enc_env, eval_env)
        case syntax.Application:
            return evaluate_application(body, enc_env, eval_env)
        case syntax.Sequence | syntax.DefineBlock | syntax.Program:
            return evaluate_sequence(body, enc_env, eval_env)
        case _:
            raise VSAInterpreterError(f"{cls.__name__} cannot be evaluated here")


def decode_value[T: VSA[Any]](
    value: T, enc_env: Encoder[T]
) -> syntax.Datum | syntax.Lambda:
    """Read a value back as Python data, through `Decoder`.

    Values are tagged as `Encoder.encode_datum` tags a datum, so every value
    but a function reads back as the datum it would be quoted as: an `int`, a
    `bool`, a `syntax.Symbol`, or a tuple, `()` being `nil`. A function is its
    own `syntax.Lambda` encoding, and reads back as that.

    Args:
    -   value (VSA): A value produced by `evaluate`.
    -   enc_env (Encoder): The encoding environment.

    Returns:
        The datum, or the `syntax.Lambda`, that `value` encodes.

    Raises:
        `VSAInterpreterError` if `value` has degraded past recovery.
    """
    decoder = Decoder(enc_env)

    try:
        if is_function(value, enc_env):
            form = decoder.decode_form(value)
            assert isinstance(form, syntax.Lambda)
            return form

        return decoder.decode_datum(value)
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
        The value of the program's last form, decoded by `decode_value`.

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
    encoded_rep = encoder.encode(program)

    eval_env = EvalEnvironment(memory.VSAAssociative(vsa, dim), None)

    result = evaluate(encoded_rep, encoder, eval_env)
    return decode_value(result, encoder)
