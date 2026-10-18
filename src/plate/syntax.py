"""Data produced by the parser: reader datums and the evaluated-subset AST."""

from dataclasses import dataclass
from typing import override

# The reserved words, in the order their terminals appear in grammar.lark. A
# WORD whose whole text is one of these is lexed as that keyword, so none of
# them can be used as an identifier.
KEYWORDS = (
    "define", "lambda", "if", "let", "and", "or", "not", "car",
    "cdr", "cons", "nil", "eq?", "atom?", "int?", "quote", "quasiquote",
    "unquote", "begin",
)  # fmt: skip

# The OPERATOR terminal's alternatives. Each is a binary primitive, so these
# are the `op` of a PrimitiveCall alongside the keyword primitives.
OPERATORS = ("+", "-", "*", "/")

# The BOOLEAN terminal's alternatives: the constants whose source text is a
# fixed word. `nil` is a keyword, and INTEGER is a pattern rather than a set.
CONSTANTS = ("#t", "#f")


# ================= Reader datums =================


class Symbol(str):
    """A word, keyword, operator, `'` or `.` read as data."""

    __slots__ = ()  # pyright: ignore[reportUnannotatedClassAttribute]

    @override
    def __repr__(self) -> str:
        return f"Symbol({str.__repr__(self)})"


# Lists are tuples. Note that bool is a subclass of int: test for bool first.
type Datum = int | bool | Symbol | tuple[Datum, ...]


# ================= Expressions =================


@dataclass(frozen=True)
class Integer:
    value: int


@dataclass(frozen=True)
class Boolean:
    value: bool


@dataclass(frozen=True)
class Nil:
    pass


@dataclass(frozen=True)
class Variable:
    name: str


@dataclass(frozen=True)
class Quote:
    """`(quote d)` or `'d`: the datum `d`, unevaluated."""

    datum: Datum


@dataclass(frozen=True)
class Unquote:
    """`,e` or `(unquote e)` inside a quasiquote template: `e` is evaluated."""

    expr: Expr


# A datum that may contain Unquote parts.
type Template = int | bool | Symbol | Unquote | tuple[Template, ...]


@dataclass(frozen=True)
class Quasiquote:
    """`` `t `` or `(quasiquote t)`: `t` is data except for its Unquote parts."""

    template: Template


@dataclass(frozen=True)
class Lambda:
    params: tuple[str, ...]
    body: Expr


@dataclass(frozen=True)
class If:
    test: Expr
    then: Expr
    orelse: Expr


@dataclass(frozen=True)
class Sequence:
    """`(begin ...)` in expression position; the last form is an expression."""

    forms: tuple[Form, ...]


@dataclass(frozen=True)
class PrimitiveCall:
    op: str
    args: tuple[Expr, ...]


@dataclass(frozen=True)
class Application:
    func: Expr
    args: tuple[Expr, ...]


type Expr = (
    Integer
    | Boolean
    | Nil
    | Variable
    | Quote
    | Quasiquote
    | Lambda
    | If
    | Sequence
    | PrimitiveCall
    | Application
)


# ================= Definitions =================


@dataclass(frozen=True)
class Define:
    """`(define name value)`; `(define (f x) e)` is stored as a Lambda value."""

    name: str
    value: Expr


@dataclass(frozen=True)
class DefineBlock:
    """`(begin <definition>...)`, which contains only definitions."""

    definitions: tuple[Definition, ...]


type Definition = Define | DefineBlock
type Form = Definition | Expr


@dataclass(frozen=True)
class Program:
    forms: tuple[Form, ...]


# ================= Tags =================

# One tag per node class, naming the constructor an encoded node came from.
# The leading `__` keeps a tag apart from anything a program can write: a WORD
# is lowercase letters and `?`, so no source text can collide with one.
TAGS: dict[type, str] = {
    Integer: "__integer",
    Boolean: "__boolean",
    Nil: "__nil",
    Variable: "__variable",
    Quote: "__quote",
    Unquote: "__unquote",
    Quasiquote: "__quasiquote",
    Lambda: "__lambda",
    If: "__if",
    Sequence: "__sequence",
    PrimitiveCall: "__primitive_call",
    Application: "__application",
    Define: "__define",
    DefineBlock: "__define_block",
    Program: "__program",
    # Datums, which a quotation holds as data rather than code. An integer or
    # boolean datum reuses the tag of its literal, since it is the same value.
    Symbol: "__symbol",
    tuple: "__list",
}
