"""Interactive REPL for plate."""

import readline  # noqa: F401
import sys
import tempfile
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Literal, Self, override

from . import graph, memory, syntax
from .encoder.encoder import Encoder
from .interpreter.interpreter import InterpreterError
from .interpreter.vsainterp import VSAInterpreter
from .parser import ParseError, parse
from .trace import Trace, Tracer
from .vsa.hrr import HRR, Scheme
from .vsa.hrr import SCHEMES as VECTOR_SCHEMES

type IntegerScheme = Literal["list", "residue"]
type ListScheme = Literal["rfp", "kanerva"]

INTEGER_SCHEMES: tuple[IntegerScheme, ...] = ("list", "residue")
LIST_SCHEMES: tuple[ListScheme, ...] = ("rfp", "kanerva")
DEFAULT_DIM = 2048

GRAPH_PATH = Path(tempfile.gettempdir()) / "plate-graph.html"
"""Where `]graph` writes its page, replaced each time."""

PROMPT = "plate> "
CONTINUATION_PROMPT = "  ... "
COMMAND_PREFIX = "]"


def _drawn_with(drawn: Scheme) -> type[HRR]:
    """An `HRR` whose `new` draws with `drawn` by default.

    The encoder, its lists and its memories all call `new(dim)` without a
    scheme, so the scheme is carried by the class they are given instead.
    """

    class Drawn(HRR):
        @override
        @classmethod
        def new(cls, dim: int, scheme: Scheme = drawn) -> Self:
            return super().new(dim, scheme)

    Drawn.__name__ = Drawn.__qualname__ = f"HRR[{drawn}]"
    return Drawn


VECTOR_TYPES: dict[Scheme, type[HRR]] = {
    scheme: _drawn_with(scheme) for scheme in VECTOR_SCHEMES
}
"""The VSA class an encoder is given for each way of drawing vectors."""


@dataclass
class ReplState:
    integer_scheme: IntegerScheme = INTEGER_SCHEMES[0]
    # Not "rfp": its cells grow without bound as heads nest, and all resemble
    # one another, so even a Peano 42 cannot be read back under it.
    list_scheme: ListScheme = "kanerva"
    vector_scheme: Scheme = VECTOR_SCHEMES[0]
    dim: int = DEFAULT_DIM
    running: bool = True
    # Built from the settings above when first needed, and kept so that
    # definitions last from one input to the next.
    interpreter: VSAInterpreter[HRR] | None = field(default=None, repr=False)

    def get_interpreter(self) -> VSAInterpreter[HRR]:
        """The interpreter for the current settings, built if there is none."""
        if self.interpreter is None:
            vsa_type = VECTOR_TYPES[self.vector_scheme]
            encoder = Encoder(
                vsa_type=vsa_type,
                dim=self.dim,
                cleanup_memory=memory.VSACleanup(vsa_type, self.dim),
                associative_memory=memory.VSAAssociative(vsa_type, self.dim),
                integer_encoding_scheme=self.integer_scheme,
                list_encoding_scheme=self.list_scheme,
            )
            self.interpreter = VSAInterpreter(encoder)
        return self.interpreter

    def reset(self) -> None:
        """Drop the interpreter, so the next input builds one for the current
        settings. Its definitions go with it: they are vectors drawn by the
        old encoder, which mean nothing to a new one.
        """
        if self.interpreter is not None:
            self.interpreter = None
            print(
                "note: interpreter reset; earlier definitions are gone",
                file=sys.stderr,
            )


class CommandError(Exception):
    pass


def _choose[T: str](args: list[str], choices: tuple[T, ...], command: str) -> T:
    if len(args) != 1 or args[0] not in choices:
        raise CommandError(
            f"usage: {COMMAND_PREFIX}{command} {'|'.join(choices)}"
        )
    return next(choice for choice in choices if choice == args[0])


@dataclass(frozen=True)
class Command:
    handler: Callable[[ReplState, list[str]], None]
    usage: str
    description: str


def cmd_help(_state: ReplState, args: list[str]) -> None:
    if args:
        raise CommandError(f"usage: {COMMAND_PREFIX}help")
    width = max(len(command.usage) for command in COMMANDS.values())
    for command in COMMANDS.values():
        print(f"  {command.usage:<{width}}  {command.description}")


def cmd_quit(state: ReplState, args: list[str]) -> None:
    if args:
        raise CommandError(f"usage: {COMMAND_PREFIX}quit")
    state.running = False


def cmd_debug(state: ReplState, args: list[str]) -> None:
    if args:
        raise CommandError(f"usage: {COMMAND_PREFIX}debug")
    shown = [f for f in fields(state) if f.repr]
    width = max(len(f.name) for f in shown)
    for f in shown:
        print(f"  {f.name:<{width}}  {getattr(state, f.name)!r}")


def cmd_int(state: ReplState, args: list[str]) -> None:
    if not args:
        print(state.integer_scheme)
        return
    scheme: IntegerScheme = _choose(args, INTEGER_SCHEMES, "int")
    if scheme != state.integer_scheme:
        state.integer_scheme = scheme
        state.reset()


def cmd_list(state: ReplState, args: list[str]) -> None:
    if not args:
        print(state.list_scheme)
        return
    scheme: ListScheme = _choose(args, LIST_SCHEMES, "list")
    if scheme != state.list_scheme:
        state.list_scheme = scheme
        state.reset()


def cmd_vector(state: ReplState, args: list[str]) -> None:
    if not args:
        print(state.vector_scheme)
        return
    scheme: Scheme = _choose(args, VECTOR_SCHEMES, "vector")
    if scheme != state.vector_scheme:
        state.vector_scheme = scheme
        state.reset()


def cmd_dim(state: ReplState, args: list[str]) -> None:
    if not args:
        print(state.dim)
        return
    usage = f"usage: {COMMAND_PREFIX}dim N, where N is a positive integer"
    if len(args) != 1 or not args[0].isdigit() or int(args[0]) <= 0:
        raise CommandError(usage)
    dim = int(args[0])
    if dim != state.dim:
        state.dim = dim
        state.reset()


def _graph(
    state: ReplState, args: list[str], command: str, value: bool
) -> None:
    """Trace a program, or the value it evaluates to, and open the drawing."""
    if not args:
        raise CommandError(f"usage: {COMMAND_PREFIX}{command} EXPR")
    source = " ".join(args)
    try:
        program = parse(source)
        interpreter = state.get_interpreter()
        encoded = (
            interpreter.eval(program)
            if value
            else interpreter.encoder.encode(program)
        )
        trace = Tracer(interpreter.encoder).trace(
            encoded, interpreter.env.define_mem
        )
    except (ParseError, InterpreterError) as e:
        raise CommandError(str(e)) from e
    except (ValueError, RuntimeError, RecursionError) as e:
        raise CommandError(f"error: {e}") from e

    _open(trace, source)


def _open(trace: Trace, title: str) -> None:
    """Write the page drawing `trace` and open it in a browser."""
    path = graph.write(trace, title, GRAPH_PATH)
    print(f"wrote {path}")
    _ = webbrowser.open(path.as_uri())


def cmd_graph(state: ReplState, args: list[str]) -> None:
    _graph(state, args, "graph", value=False)


def cmd_graph_value(state: ReplState, args: list[str]) -> None:
    _graph(state, args, "graph-value", value=True)


def cmd_env(state: ReplState, args: list[str]) -> None:
    if args:
        raise CommandError(f"usage: {COMMAND_PREFIX}env")
    interpreter = state.get_interpreter()
    trace = Tracer(interpreter.encoder).trace_environment(
        interpreter.env.define_mem
    )
    _open(trace, "the environment")


COMMANDS: dict[str, Command] = {
    "help": Command(
        cmd_help,
        f"{COMMAND_PREFIX}help",
        "Show this list of commands",
    ),
    "quit": Command(
        cmd_quit,
        f"{COMMAND_PREFIX}quit",
        "Exit the REPL (Ctrl+D also works)",
    ),
    "debug": Command(
        cmd_debug,
        f"{COMMAND_PREFIX}debug",
        "Dump the current REPL state",
    ),
    "int": Command(
        cmd_int,
        f"{COMMAND_PREFIX}int [{'|'.join(INTEGER_SCHEMES)}]",
        "Set the integer encoding scheme, or show it if no argument is given",
    ),
    "list": Command(
        cmd_list,
        f"{COMMAND_PREFIX}list [{'|'.join(LIST_SCHEMES)}]",
        "Set the list encoding scheme, or show it if no argument is given",
    ),
    "vector": Command(
        cmd_vector,
        f"{COMMAND_PREFIX}vector [{'|'.join(VECTOR_SCHEMES)}]",
        "Set how vector-symbols are drawn, or show it if no argument is given",
    ),
    "dim": Command(
        cmd_dim,
        f"{COMMAND_PREFIX}dim [N]",
        "Set the dimension of vector-symbols, or show it if no argument is given",
    ),
    "graph": Command(
        cmd_graph,
        f"{COMMAND_PREFIX}graph EXPR",
        "Draw how EXPR is encoded, and what its variables are bound to",
    ),
    "graph-value": Command(
        cmd_graph_value,
        f"{COMMAND_PREFIX}graph-value EXPR",
        "Evaluate EXPR, keeping its definitions, and draw how its value is encoded",
    ),
    "env": Command(
        cmd_env,
        f"{COMMAND_PREFIX}env",
        "Draw the definitions made so far, and how full the memories are",
    ),
}


def run_command(line: str, state: ReplState) -> None:
    parts = line.removeprefix(COMMAND_PREFIX).split()
    hint = f"type {COMMAND_PREFIX}help for a list of commands"
    if not parts:
        raise CommandError(f"expected a command; {hint}")
    name, *args = parts
    if name not in COMMANDS:
        raise CommandError(f"unknown command {COMMAND_PREFIX}{name}; {hint}")
    COMMANDS[name].handler(state, args)


def show(value: syntax.Datum | syntax.Lambda) -> str:
    """A value as the REPL prints it, in the syntax of the language."""
    match value:
        # bool is a subclass of int, so it is tested first.
        case bool():
            return "#t" if value else "#f"
        case int():
            return str(value)
        case syntax.Symbol():
            return str(value)
        case tuple():
            return "(" + " ".join(show(item) for item in value) + ")"
        case syntax.Lambda(params, _):
            return f"#<lambda ({' '.join(params)})>"


def evaluate(
    source: str, state: ReplState, filename: str | None = None
) -> bool:
    """Evaluate a program and print its value, or the error it raised.
    Returns whether it was evaluated without error. A parse error is located
    in `filename`, if one is given.

    A program whose last form is a definition prints nothing, as its value is
    always `nil`.
    """
    try:
        program = parse(source, filename=filename)
        interpreter = state.get_interpreter()
        value = interpreter.eval(program)
        if not program.forms or not isinstance(
            program.forms[-1], (syntax.Define, syntax.DefineBlock)
        ):
            print(show(interpreter.decode(value)))
        return True
    except (ParseError, InterpreterError) as e:
        print(e, file=sys.stderr)
    # Raised from below the interpreter: a negative Peano literal, a memory
    # too small for its contents, or a recursion too deep for Python.
    except (ValueError, RuntimeError, RecursionError) as e:
        print(f"error: {e}", file=sys.stderr)
    return False


def read_source() -> str:
    """Read lines until the parentheses balance, so that a program, or a
    command given one such as `]graph`, can span several lines.
    """
    source = input(PROMPT).strip()
    # The grammar has no strings or comments, so counting parens is exact.
    while source.count("(") > source.count(")"):
        source += "\n" + input(CONTINUATION_PROMPT)
    return source


def run(state: ReplState) -> None:
    while state.running:
        try:
            source = read_source()
        except EOFError:  # Ctrl+D
            print()
            break
        except KeyboardInterrupt:  # Ctrl+C discards the current input
            print()
            continue

        if not source:
            continue
        if source.startswith(COMMAND_PREFIX):
            try:
                run_command(source, state)
            except CommandError as e:
                print(e, file=sys.stderr)
        else:
            _ = evaluate(source, state)
