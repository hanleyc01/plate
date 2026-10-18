import argparse
import sys
from pathlib import Path

from . import repl
from .vsa.hrr import SCHEMES as VECTOR_SCHEMES


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="plate")
    _ = parser.add_argument(
        "file",
        nargs="?",
        type=Path,
        help="Path to a LISP file to be interpreted",
    )
    _ = parser.add_argument(
        "-s",
        "--integer-scheme",
        choices=repl.INTEGER_SCHEMES,
        default="list",
        help="Integer encoding scheme (default: %(default)s)",
    )
    _ = parser.add_argument(
        "-l",
        "--list-scheme",
        choices=repl.LIST_SCHEMES,
        default="kanerva",
        help="List encoding scheme (default: %(default)s)",
    )
    _ = parser.add_argument(
        "-v",
        "--vector-scheme",
        choices=VECTOR_SCHEMES,
        default=VECTOR_SCHEMES[0],
        help="Vector generation scheme (default: %(default)s)",
    )
    _ = parser.add_argument(
        "-i",
        "--interpret",
        metavar="TEXT",
        help="interpret TEXT directly instead of reading a file",
    )
    _ = parser.add_argument(
        "-r",
        "--repl",
        action="store_true",
        help="Start an interactive REPL",
    )
    _ = parser.add_argument(
        "-k",
        "--save-temps",
        action="store_true",
        default=True,
        help="Keep intermediate files instead of deleting them (default: %(default)s)",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.file is None and args.interpret is None and not args.repl:
        parser.print_usage()
        return

    state = repl.ReplState(
        integer_scheme=args.integer_scheme,
        list_scheme=args.list_scheme,
        vector_scheme=args.vector_scheme,
    )

    if args.repl:
        if args.file is not None:
            parser.error("--repl cannot be used with a file")
        if args.interpret is not None:
            parser.error("--repl cannot be used with --interpret")
        repl.run(state)
        return

    if args.interpret is not None:
        if args.file is not None:
            parser.error("--interpret cannot be used with a file")
        if not repl.evaluate(args.interpret, state):
            sys.exit(1)
        return

    file = args.file
    assert file is not None  # checked at the top
    try:
        source = file.read_text()
    except OSError as e:
        parser.error(f"cannot read {file}: {e.strerror}")
    if not repl.evaluate(source, state, filename=str(file)):
        sys.exit(1)


if __name__ == "__main__":
    main()
