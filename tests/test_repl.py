import pytest

from plate.cli import build_parser, main
from plate.repl import CONTINUATION_PROMPT, VECTOR_SCHEMES, ReplState, run


def run_repl(monkeypatch, *lines: str) -> list[str]:
    """Run the REPL on scripted input lines; return the prompts it asked with."""
    remaining = iter(lines)
    prompts = []

    def fake_input(prompt: str = "") -> str:
        prompts.append(prompt)
        try:
            return next(remaining)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr("builtins.input", fake_input)
    run(ReplState())
    return prompts


def test_prints_the_value(monkeypatch, capsys):
    run_repl(monkeypatch, "(+ 1 2)")
    assert capsys.readouterr().out.strip() == "3"


@pytest.mark.parametrize(
    "source, expected",
    [
        ("(or #f #f)", "#f"),
        ("(or #f #t)", "#t"),
        ("(or nil 1)", "#t"),
        # Short-circuits: the unbound `y` is never evaluated.
        ("(or #t y)", "#t"),
        ("(not #f)", "#t"),
        ("(not nil)", "#t"),
        ("(not 0)", "#f"),
        ("(not (or #f (not #t)))", "#t"),
    ],
)
def test_or_and_not(monkeypatch, capsys, source, expected):
    run_repl(monkeypatch, source)
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out.strip() == expected


def test_unbalanced_input_continues_on_next_line(monkeypatch, capsys):
    prompts = run_repl(monkeypatch, "(define (f x)", "  (+ x 1))", "(f 2)")
    assert CONTINUATION_PROMPT in prompts
    # The definition prints nothing, and is made once.
    assert capsys.readouterr().out.strip() == "3"


def test_evaluates_every_form_on_a_line(monkeypatch, capsys):
    run_repl(monkeypatch, "(define x 1) x")
    assert capsys.readouterr().out.strip() == "1"


def test_definitions_last_from_one_input_to_the_next(monkeypatch, capsys):
    run_repl(monkeypatch, "(define x 5)", "(+ x 1)")
    assert capsys.readouterr().out.strip() == "6"


def test_parse_error_is_reported_without_location_and_repl_continues(
    monkeypatch, capsys
):
    run_repl(monkeypatch, "(if 1 2)", "42")
    captured = capsys.readouterr()
    assert captured.err.startswith("unexpected ')', expected an expression")
    assert ":1:" not in captured.err
    assert captured.out.strip() == "42"


def test_evaluation_error_is_reported_and_repl_continues(monkeypatch, capsys):
    run_repl(monkeypatch, "y", "42")
    captured = capsys.readouterr()
    assert captured.err == "unbound variable: y\n"
    assert captured.out.strip() == "42"


def test_commands_still_work(monkeypatch, capsys):
    prompts = run_repl(monkeypatch, "]int residue", "]debug", "]quit", "never read")
    out = capsys.readouterr().out
    assert "'residue'" in out
    assert len(prompts) == 3


def test_vector_command_shows_and_sets_the_scheme(monkeypatch, capsys):
    run_repl(monkeypatch, "]vector", "]vector gaussian", "]vector")
    out = capsys.readouterr().out.split()

    assert out == ["unitary", "gaussian"]


def test_vector_command_rejects_an_unknown_scheme(monkeypatch, capsys):
    run_repl(monkeypatch, "]vector bipolar")

    assert "usage: ]vector unitary|gaussian" in capsys.readouterr().err


def test_vector_scheme_defaults_to_unitary():
    assert ReplState().vector_scheme == "unitary" == VECTOR_SCHEMES[0]


# ================= Command line =================


def test_cli_takes_a_vector_scheme():
    assert build_parser().parse_args(["-r", "-v", "gaussian"]).vector_scheme == (
        "gaussian"
    )


def test_cli_defaults_to_unitary():
    assert build_parser().parse_args(["-r"]).vector_scheme == "unitary"


def test_cli_rejects_an_unknown_vector_scheme(capsys):
    with pytest.raises(SystemExit):
        _ = build_parser().parse_args(["-r", "-v", "bipolar"])

    assert "invalid choice: 'bipolar'" in capsys.readouterr().err


def run_cli(monkeypatch, *argv: str) -> None:
    monkeypatch.setattr("sys.argv", ["plate", *argv])
    main()


def test_cli_interprets_text(monkeypatch, capsys):
    run_cli(monkeypatch, "-i", "(define x 2) (+ x 1)")
    assert capsys.readouterr().out.strip() == "3"


def test_cli_interpret_error_exits_nonzero(monkeypatch, capsys):
    with pytest.raises(SystemExit) as exc:
        run_cli(monkeypatch, "-i", "(+ 1")
    assert exc.value.code == 1
    assert capsys.readouterr().err


def test_cli_interpret_rejects_a_file(monkeypatch, capsys):
    with pytest.raises(SystemExit):
        run_cli(monkeypatch, "-i", "1", "prog.lisp")
    assert "--interpret cannot be used with a file" in capsys.readouterr().err


def test_cli_interpret_rejects_repl(monkeypatch, capsys):
    with pytest.raises(SystemExit):
        run_cli(monkeypatch, "-r", "-i", "1")
    assert "--repl cannot be used with --interpret" in capsys.readouterr().err


def test_cli_interprets_a_file(monkeypatch, capsys, tmp_path):
    program = tmp_path / "prog.lisp"
    program.write_text("(define x 2)\n(+ x 1)\n")
    run_cli(monkeypatch, str(program))
    assert capsys.readouterr().out.strip() == "3"


def test_cli_file_parse_error_names_the_file(monkeypatch, capsys, tmp_path):
    program = tmp_path / "bad.lisp"
    program.write_text("(+ 1")
    with pytest.raises(SystemExit) as exc:
        run_cli(monkeypatch, str(program))
    assert exc.value.code == 1
    assert f"{program}:1:" in capsys.readouterr().err


def test_cli_missing_file_is_an_error(monkeypatch, capsys, tmp_path):
    with pytest.raises(SystemExit) as exc:
        run_cli(monkeypatch, str(tmp_path / "missing.lisp"))
    assert exc.value.code == 2
    assert "cannot read" in capsys.readouterr().err
