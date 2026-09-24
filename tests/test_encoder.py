import numpy as np
import pytest

from plate import parser, syntax
from plate.encoder.encoder import INTERNAL_TAGS, Encoder
from plate.memory import VSAAssociative, VSACleanup, noise_threshold
from plate.vsa import HRR, TRHC

DIM = 1024

LIST_SCHEMES = ["kanerva", "rfp"]
INTEGER_SCHEMES = ["list", "residue"]


def build(**kwargs) -> Encoder[HRR]:
    """An encoder over HRR with fresh memories."""
    np.random.seed(0)
    return Encoder(
        HRR,
        DIM,
        VSACleanup(HRR, DIM),
        VSAAssociative(HRR, DIM),
        **kwargs,
    )


def untag(encoder: Encoder[HRR], node, encoded: HRR) -> HRR:
    """An encoded node with its tag taken back off, leaving the bare list."""
    return encoder.vsa_type.from_array(encoded.data - encoder.tag(node).data)


# One instance of every node class that `encode_form` implements.
NODES = {
    "define": syntax.Define("x", syntax.Integer(1)),
    "define_block": syntax.DefineBlock((syntax.Define("x", syntax.Nil()),)),
    "integer": syntax.Integer(3),
    "boolean": syntax.Boolean(True),
    "nil": syntax.Nil(),
    "variable": syntax.Variable("x"),
    "lambda": syntax.Lambda(("x", "y"), syntax.Variable("x")),
    "if": syntax.If(syntax.Boolean(True), syntax.Integer(1), syntax.Integer(2)),
    "sequence": syntax.Sequence((syntax.Variable("x"), syntax.Variable("y"))),
    "primitive_call": syntax.PrimitiveCall(
        "+", (syntax.Variable("x"), syntax.Integer(1))
    ),
    "application": syntax.Application(syntax.Variable("f"), (syntax.Integer(1),)),
}


# ================= The codebook =================


def test_every_name_a_program_can_write_has_a_symbol():
    encoder = build()

    written = syntax.KEYWORDS + syntax.OPERATORS + syntax.CONSTANTS

    assert all(name in encoder.symbols for name in written)


def test_every_node_class_has_a_symbol_for_its_tag():
    encoder = build()

    assert all(tag in encoder.symbols for tag in syntax.TAGS.values())
    assert all(tag in encoder.symbols for tag in INTERNAL_TAGS)


def test_the_roles_of_the_rfp_encoding_are_only_drawn_for_rfp():
    assert "__left" in build(list_encoding_scheme="rfp").symbols
    assert "__left" not in build(list_encoding_scheme="kanerva").symbols


def test_symbols_are_unrelated_to_one_another():
    encoder = build()

    symbols = list(encoder.symbols.values())
    worst = max(abs(x.sim(y)) for i, x in enumerate(symbols) for y in symbols[i + 1 :])

    assert worst < noise_threshold(DIM)


def test_symbols_are_memorized_for_cleanup():
    encoder = build()

    recalled = encoder.cleanup_memory.recall(encoder.symbols["__define"])

    assert recalled is not None
    assert recalled.data == pytest.approx(encoder.symbols["__define"].data)


def test_nil_is_the_one_the_list_was_built_around():
    encoder = build()

    assert encoder.list.nil.data == pytest.approx(encoder.symbols["nil"].data)


# ================= Tagging =================


@pytest.mark.parametrize("scheme", LIST_SCHEMES)
@pytest.mark.parametrize("name", NODES)
def test_a_node_carries_the_tag_of_its_class(name, scheme):
    encoder = build(list_encoding_scheme=scheme)
    node = NODES[name]

    encoded = encoder.encode_form(node)

    assert encoded.sim(encoder.tag(node)) > noise_threshold(DIM)


@pytest.mark.parametrize("scheme", LIST_SCHEMES)
@pytest.mark.parametrize("name", NODES)
def test_a_node_resembles_its_own_tag_most(name, scheme):
    encoder = build(list_encoding_scheme=scheme)
    node = NODES[name]

    encoded = encoder.encode_form(node)
    nearest = max(
        syntax.TAGS.values(), key=lambda tag: encoded.sim(encoder.symbols[tag])
    )

    assert nearest == syntax.TAGS[type(node)]


def test_a_program_carries_the_program_tag():
    encoder = build()

    encoded = encoder.encode(parser.parse("(define x 1) x"))

    assert encoded.sim(encoder.symbols["__program"]) > noise_threshold(DIM)


# ================= Structure =================


@pytest.mark.parametrize("scheme", LIST_SCHEMES)
@pytest.mark.parametrize(
    ("name", "arity"),
    [
        ("define", 2),
        ("define_block", 1),
        ("lambda", 2),
        ("if", 3),
        ("sequence", 2),
        ("primitive_call", 3),
        ("application", 2),
    ],
)
def test_a_node_walks_back_to_its_parts(name, arity, scheme):
    encoder = build(list_encoding_scheme=scheme)
    node = NODES[name]

    cell = untag(encoder, node, encoder.encode_form(node))

    assert len(encoder.list.to_list(cell)) == arity


@pytest.mark.parametrize("scheme", LIST_SCHEMES)
def test_the_parameters_of_a_lambda_are_marked_and_recoverable(scheme):
    encoder = build(list_encoding_scheme=scheme)
    node = NODES["lambda"]

    cell = untag(encoder, node, encoder.encode_form(node))
    parameters, _ = encoder.list.to_list(cell)
    names = encoder.vsa_type.from_array(
        parameters.data - encoder.symbols["__parameters"].data
    )

    assert parameters.sim(encoder.symbols["__parameters"]) > noise_threshold(DIM)
    assert len(encoder.list.to_list(names)) == 2


def test_the_operator_of_a_primitive_call_is_the_codebook_symbol():
    encoder = build()
    node = NODES["primitive_call"]

    cell = untag(encoder, node, encoder.encode_form(node))
    operator, *_ = encoder.list.to_list(cell)

    assert operator.data == pytest.approx(encoder.symbols["+"].data)


def test_a_boolean_is_the_symbol_of_its_constant():
    encoder = build()

    true = encoder.encode_form(syntax.Boolean(True))
    false = encoder.encode_form(syntax.Boolean(False))

    assert true.sim(encoder.symbols["#t"]) > noise_threshold(DIM)
    assert false.sim(encoder.symbols["#f"]) > noise_threshold(DIM)
    assert true.sim(encoder.symbols["#f"]) < noise_threshold(DIM)


def test_nil_and_the_integer_zero_are_told_apart_by_their_tags():
    encoder = build(integer_encoding_scheme="list")

    empty = encoder.encode_form(syntax.Nil())
    zero = encoder.encode_form(syntax.Integer(0))

    assert encoder.list.is_nil(untag(encoder, syntax.Nil(), empty))
    assert encoder.list.is_nil(untag(encoder, syntax.Integer(0), zero))
    assert empty.sim(encoder.symbols["__nil"]) > empty.sim(encoder.symbols["__integer"])
    assert zero.sim(encoder.symbols["__integer"]) > zero.sim(encoder.symbols["__nil"])


# ================= Integers =================


@pytest.mark.parametrize("scheme", INTEGER_SCHEMES)
def test_the_same_literal_encodes_to_the_same_vector(scheme):
    encoder = build(integer_encoding_scheme=scheme)

    assert encoder.encode_integer(3).data == pytest.approx(
        encoder.encode_integer(3).data
    )


@pytest.mark.parametrize("scheme", INTEGER_SCHEMES)
def test_different_literals_are_unrelated(scheme):
    encoder = build(integer_encoding_scheme=scheme)

    three = encoder.encode_integer(3)
    others = (encoder.encode_integer(value) for value in (0, 1, 2, 4, 5))

    assert all(three.sim(other) < noise_threshold(DIM) for other in others)


def test_zero_is_nil_under_the_list_scheme():
    encoder = build(integer_encoding_scheme="list")

    assert encoder.list.is_nil(encoder.encode_integer(0))


def test_a_successor_is_a_one_element_list_of_its_predecessor():
    encoder = build(integer_encoding_scheme="list")

    cell = encoder.encode_integer(3)
    for expected in (2, 1, 0):
        items = encoder.list.to_list(cell)
        assert len(items) == 1
        cell = items[0]
        assert cell.sim(encoder.encode_integer(expected)) > noise_threshold(DIM)

    assert encoder.list.is_nil(cell)


def test_the_list_scheme_rejects_a_negative_integer():
    encoder = build(integer_encoding_scheme="list")

    with pytest.raises(ValueError, match="cannot encode -1"):
        _ = encoder.encode_integer(-1)


def test_a_residue_integer_is_drawn_from_the_encoder_s_own_basis():
    encoder = build(integer_encoding_scheme="residue")

    expected = TRHC.number(7, DIM, encoder.integer_basis)

    assert encoder.encode_integer(7).data == pytest.approx(expected.data)


def test_a_residue_basis_is_only_drawn_when_it_is_used():
    assert build(integer_encoding_scheme="residue").integer_basis != []
    assert build(integer_encoding_scheme="list").integer_basis == []


def test_two_encoders_draw_different_residue_bases():
    one, other = (build(integer_encoding_scheme="residue") for _ in range(2))

    assert one.encode_integer(7).sim(other.encode_integer(7)) < 1.0


def test_residue_integers_are_carried_in_the_encoder_s_own_vsa():
    encoder = build(integer_encoding_scheme="residue")

    # The residue encoding is a property of the data, not of the wrapper: the
    # encoder stays the VSA it was built with.
    assert encoder.vsa_type is HRR
    assert type(encoder.encode_integer(7)) is HRR


@pytest.mark.parametrize("scheme", INTEGER_SCHEMES)
def test_an_integer_is_memorized_for_cleanup(scheme):
    encoder = build(integer_encoding_scheme=scheme)

    encoded = encoder.encode_integer(5)
    recalled = encoder.cleanup_memory.recall(encoded)

    assert recalled is not None
    assert recalled.data == pytest.approx(encoded.data)


# ================= Names =================


def test_a_keyword_encodes_to_its_pre_drawn_symbol():
    encoder = build()

    assert encoder.encode_name("car") is encoder.symbols["car"]


def test_an_unseen_identifier_is_drawn_once_and_kept():
    encoder = build()

    first = encoder.encode_name("spam")

    assert encoder.encode_name("spam") is first
    assert encoder.symbols["spam"] is first


# ================= Quoting =================


def quoted(encoder: Encoder[HRR], source: str) -> HRR:
    """The encoded datum of a parsed quotation, out of its cell."""
    (form,) = parser.parse(source).forms
    (datum,) = encoder.list.to_list(untag(encoder, form, encoder.encode_form(form)))
    return datum


def test_a_quoted_integer_is_encoded_as_its_literal():
    encoder = build()

    assert quoted(encoder, "'5").sim(encoder.encode_form(syntax.Integer(5))) > 0.99


def test_a_quoted_symbol_is_not_a_variable():
    encoder = build()
    datum = quoted(encoder, "'x")

    assert datum.sim(encoder.symbols["__symbol"]) > noise_threshold(DIM)
    assert datum.sim(encoder.symbols["__variable"]) < noise_threshold(DIM)


def test_the_empty_datum_is_encoded_as_nil():
    encoder = build()

    assert quoted(encoder, "'()").sim(encoder.encode_form(syntax.Nil())) > 0.99


def test_a_quoted_symbol_stores_a_plain_name():
    encoder = build()
    _ = encoder.encode_datum(syntax.Symbol("foo"))

    (key,) = (name for name in encoder.symbols if name == "foo")
    assert type(key) is str


def test_a_datum_of_the_wrong_type_is_refused():
    encoder = build()

    # A plain str is not a Symbol, so it is not a datum.
    with pytest.raises(AssertionError):
        _ = encoder.encode_datum("foo")  # pyright: ignore[reportArgumentType]


def test_an_unquote_is_encoded_as_code():
    encoder = build()
    unquoted = quoted(encoder, "`,(+ 1 2)")
    call = syntax.PrimitiveCall("+", (syntax.Integer(1), syntax.Integer(2)))

    assert unquoted.sim(encoder.symbols["__unquote"]) > noise_threshold(DIM)
    (expr,) = encoder.list.to_list(
        encoder.vsa_type.from_array(unquoted.data - encoder.symbols["__unquote"].data)
    )
    assert expr.sim(encoder.encode_form(call)) > noise_threshold(DIM)


# ================= End to end =================


@pytest.mark.parametrize("scheme", LIST_SCHEMES)
@pytest.mark.parametrize("integers", INTEGER_SCHEMES)
def test_a_whole_program_encodes(scheme, integers):
    encoder = build(list_encoding_scheme=scheme, integer_encoding_scheme=integers)
    source = """
    (define (f x) (if (eq? x 1) (+ x 2) nil))
    (begin (define a #t) (define b 2))
    (f 1)
    """

    encoded = encoder.encode(parser.parse(source))

    assert encoded.data.shape == (DIM,)
    assert encoded.sim(encoder.symbols["__program"]) > noise_threshold(DIM)


@pytest.mark.parametrize("scheme", LIST_SCHEMES)
def test_the_forms_of_a_program_walk_back(scheme):
    encoder = build(list_encoding_scheme=scheme)
    program = parser.parse("(define x 1) (define y 2) x")

    cell = untag(encoder, program, encoder.encode(program))

    assert len(encoder.list.to_list(cell)) == 3
