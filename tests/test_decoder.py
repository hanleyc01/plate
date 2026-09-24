import numpy as np
import pytest

from plate import parser, syntax
from plate.decoder import DecodeError, Decoder
from plate.encoder.encoder import Encoder
from plate.memory import VSAAssociative, VSACleanup
from plate.vsa import HRR, TRHC

DIM = 1024

LIST_SCHEMES = ["kanerva", "rfp"]
INTEGER_SCHEMES = ["list", "residue"]

# Every construct the encoder implements, one per line.
SOURCES = [
    "1",
    "#t",
    "#f",
    "nil",
    "x",
    "(define x 1)",
    "(define (f x) x)",
    "(if #t 1 2)",
    "(begin (define a 1) (define b 2))",
    "(begin (define w 1) (* w 2))",
    "(+ 1 2)",
    "(f 1 2)",
    "(lambda (x y z) (* x z))",
    "(car (cons 1 nil))",
    "(define (fact n) (if (eq? n 0) 1 (* n (fact (- n 1)))))",
]

# Quotations, which nest a datum two cells deeper than the form holding it.
QUOTATIONS = [
    "'x",
    "'nil",
    "'()",
    "''x",
    "'(1 #t foo)",
    "'(a (b c) ())",
    "`x",
    "`(1 ,(+ 1 2) x)",
    "`(a `(b ,c))",
    "`(a 'b ,(f 1))",
]


def build(**kwargs) -> tuple[Encoder[HRR], Decoder[HRR]]:
    """An encoder over HRR with fresh memories, and a decoder for it."""
    np.random.seed(0)
    encoder = Encoder(
        HRR,
        DIM,
        VSACleanup(HRR, DIM),
        VSAAssociative(HRR, DIM),
        **kwargs,
    )
    return encoder, Decoder(encoder)


# ================= Round trips =================


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("lists", LIST_SCHEMES)
def test_a_form_survives_the_round_trip(source, lists):
    encoder, decoder = build(list_encoding_scheme=lists)
    program = parser.parse(source)

    assert decoder.decode(encoder.encode(program)) == program


@pytest.mark.parametrize("source", QUOTATIONS)
@pytest.mark.parametrize(
    "lists",
    [
        "kanerva",
        # RFP loses some round trips at this dimension, and more the deeper a
        # list nests, which a quotation always does.
        pytest.param(
            "rfp",
            marks=pytest.mark.xfail(reason="RFP capacity at DIM", strict=False),
        ),
    ],
)
def test_a_quotation_survives_the_round_trip(source, lists):
    encoder, decoder = build(list_encoding_scheme=lists)
    program = parser.parse(source)

    assert decoder.decode(encoder.encode(program)) == program


def test_a_variable_named_after_a_quoted_symbol_keeps_a_plain_name():
    encoder, decoder = build()
    program = parser.parse("'foo foo")

    (_, variable) = decoder.decode(encoder.encode(program)).forms

    assert isinstance(variable, syntax.Variable)
    assert type(variable.name) is str


def test_a_nil_datum_that_is_not_the_empty_list_is_refused():
    encoder, decoder = build()
    # A symbol mistagged as nil, as a degraded encoding might read.
    mistagged = encoder.encode_name("x") + encoder.symbols["__nil"]

    with pytest.raises(DecodeError, match="not the empty list"):
        _ = decoder.decode_datum(mistagged)


@pytest.mark.parametrize("integers", INTEGER_SCHEMES)
@pytest.mark.parametrize("lists", LIST_SCHEMES)
def test_a_whole_program_survives_the_round_trip(lists, integers):
    encoder, decoder = build(
        list_encoding_scheme=lists, integer_encoding_scheme=integers
    )
    program = parser.parse("""
    (define (f x) (if (eq? x 1) (+ x 2) nil))
    (begin (define a #t) (define b 2))
    (f 1)
    """)

    assert decoder.decode(encoder.encode(program)) == program


@pytest.mark.parametrize(
    "node",
    [
        syntax.Integer(3),
        syntax.Boolean(True),
        syntax.Boolean(False),
        syntax.Nil(),
        syntax.Variable("x"),
        syntax.Define("x", syntax.Integer(1)),
        syntax.DefineBlock((syntax.Define("x", syntax.Nil()),)),
        syntax.Lambda(("x", "y"), syntax.Variable("x")),
        syntax.If(syntax.Boolean(True), syntax.Integer(1), syntax.Integer(2)),
        syntax.Sequence((syntax.Variable("x"), syntax.Variable("y"))),
        syntax.PrimitiveCall("+", (syntax.Variable("x"), syntax.Integer(1))),
        syntax.Application(syntax.Variable("f"), (syntax.Integer(1),)),
    ],
    ids=lambda node: type(node).__name__,
)
def test_each_node_class_survives_the_round_trip(node):
    encoder, decoder = build()

    assert decoder.decode_form(encoder.encode_form(node)) == node


def test_a_program_is_not_decoded_as_a_form():
    encoder, decoder = build()

    with pytest.raises(DecodeError, match="expected a program"):
        _ = decoder.decode(encoder.encode_form(syntax.Integer(1)))


# ================= Tags =================


def test_the_class_of_a_node_is_read_from_its_tag():
    encoder, decoder = build()

    assert decoder.node_class(encoder.encode_form(syntax.Nil())) is syntax.Nil


def test_an_unrelated_vector_carries_no_tag():
    _, decoder = build()

    with pytest.raises(DecodeError, match="no node tag matches"):
        _ = decoder.decode(HRR.new(DIM))


# ================= Integers =================


@pytest.mark.parametrize("value", [0, 1, 2, 7, 25])
@pytest.mark.parametrize("integers", INTEGER_SCHEMES)
def test_an_integer_survives_the_round_trip(value, integers):
    encoder, decoder = build(integer_encoding_scheme=integers)

    assert decoder.decode_integer(encoder.encode_integer(value)) == value


def test_a_computed_sum_decodes_although_it_was_never_encoded():
    encoder, decoder = build(integer_encoding_scheme="residue")

    total = encoder.vsa_type.from_array(
        TRHC.residue_add(encoder.encode_integer(3).data, encoder.encode_integer(4).data)
    )

    assert decoder.decode_integer(total) == 7


def test_a_computed_difference_decodes_although_it_was_never_encoded():
    encoder, decoder = build(integer_encoding_scheme="residue")

    difference = encoder.vsa_type.from_array(
        TRHC.residue_sub(encoder.encode_integer(9).data, encoder.encode_integer(4).data)
    )

    assert decoder.decode_integer(difference) == 5


def test_a_residue_the_encoder_never_drew_decodes():
    encoder, decoder = build(integer_encoding_scheme="residue")

    fresh = TRHC.number(11, DIM, encoder.integer_basis)

    assert decoder.decode_integer(encoder.vsa_type.from_array(fresh.data)) == 11
    assert 11 not in encoder.integers


def test_a_peano_integer_decodes_without_the_cache():
    encoder, decoder = build(integer_encoding_scheme="list")

    encoded = encoder.encode_integer(6)
    encoder.integers.clear()

    assert decoder.decode_integer(encoded) == 6


def test_an_unrelated_vector_is_not_a_residue():
    _, decoder = build(integer_encoding_scheme="residue")

    with pytest.raises(DecodeError, match="no residue matches"):
        _ = decoder.decode_integer(HRR.new(DIM))


# ================= Names =================


@pytest.mark.parametrize("name", ["car", "+", "#t"])
def test_a_name_the_codebook_was_built_with_decodes(name):
    encoder, decoder = build()

    assert decoder.decode_name(encoder.symbols[name]) == name


def test_an_identifier_drawn_while_encoding_decodes():
    encoder, decoder = build()

    # The index has to notice symbols the encoder drew after it was built.
    _ = decoder.decode_name(encoder.symbols["car"])
    drawn = encoder.encode_name("spam")

    assert decoder.decode_name(drawn) == "spam"


def test_a_tag_is_not_a_name():
    encoder, decoder = build()

    with pytest.raises(DecodeError, match="no name in the codebook"):
        _ = decoder.decode_name(encoder.symbols["__define"])


def test_an_unrelated_vector_is_not_a_name():
    _, decoder = build()

    with pytest.raises(DecodeError, match="no name in the codebook"):
        _ = decoder.decode_name(HRR.new(DIM))


# ================= Damaged encodings =================


def test_a_list_that_walks_back_short_is_an_error():
    encoder, decoder = build()

    too_few = encoder.encode_forms((syntax.Variable("x"),))

    with pytest.raises(DecodeError, match="expected 3 elements"):
        _ = decoder.decode_form(too_few + encoder.symbols["__if"])


def test_a_definition_where_an_expression_belongs_is_an_error():
    encoder, decoder = build()

    misplaced = encoder.encode_forms(
        (syntax.Define("x", syntax.Nil()), syntax.Integer(1), syntax.Integer(2))
    )

    with pytest.raises(DecodeError, match="expected an expression"):
        _ = decoder.decode_form(misplaced + encoder.symbols["__if"])


def test_an_expression_where_a_definition_belongs_is_an_error():
    encoder, decoder = build()

    misplaced = encoder.encode_forms((syntax.Integer(1),))

    with pytest.raises(DecodeError, match="expected a definition"):
        _ = decoder.decode_form(misplaced + encoder.symbols["__define_block"])


def test_a_nil_that_is_not_the_empty_list_is_an_error():
    encoder, decoder = build()

    wrong = encoder.encode_name("x") + encoder.symbols["__nil"]

    with pytest.raises(DecodeError, match="not the empty list"):
        _ = decoder.decode_form(wrong)
