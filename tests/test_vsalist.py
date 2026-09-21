import numpy as np
import pytest

from plate.encoder.vsalist import PERMUTATIONS, RFP, Kanerva, List
from plate.memory import VSACleanup, noise_threshold
from plate.vsa import HRR

DIM = 512

ENCODINGS = [Kanerva, RFP]


def build(cls, pointers: bool = True, **kwargs) -> List[HRR]:
    """A list of `cls` with fresh memories, addressing tails by pointer."""
    np.random.seed(0)
    return cls(HRR, DIM, VSACleanup(HRR, DIM), pointers=pointers, **kwargs)


def items(lists: List[HRR], count: int) -> list[HRR]:
    """`count` fresh vector-symbols, memorized so `car` can recover them."""
    return [lists.memorize(HRR.new(DIM)) for _ in range(count)]


# ================= Construction =================


@pytest.mark.parametrize("cls", ENCODINGS)
def test_nil_is_drawn_and_memorized(cls):
    lists = build(cls)

    assert lists.nil.data.shape == (DIM,)
    assert lists.cleanup.recall(lists.nil).data == pytest.approx(lists.nil.data)


@pytest.mark.parametrize("cls", ENCODINGS)
def test_a_given_nil_is_the_one_used(cls):
    np.random.seed(0)
    shared = HRR.new(DIM)
    one = cls(HRR, DIM, VSACleanup(HRR, DIM), nil_vector=shared)
    other = cls(HRR, DIM, VSACleanup(HRR, DIM), nil_vector=shared)

    assert one.nil.data == pytest.approx(shared.data)
    assert one.is_nil(other.nil)


@pytest.mark.parametrize("cls", ENCODINGS)
def test_lists_draw_their_own_nil_by_default(cls):
    np.random.seed(0)
    one = cls(HRR, DIM, VSACleanup(HRR, DIM))
    other = cls(HRR, DIM, VSACleanup(HRR, DIM))

    assert not one.is_nil(other.nil)


@pytest.mark.parametrize("cls", ENCODINGS)
def test_a_nil_of_the_wrong_dimension_is_rejected(cls):
    np.random.seed(0)

    with pytest.raises(ValueError, match="nil must have shape"):
        _ = cls(HRR, DIM, nil_vector=HRR.new(8))


@pytest.mark.parametrize("cls", ENCODINGS)
def test_a_non_positive_dimension_is_rejected(cls):
    with pytest.raises(ValueError, match="dim must be positive"):
        _ = cls(HRR, 0)


def test_an_unknown_permutation_is_rejected():
    with pytest.raises(ValueError, match="permutation must be one of"):
        _ = Kanerva(HRR, DIM, permutation="spiral")


# ================= cons, car and cdr =================


@pytest.mark.parametrize("cls", ENCODINGS)
@pytest.mark.parametrize("pointers", [False, True])
def test_car_takes_the_head_back_out(cls, pointers):
    lists = build(cls, pointers)
    (head,) = items(lists, 1)

    assert lists.car(lists.cons(head, lists.nil)).data == pytest.approx(head.data)


@pytest.mark.parametrize("cls", ENCODINGS)
@pytest.mark.parametrize("pointers", [False, True])
def test_cdr_of_a_one_element_list_is_nil(cls, pointers):
    lists = build(cls, pointers)
    (head,) = items(lists, 1)

    assert lists.is_nil(lists.cdr(lists.cons(head, lists.nil)))


@pytest.mark.parametrize("cls", ENCODINGS)
@pytest.mark.parametrize("permutation", PERMUTATIONS)
def test_both_permutations_round_trip(cls, permutation):
    kwargs = {"permutation": permutation} if cls is Kanerva else {}
    lists = build(cls, **kwargs)
    head, tail = items(lists, 2)
    cell = lists.cons(head, lists.cons(tail, lists.nil))

    assert lists.car(cell).data == pytest.approx(head.data)
    assert lists.car(lists.cdr(cell)).data == pytest.approx(tail.data)


@pytest.mark.parametrize("cls", ENCODINGS)
def test_is_nil_tells_the_empty_list_from_a_cell(cls):
    lists = build(cls)
    (head,) = items(lists, 1)

    assert lists.is_nil(lists.nil)
    assert not lists.is_nil(lists.cons(head, lists.nil))


@pytest.mark.parametrize("cls", ENCODINGS)
def test_a_raw_car_is_noisy_but_recognizable(cls):
    lists = build(cls)
    (head,) = items(lists, 1)
    raw = lists.car(lists.cons(head, lists.nil), clean=False)

    # Around 0.69 for Kanerva and 0.56 for RFP, against a floor of 0.18.
    assert HRR.similarity(raw.data, head.data) > 2 * noise_threshold(DIM)
    assert raw.data != pytest.approx(head.data)


@pytest.mark.parametrize("cls", ENCODINGS)
def test_cleaning_up_without_a_memory_is_an_error(cls):
    np.random.seed(0)
    lists = cls(HRR, DIM)
    cell = lists.cons(HRR.new(DIM), lists.nil)

    with pytest.raises(ValueError, match="needs a cleanup memory"):
        _ = lists.car(cell)

    assert lists.car(cell, clean=False) is not None


# ================= Round trips =================


@pytest.mark.parametrize("cls", ENCODINGS)
@pytest.mark.parametrize("depth", [1, 2, 3])
def test_a_short_list_round_trips_without_pointers(cls, depth):
    lists = build(cls, pointers=False)
    encoded = items(lists, depth)
    decoded = lists.to_list(lists.from_iterable(encoded))

    assert len(decoded) == depth
    assert all(d.data == pytest.approx(e.data) for d, e in zip(decoded, encoded))


@pytest.mark.parametrize("cls", ENCODINGS)
@pytest.mark.parametrize("depth", [8, 32])
def test_a_deep_list_round_trips_with_pointers(cls, depth):
    """Addressing each tail by pointer is what makes depth stop mattering."""
    lists = build(cls)
    encoded = items(lists, depth)
    decoded = lists.to_list(lists.from_iterable(encoded), limit=depth + 10)

    assert len(decoded) == depth
    assert all(d.data == pytest.approx(e.data) for d, e in zip(decoded, encoded))


@pytest.mark.parametrize("cls", ENCODINGS)
def test_an_empty_list_encodes_as_nil(cls):
    lists = build(cls)

    assert lists.is_nil(lists.from_iterable([]))
    assert lists.to_list(lists.nil) == []


@pytest.mark.parametrize("cls", ENCODINGS)
def test_walking_a_list_stops_rather_than_looping(cls):
    """A degraded tail can clean up to a cell already visited."""
    lists = build(cls, pointers=False)
    encoded = items(lists, 40)
    decoded = lists.to_list(lists.from_iterable(encoded), limit=1000)

    assert len(decoded) <= 40


# ================= Pointers =================


@pytest.mark.parametrize("cls", ENCODINGS)
def test_each_cons_allocates_one_pointer(cls):
    lists = build(cls)
    head, tail = items(lists, 2)

    before = len(lists.associative)
    _ = lists.cons(head, lists.cons(tail, lists.nil))

    assert len(lists.associative) == before + 2


@pytest.mark.parametrize("cls", ENCODINGS)
def test_cdr_dereferences_the_pointer_to_the_tail(cls):
    lists = build(cls)
    head, second = items(lists, 2)
    tail = lists.cons(second, lists.nil)

    assert lists.cdr(lists.cons(head, tail)).data == pytest.approx(tail.data)


@pytest.mark.parametrize("cls", ENCODINGS)
def test_pointers_keep_a_cell_from_growing_with_depth(cls):
    """A cell holding its tail outright grows; one holding a pointer does not."""
    with_pointers = build(cls)
    without = build(cls, pointers=False)

    deep = with_pointers.from_iterable(items(with_pointers, 8))
    grown = without.from_iterable(items(without, 8))
    shallow = with_pointers.cons(*items(with_pointers, 1), with_pointers.nil)

    assert np.linalg.norm(deep.data) == pytest.approx(
        np.linalg.norm(shallow.data), rel=0.3
    )
    assert np.linalg.norm(grown.data) > 2 * np.linalg.norm(deep.data)


@pytest.mark.parametrize("cls", ENCODINGS)
def test_a_deep_head_stays_recoverable_only_with_pointers(cls):
    with_pointers = build(cls)
    without = build(cls, pointers=False)

    encoded = items(with_pointers, 8)
    raw = with_pointers.car(with_pointers.from_iterable(encoded), clean=False)

    other = items(without, 8)
    faded = without.car(without.from_iterable(other), clean=False)

    assert HRR.similarity(raw.data, encoded[0].data) > 0.5
    assert HRR.similarity(faded.data, other[0].data) < HRR.similarity(
        raw.data, encoded[0].data
    )


# ================= Normalizing a Kanerva cell =================


def test_normalizing_holds_a_cell_at_unit_length():
    lists = build(Kanerva, pointers=False, normalize=True)
    cell = lists.from_iterable(items(lists, 8))

    assert np.linalg.norm(cell.data) == pytest.approx(1.0)


def test_normalizing_keeps_a_deep_head_recoverable():
    plain = build(Kanerva, pointers=False)
    scaled = build(Kanerva, pointers=False, normalize=True)

    faded = plain.car(plain.from_iterable(encoded := items(plain, 16)), clean=False)
    held = scaled.car(scaled.from_iterable(other := items(scaled, 16)), clean=False)

    assert HRR.similarity(held.data, other[0].data) > 0.5
    assert HRR.similarity(faded.data, encoded[0].data) < 0.5


# ================= The generated cell type =================


@pytest.mark.parametrize("cls", ENCODINGS)
def test_as_type_returns_the_same_class_each_time(cls):
    lists = build(cls)

    assert lists.as_type() is lists.as_type()


@pytest.mark.parametrize("cls", ENCODINGS)
def test_a_cell_is_a_vector_symbol_of_the_underlying_vsa(cls):
    lists = build(cls)
    cells = lists.as_type()
    (head,) = items(lists, 1)
    cell = cells.cons(head, cells.nil)

    assert isinstance(cell, HRR)
    assert isinstance(cell + cell, cells)
    assert cells.nil.is_nil()


@pytest.mark.parametrize("cls", ENCODINGS)
def test_a_cell_agrees_with_the_list_that_made_it(cls):
    lists = build(cls)
    cells = lists.as_type()
    (head,) = items(lists, 1)
    cell = cells.cons(head, cells.nil)

    assert cell.car().data == pytest.approx(head.data)
    assert lists.car(cell).data == pytest.approx(head.data)
    assert cell.cdr().is_nil()


@pytest.mark.parametrize("cls", ENCODINGS)
def test_a_cell_decodes_the_whole_list(cls):
    lists = build(cls)
    cells = lists.as_type()
    encoded = items(lists, 4)

    cell = cells.nil
    for item in reversed(encoded):
        cell = cells.cons(item, cell)

    decoded = cell.to_list()

    assert [type(d) for d in decoded] == [cells] * 4
    assert all(d.data == pytest.approx(e.data) for d, e in zip(decoded, encoded))
