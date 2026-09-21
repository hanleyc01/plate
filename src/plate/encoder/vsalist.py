"""VSA Lists, see [hanleyc01.github.io/kanervalist](https://hanleyc01.github.io/kanervalist)"""

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import InitVar, dataclass, field
from typing import Any, ClassVar, Literal, Self, cast, override

import numpy as np
import numpy.typing as npt

from ..memory import VSAAssociative, VSACleanup, noise_threshold
from ..vsa import VSA

__all__ = ["RFP", "Cell", "Kanerva", "List", "Permutation"]

type Permutation = Literal["random", "roll"]
PERMUTATIONS: tuple[Permutation, ...] = ("random", "roll")
"""How the Kanerva permutations are drawn. A random permutation decorrelates a
vector from its image most thoroughly; a cyclic shift is cheaper and needs no
stored indices.
"""


@dataclass(eq=False)
class List[V: VSA[Any]](ABC):
    """A list encoding over an arbitrary VSA.

    List cells are ordinary vector-symbols of `vsa`; this class holds the
    algebra over them, along with the `nil` vector and the cleanup memory that
    recovers an exact vector-symbol from a noisy one.

    Args:
        vsa (type[VSA]): The VSA class the list is encoded in.
        dim (int): The dimensionality of the vector-symbols.
        cleanup (VSACleanup | None): Defaults to `None`, the memory `car` and
            `cdr` clean up through. Without one they can only return their
            raw, noisy result.
        associative (VSAAssociative | None): Defaults to `None`, meaning one is
            built when `pointers` is set. A cell then holds a freshly
            allocated pointer to its tail rather than the tail itself, and
            `cdr` dereferences it.
        pointers (bool): Defaults to `True`. Every tail slot then holds one
            unit-length vector drawn at random, so cells neither grow with
            depth nor come to resemble one another, which is what otherwise
            limits how deep a list can be walked. Turn it off to encode a cell
            around its tail directly, as the encodings are defined.
        nil_vector (VSA | None): Defaults to `None`, meaning a fresh vector is
            drawn. Pass one so that several lists agree on the same `nil`.
    """

    vsa: type[V]
    dim: int
    cleanup: VSACleanup[V] | None = field(default=None)
    associative: VSAAssociative[V] | None = field(default=None)
    pointers: bool = field(default=True)
    nil_vector: InitVar[V | None] = None
    nil: V = field(init=False)
    _cell_type: type[Any] | None = field(init=False, repr=False, default=None)

    def __post_init__(self, nil_vector: V | None) -> None:
        if self.dim <= 0:
            raise ValueError(f"dim must be positive, got {self.dim}")

        if not self.pointers and self.associative is not None:
            raise ValueError("an associative memory is of no use without pointers")

        if self.pointers and self.associative is None:
            self.associative = VSAAssociative(self.vsa, self.dim)

        if nil_vector is None:
            self.nil = self.vsa.new(self.dim)
        elif nil_vector.data.shape != (self.dim,):
            raise ValueError(
                f"nil must have shape ({self.dim},), got {nil_vector.data.shape}"
            )
        else:
            self.nil = nil_vector

        _ = self.memorize(self.nil)

    @abstractmethod
    def cons(self, head: V, tail: V) -> V:
        """Construct a cell holding `head` and `tail`."""
        ...

    @abstractmethod
    def car(self, cell: V, clean: bool = True) -> V | None:
        """Take the head of a cell."""
        ...

    @abstractmethod
    def cdr(self, cell: V, clean: bool = True) -> V | None:
        """Take the tail of a cell."""
        ...

    def memorize(self, x: V) -> V:
        """Store a vector-symbol so that `car` and `cdr` can recover it."""
        if self.cleanup is not None:
            _ = self.cleanup.memorize(x)
        return x

    def _cell(self, data: npt.NDArray[Any]) -> V:
        """Finish a constructed cell."""
        return self.memorize(self.vsa.from_array(data))

    def _ref(self, tail: V) -> V:
        """What a cell should hold in its tail slot.

        With an associative memory, that is a pointer freshly allocated to the
        tail, so that the slot holds one unit-length random vector however
        deep the list runs. Without one, it is the tail itself.
        """
        if self.associative is None:
            return tail

        return self.associative.alloc(tail)

    def _deref(self, raw: V, clean: bool) -> V | None:
        """Resolve what came out of a tail slot.

        With an associative memory, `raw` is a noisy pointer, and the tail is
        whatever that pointer was allocated to. Pointers are drawn at random
        and so stay far apart, which is what makes this work where cleaning
        up against the cells themselves would not.
        """
        if not clean:
            return raw

        if self.associative is None:
            return self._clean(raw, clean)

        return self.associative.deref(raw)

    def _clean(self, x: V, clean: bool) -> V | None:
        """Clean `x` up, or hand it back raw.

        Args:
            x (VSA): The raw result of a `car` or a `cdr`.
            clean (bool): Whether to resolve it against the cleanup memory.

        Returns:
            The stored vector-symbol nearest `x`, `x` itself when `clean` is
            `False`, or `None` when nothing stored is nearer to `x` than
            chance would allow. That last case is what stops a walk down a
            list once the encoding has degraded past recovery.

        Raises:
        -   ValueError: If `clean` is asked for without a cleanup memory.
        """
        if not clean:
            return x

        if self.cleanup is None:
            raise ValueError(
                "cleaning up needs a cleanup memory; pass one to the list, or"
                " call with clean=False"
            )

        found = self.cleanup.nearest(x)

        if found is None:
            return None

        recalled, activation = found

        return recalled if activation > noise_threshold(self.dim) else None

    def is_nil(self, cell: V) -> bool:
        """Whether `cell` is the empty list.

        Args:
            cell (VSA): The vector-symbol to test.

        Returns:
            `True` if `cell` is more similar to `nil` than chance allows.
        """
        similarity = self.vsa.similarity(cell.data, self.nil.data)
        return similarity > noise_threshold(self.dim)

    def from_iterable(self, items: Iterable[V]) -> V:
        """Encode a sequence of vector-symbols as a list, right to left.

        Each item is memorized on the way, so that `car` can recover it.

        Args:
            items (Iterable[VSA]): The elements of the list.

        Returns:
            The vector-symbol of the whole list, or `nil` when empty.
        """
        cell = self.nil
        for item in reversed(list(items)):
            cell = self.cons(self.memorize(item), cell)
        return cell

    def to_list(self, cell: V, limit: int = 100) -> list[V]:
        """Decode a list back into its elements.

        Args:
            cell (VSA): The vector-symbol of the list.
            limit (int): Defaults to `100`, how many cells to walk before
                giving up, so that a corrupted tail cannot loop forever.

        Returns:
            The elements recovered, stopping at `nil`, at a cell whose head or
            tail no longer resolves, or at one already seen. A degraded tail
            can clean up to a cell visited earlier, which would otherwise walk
            in a circle until `limit`.
        """
        items: list[V] = []
        seen: set[bytes] = set()

        for _ in range(limit):
            if self.is_nil(cell):
                break

            key = cell.data.tobytes()
            if key in seen:
                break
            seen.add(key)

            head, tail = self.car(cell), self.cdr(cell)
            if head is None or tail is None:
                break

            items.append(head)
            cell = tail

        return items

    def as_type(self) -> type[Cell[V]]:
        """A subclass of `vsa` whose instances carry this list's operations.

        The generated class holds no state of its own beyond a reference to
        this list, so both views share one `nil` and one cleanup memory. The
        class is built once and cached, so `isinstance` stays stable.

        Returns:
            A class that is both a `Cell` and a vector-symbol of `vsa`.
        """
        if self._cell_type is None:
            name = f"{type(self).__name__}{self.vsa.__name__}Cell"
            namespace = {"lists": self, "nil": None}
            cell_type: type[Any] = type(name, (Cell, self.vsa), namespace)
            # `nil` must itself be an instance of the generated class, which
            # cannot exist before the class does.
            cell_type.nil = cell_type(self.nil.data)
            self._cell_type = cell_type

        return cast(type[Cell[V]], self._cell_type)


@dataclass(eq=False)
class Kanerva[V: VSA[Any]](List[V]):
    """Kanerva's list encoding, built from permutation and bundling.

    A cell bundles the head and the tail under two different permutations,

        cons(a, l) = P_left(a) + P_right(l),

    so that undoing one permutation leaves that component plus the other one,
    still permuted and so unrelated to anything stored,

        car(t) = P_left^-1(t) = a + P_left^-1 P_right(l).

    Binding is never used, so nothing is lost to an approximate inverse; what
    limits the recoverable depth is the crosstalk of the bundle.

    Args:
        permutation (Permutation): Defaults to `"random"`. See `PERMUTATIONS`.
        normalize (bool): Defaults to `False`, which is the encoding as
            defined. A cell is then longer than its parts, so a deep list
            drowns its own head; rescaling every cell to unit length holds a
            head recoverable at any depth. `List.pointers` addresses the same
            problem without altering the encoding, and is the better default.
    """

    permutation: Permutation = field(default="random")
    normalize: bool = field(default=False)
    _left: npt.NDArray[np.intp] = field(init=False, repr=False)
    _right: npt.NDArray[np.intp] = field(init=False, repr=False)

    @override
    def __post_init__(self, nil_vector: V | None) -> None:
        if self.permutation not in PERMUTATIONS:
            raise ValueError(
                f"permutation must be one of {PERMUTATIONS}, got {self.permutation!r}"
            )

        super().__post_init__(nil_vector)

        if self.permutation == "random":
            self._left = np.random.permutation(self.dim)
            self._right = np.random.permutation(self.dim)
        else:
            indices = np.arange(self.dim)
            self._left = np.roll(indices, -1)
            self._right = np.roll(indices, 1)

    @override
    def _cell(self, data: npt.NDArray[Any]) -> V:
        """Finish a constructed cell, rescaling it first if asked."""
        norm = float(np.linalg.norm(data))

        if self.normalize and norm != 0.0:
            data = data / norm

        return super()._cell(data)

    def _permute(self, x: V, indices: npt.NDArray[np.intp]) -> V:
        """Apply a permutation to a vector-symbol."""
        return self.vsa.from_array(x.data[indices])

    def _unpermute(self, x: V, indices: npt.NDArray[np.intp]) -> V:
        """Undo a permutation. Sorting the indices inverts them."""
        return self.vsa.from_array(x.data[np.argsort(indices)])

    @override
    def cons(self, head: V, tail: V) -> V:
        """Construct a cell as the bundle of the permuted head and tail.

        Args:
            head (VSA): The head of the cell.
            tail (VSA): The tail of the cell.

        Returns:
            The vector-symbol of the cell, memorized on the way out.
        """
        left = self._permute(head, self._left)
        right = self._permute(self._ref(tail), self._right)

        return self._cell(self.vsa.bundle(left.data, right.data))

    @override
    def car(self, cell: V, clean: bool = True) -> V | None:
        """Take the head of a cell by undoing the head's permutation."""
        return self._clean(self._unpermute(cell, self._left), clean)

    @override
    def cdr(self, cell: V, clean: bool = True) -> V | None:
        """Take the tail of a cell by undoing the tail's permutation."""
        return self._deref(self._unpermute(cell, self._right), clean)


@dataclass(eq=False)
class RFP[V: VSA[Any]](List[V]):
    """The role-filler pair list encoding, built from one binding.

    Each component is marked with a role vector and the two sums are bound,

        cons(a, l) = (a + left) * (l + right),

    so that unbinding by one role leaves the other component and its own role,
    because a role unbound by itself is the identity of binding,

        car(t) = (t / right) - left = a + noise.

    That identity holds exactly only for a unitary role vector, which
    `HRR.new` draws by default.
    """

    _left: V = field(init=False, repr=False)
    _right: V = field(init=False, repr=False)

    @override
    def __post_init__(self, nil_vector: V | None) -> None:
        super().__post_init__(nil_vector)

        self._left = self.vsa.new(self.dim)
        self._right = self.vsa.new(self.dim)

    @override
    def cons(self, head: V, tail: V) -> V:
        """Construct a cell by binding the role-marked head and tail.

        Args:
            head (VSA): The head of the cell.
            tail (VSA): The tail of the cell.

        Returns:
            The vector-symbol of the cell, memorized on the way out.
        """
        left = self.vsa.bundle(head.data, self._left.data)
        right = self.vsa.bundle(self._ref(tail).data, self._right.data)

        return self._cell(self.vsa.bind(left, right))

    def _unbind(self, cell: V, role: V, marker: V) -> V:
        """Unbind a cell by one role, then take off the other's marker."""
        unbound = self.vsa.unbind(cell.data, role.data)
        return self.vsa.from_array(unbound - marker.data)

    @override
    def car(self, cell: V, clean: bool = True) -> V | None:
        """Take the head of a cell by unbinding the tail's role."""
        return self._clean(self._unbind(cell, self._right, self._left), clean)

    @override
    def cdr(self, cell: V, clean: bool = True) -> V | None:
        """Take the tail of a cell by unbinding the head's role."""
        return self._deref(self._unbind(cell, self._left, self._right), clean)


class Cell[V: VSA[Any]](ABC):
    """A vector-symbol that carries its list's operations.

    Instances of a class generated by `List.as_type` are both cells and
    vector-symbols of the underlying VSA. The operations delegate to the list
    that generated the class, so the two views share all of their state.
    """

    lists: ClassVar[Any]
    """The `List` this class was generated from. Typed loosely because a
    `ClassVar` may not name a type variable.
    """

    nil: ClassVar[Any]
    """This list's `nil`, as a cell."""

    data: npt.NDArray[Any]

    @classmethod
    def cons(cls, head: VSA[Any], tail: VSA[Any]) -> Self:
        """Construct a cell holding `head` and `tail`."""
        return cls(cls.lists.cons(head, tail).data)  # pyright: ignore[reportCallIssue]

    def car(self, clean: bool = True) -> Self | None:
        """Take the head of this cell."""
        return self._wrap(self.lists.car(self, clean))

    def cdr(self, clean: bool = True) -> Self | None:
        """Take the tail of this cell."""
        return self._wrap(self.lists.cdr(self, clean))

    def is_nil(self) -> bool:
        """Whether this cell is the empty list."""
        return cast(bool, self.lists.is_nil(self))

    def to_list(self, limit: int = 100) -> list[Self]:
        """Decode this cell back into its elements, as cells."""
        return [
            wrapped
            for item in self.lists.to_list(self, limit)
            if (wrapped := self._wrap(item)) is not None
        ]

    def _wrap(self, result: VSA[Any] | None) -> Self | None:
        """Rewrap a result of the underlying list as a cell."""
        return None if result is None else type(self)(result.data)  # pyright: ignore[reportCallIssue]
