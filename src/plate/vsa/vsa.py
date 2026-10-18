"""Abstract base class for all VSAs."""

from abc import ABCMeta, abstractmethod
from typing import ClassVar, Self, override

import numpy as np
import numpy.typing as npt

__all__ = ["VSA"]


class VSA[T: np.generic](metaclass=ABCMeta):
    """Abstract base class of all VSA implementations.

    All VSAs must implement the following methods:
    """

    data: npt.NDArray[T]
    dtype: ClassVar[type[np.generic]]

    @staticmethod
    @abstractmethod
    def bind(x: npt.NDArray[T], y: npt.NDArray[T]) -> npt.NDArray[T]:
        """Vector symbolic binding."""
        ...

    @staticmethod
    @abstractmethod
    def bundle(x: npt.NDArray[T], y: npt.NDArray[T]) -> npt.NDArray[T]:
        """Vector symbolic bundling."""
        ...

    @staticmethod
    @abstractmethod
    def unbind(x: npt.NDArray[T], y: npt.NDArray[T]) -> npt.NDArray[T]:
        """Vector symbolic unbinding."""
        ...

    @staticmethod
    @abstractmethod
    def similarity(x: npt.NDArray[T], y: npt.NDArray[T]) -> float:
        """Vector symbolic similarity."""
        ...

    @classmethod
    @abstractmethod
    def new(cls, dim: int) -> Self:
        """Initialize a new vector."""
        ...

    @classmethod
    @abstractmethod
    def from_array(cls, array: npt.NDArray[T]) -> Self:
        """Create a VSA from an array."""
        ...

    @abstractmethod
    @override
    def __hash__(self) -> int: ...

    # The operations above are defined over raw arrays, so that an
    # implementation states its algebra once and nothing has to be wrapped to
    # apply it. These carry the same operations over vector-symbols, so that
    # code generic in the VSA can compose them without unwrapping. A subclass
    # may override them to widen what they accept, as `HRR` does for scalars.

    def __add__(self, rhs: Self) -> Self:
        """See `bundle`."""
        cls = type(self)
        return cls.from_array(cls.bundle(self.data, rhs.data))

    def __mul__(self, rhs: Self) -> Self:
        """See `bind`."""
        cls = type(self)
        return cls.from_array(cls.bind(self.data, rhs.data))

    def __truediv__(self, rhs: Self) -> Self:
        """See `unbind`."""
        cls = type(self)
        return cls.from_array(cls.unbind(self.data, rhs.data))

    def sim(self, other: Self) -> float:
        """See `similarity`."""
        return type(self).similarity(self.data, other.data)
