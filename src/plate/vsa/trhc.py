"""Additive Time-domain Residue Hyperdimensional Computing"""

import math
from typing import ClassVar, Self, override

import numpy as np
import numpy.typing as npt

from .hrr import HRR, Scheme

__all__ = ["TRHC"]

type ArrayF64 = npt.NDArray[np.float64]

# Distinct residues are pseudo-orthogonal (similarity ~0) and equal ones match
# exactly (similarity 1), so halfway between leaves a wide margin either side.
ZERO_THRESHOLD = 0.5


class TRHC(HRR):
    """Time-domain Residue Hyperdimensional Computing.

    So-called, because it deals with RHC in the time-domain, as opposed to the frequency
    domain.
    """

    data: ArrayF64
    moduli: ClassVar[list[int]] = [3, 5, 7, 11]
    basis: ClassVar[list[ArrayF64]] = []

    @override
    @classmethod
    def new(cls, dim: int, scheme: Scheme = "unitary") -> Self:
        """Create a new vector-symbol.

        Args:
            dim (int): The dimensionality of the new vector-symbol.
            scheme (Scheme): Ignored. A Gaussian vector is not unitary, and so
                would leave the residue cycle as soon as it was bound to
                itself. The argument is kept only to match `HRR.new`.

        Returns:
            A new unitary TRHC vector-symbol.
        """
        return cls.unitary(dim)

    @staticmethod
    def generate_base_vector(
        rng: np.random.Generator, modulus: int, dim: int
    ) -> ArrayF64:
        """Generates an RHC base vector in the time domain.

        Args:
        -   rng (np.random.Generator): The random number generator.
        -   modulus (int): The modulus of the base vector.
        -   dim (int): The dimension of the base vector.

        Returns:
            An TRHC base vector in the time domain.
        """

        # Only the non-negative frequencies are drawn; `irfft` mirrors them
        # into the conjugate-symmetric half, which keeps the result real.
        k_choices = np.zeros(dim // 2 + 1, dtype=int)
        k_choices[0] = 0
        k_choices[1:] = rng.choice(modulus, dim // 2)

        if dim % 2 == 0:
            # The Nyquist bin is its own conjugate, so its phase must be 0 or
            # pi. Odd moduli admit no phase of pi, leaving 0 as the only choice.
            k_choices[-1] = 0

        phases = 2 * np.pi * k_choices / modulus
        return np.fft.irfft(np.exp(1j * phases), n=dim)

    @classmethod
    def generate_basis(cls, dim: int) -> None:
        """Generate a fresh basis, one base vector per modulus.

        Args:
        -   dim (int): The dimension of the base vectors.
        """
        rng = np.random.default_rng()
        cls.basis = [cls.generate_base_vector(rng, mod, dim) for mod in cls.moduli]

    @staticmethod
    def _bind_power(vec: ArrayF64, num: int) -> ArrayF64:
        """Raise a base vector to an integer binding power.

        Equivalent to binding `vec` with itself `num` times, but evaluated in the
        frequency domain so the result stays unitary for any `num`. A power of 0
        gives the binding identity.

        Args:
        -   vec (ArrayF64): The base vector.
        -   num (int): The binding power.

        Returns:
            The base vector raised to the given binding power.
        """
        return np.fft.ifft(np.fft.fft(vec) ** num).real

    @classmethod
    def number(
        cls,
        num: int,
        dim: int,
        alternative_basis: list[ArrayF64] | None = None,
    ) -> Self:
        """Create an TRHC vector from a number.

        Args:
        -   num (int): The number to convert.
        -   dim (int): The dimension of the vector.
        -   alternative_basis (list[ArrayF64] | None): An optional alternative basis to use.

        Returns:
            An TRHC vector representing the number.

        Raises:
        -   ValueError: If `alternative_basis` is provided and is empty.
        -   ValueError: If the basis dimension does not match the dimension of the vector.
        """

        if not cls.basis:
            cls.generate_basis(dim)

        basis = cls.basis

        if alternative_basis is not None and len(alternative_basis) == 0:
            raise ValueError("alternative_basis must not be empty")
        elif alternative_basis is not None and isinstance(
            alternative_basis[0], np.ndarray
        ):
            basis = alternative_basis

        if basis[0].shape[0] != dim:
            raise ValueError("basis dimension must match dim")

        rhc_num = cls._bind_power(basis[0], num)
        for i in range(1, len(basis)):
            rhc_num = cls.bind(rhc_num, cls._bind_power(basis[i], num))

        return cls(rhc_num)

    @classmethod
    def residue_add(cls, x: ArrayF64, y: ArrayF64) -> ArrayF64:
        """Perform TRHC arithmetical addition.

        Args:
        -   x (ArrayF64): The first vector.
        -   y (ArrayF64): The second vector.

        Returns:
            The result of the addition.
        """
        return cls.bind(x, y)

    @classmethod
    def residue_sub(cls, x: ArrayF64, y: ArrayF64) -> ArrayF64:
        """Perform TRHC arithmetical subtraction.

        Args:
        -   x (ArrayF64): The first vector.
        -   y (ArrayF64): The second vector.

        Returns:
            The result of the subtraction.
        """
        return cls.unbind(x, y)

    @staticmethod
    def _zero(dim: int) -> ArrayF64:
        """The TRHC encoding of zero.

        Zero raises every base vector to the power 0, so whatever the basis it
        is the binding identity: a delta at index 0.

        Args:
        -   dim (int): The dimension of the vector.

        Returns:
            Zero, in any basis of dimension `dim`.
        """
        zero = np.zeros(dim)
        zero[0] = 1.0
        return zero

    @staticmethod
    def _is_zero(x: ArrayF64) -> bool:
        """Test whether a TRHC vector encodes zero.

        Zero is a unit delta at index 0, so the cosine similarity of `x` to it
        is just `x[0]` over the norm of `x`.

        Args:
        -   x (ArrayF64): The vector to test.

        Returns:
            Whether `x` is similar enough to zero to count as it.
        """
        norm = float(np.linalg.norm(x))
        return norm > 0.0 and x[0] / norm > ZERO_THRESHOLD

    @staticmethod
    def _unitary(x: ArrayF64) -> ArrayF64:
        """Project a vector onto the unitary vectors, keeping its phases.

        Binding a vector with itself raises its magnitude spectrum to that
        power, so a vector that is only nearly unitary grows or shrinks
        without bound under repeated binding. Its phases carry the number, so
        setting every magnitude back to 1 loses nothing that was encoded.

        Args:
        -   x (ArrayF64): The vector to project.

        Returns:
            The unitary vector with the phases of `x`.
        """
        spectrum = np.fft.fft(x)
        magnitude = np.abs(spectrum)
        magnitude[magnitude == 0.0] = 1.0
        return np.fft.ifft(spectrum / magnitude).real

    @classmethod
    def residue_mul(
        cls,
        x: ArrayF64,
        y: ArrayF64,
        alternative_basis: list[ArrayF64] | None = None,
    ) -> ArrayF64:
        """Perform TRHC arithmetical multiplication by iterated addition.

        `y` is counted down to zero, adding `x` to the product once per step.
        Every residue reaches zero by stepping down, so this ends within one
        period of the moduli, and the product is exact modulo that period.

        `x` is bound into the product `y` times, so it is first made unitary,
        which stops any error in its magnitudes from compounding. An error in
        its phases still grows with `y`, so a noisy `x` gives a product that
        degrades the larger `y` is.

        Args:
        -   x (ArrayF64): The first vector.
        -   y (ArrayF64): The second vector.
        -   alternative_basis (list[ArrayF64] | None): The basis `x` and `y` were
            encoded with, if not the shared one. Needed to count by one.

        Returns:
            The result of the multiplication.
        """
        one = cls.number(1, x.size, alternative_basis).data
        x = cls._unitary(x)
        product = cls._zero(x.size)
        for _ in range(math.prod(cls.moduli)):
            if cls._is_zero(y):
                break
            product = cls.residue_add(product, x)
            y = cls.residue_sub(y, one)
        return product

    @classmethod
    def _floor_div(cls, x: ArrayF64, y: ArrayF64, one: ArrayF64) -> ArrayF64:
        """Floor-divide by counting `x` down one unit at a time.

        Residues have no ordering, so subtracting `y` whole cannot tell when
        it has gone past zero. Instead a countdown from `y` runs alongside `x`,
        and each time it empties the quotient goes up by one. A partial final
        chunk is dropped, which is what makes this a floor.

        Args:
        -   x (ArrayF64): The dividend.
        -   y (ArrayF64): The divisor, which must not be zero.
        -   one (ArrayF64): One, in the basis `x` and `y` were encoded with.

        Returns:
            The floor of `x` divided by `y`.
        """
        quotient = cls._zero(x.size)
        countdown = y
        for _ in range(math.prod(cls.moduli)):
            if cls._is_zero(x):
                break
            x = cls.residue_sub(x, one)
            countdown = cls.residue_sub(countdown, one)
            if cls._is_zero(countdown):
                quotient = cls.residue_add(quotient, one)
                countdown = y
        return quotient

    @classmethod
    def residue_div(
        cls,
        x: ArrayF64,
        y: ArrayF64,
        alternative_basis: list[ArrayF64] | None = None,
    ) -> ArrayF64 | None:
        """Perform approximate TRHC arithmetical division by iterated subtraction.

        The quotient is rounded to the nearest whole number, with halves
        rounded up, by floor-dividing `x + y // 2` by `y`. The operands are
        read as non-negative integers below the period of the moduli, so a
        "negative" residue counts as a large number, and the answer is only
        meaningful while `x + y / 2` stays below the period.

        Args:
        -   x (ArrayF64): The dividend.
        -   y (ArrayF64): The divisor.
        -   alternative_basis (list[ArrayF64] | None): The basis `x` and `y` were
            encoded with, if not the shared one. Needed to count by one.

        Returns:
            The rounded quotient, or `None` if `y` is zero.
        """
        if cls._is_zero(y):
            return None

        one = cls.number(1, x.size, alternative_basis).data
        two = cls.residue_add(one, one)
        half = cls._floor_div(y, two, one)
        return cls._floor_div(cls.residue_add(x, half), y, one)
