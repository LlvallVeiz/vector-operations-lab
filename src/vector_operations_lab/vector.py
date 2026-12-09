"""A dense real vector implemented from scratch on a Python list.

No NumPy (or any third-party library) is used: every operation is an
explicit loop / comprehension over the backing list, so the arithmetic
that ML libraries hide stays visible.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Sequence


class Vector:
    """Immutable dense vector of floats, backed by a list."""

    __slots__ = ("_data",)

    def __init__(self, values: Iterable[float]) -> None:
        data = [float(v) for v in values]
        if not data:
            raise ValueError("a vector needs at least one component")
        if not all(math.isfinite(v) for v in data):
            raise ValueError("vector components must be finite numbers")
        self._data: list[float] = data

    # -- basics ---------------------------------------------------------
    @property
    def data(self) -> tuple[float, ...]:
        return tuple(self._data)

    @property
    def dim(self) -> int:
        return len(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __iter__(self) -> Iterator[float]:
        return iter(self._data)

    def __getitem__(self, index: int) -> float:
        return self._data[index]

    def __repr__(self) -> str:
        inner = ", ".join(f"{v:g}" for v in self._data)
        return f"Vector([{inner}])"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Vector) and self._data == other._data

    def __hash__(self) -> int:
        return hash(tuple(self._data))

    @classmethod
    def zeros(cls, dim: int) -> "Vector":
        if dim < 1:
            raise ValueError("dim must be >= 1")
        return cls([0.0] * dim)

    def _check(self, other: "Vector") -> None:
        if self.dim != other.dim:
            raise ValueError(
                f"dimension mismatch: {self.dim} vs {other.dim}"
            )

    # -- arithmetic -----------------------------------------------------
    def __add__(self, other: "Vector") -> "Vector":
        self._check(other)
        return Vector([a + b for a, b in zip(self, other)])

    def __sub__(self, other: "Vector") -> "Vector":
        self._check(other)
        return Vector([a - b for a, b in zip(self, other)])

    def __neg__(self) -> "Vector":
        return Vector([-a for a in self])

    def scale(self, scalar: float) -> "Vector":
        return Vector([scalar * a for a in self])

    def __mul__(self, scalar: float) -> "Vector":
        if not isinstance(scalar, (int, float)):
            return NotImplemented
        return self.scale(float(scalar))

    __rmul__ = __mul__

    def __truediv__(self, scalar: float) -> "Vector":
        if scalar == 0:
            raise ZeroDivisionError("cannot divide a vector by zero")
        return self.scale(1.0 / scalar)

    def hadamard(self, other: "Vector") -> "Vector":
        """Element-wise (Hadamard) product: (a1*b1, a2*b2, ...)."""
        self._check(other)
        return Vector([a * b for a, b in zip(self, other)])

    def dot(self, other: "Vector") -> float:
        """Dot (inner) product sum_i a_i b_i = ||a|| ||b|| cos(theta)."""
        self._check(other)
        total = 0.0
        for a, b in zip(self, other):
            total += a * b
        return total

    # -- norms ----------------------------------------------------------
    def norm_l1(self) -> float:
        return sum(abs(a) for a in self)

    def norm_l2(self) -> float:
        return math.sqrt(sum(a * a for a in self))

    def norm_linf(self) -> float:
        return max(abs(a) for a in self)

    def norm(self, p: float = 2.0) -> float:
        if p == 1:
            return self.norm_l1()
        if p == 2:
            return self.norm_l2()
        if math.isinf(p):
            return self.norm_linf()
        if p < 1:
            raise ValueError("p must be >= 1 for a norm")
        return sum(abs(a) ** p for a in self) ** (1.0 / p)

    def normalize(self) -> "Vector":
        """Unit vector in the same direction (L2 norm 1)."""
        n = self.norm_l2()
        if n == 0.0:
            raise ValueError("the zero vector has no direction to normalize")
        return self / n

    def is_zero(self, tol: float = 0.0) -> bool:
        return self.norm_l2() <= tol

    # -- geometry -------------------------------------------------------
    def cosine_similarity(self, other: "Vector") -> float:
        self._check(other)
        denom = self.norm_l2() * other.norm_l2()
        if denom == 0.0:
            raise ValueError("cosine similarity is undefined for a zero vector")
        # Clamp: floating point can push a parallel pair just past +/-1.
        return max(-1.0, min(1.0, self.dot(other) / denom))

    def angle_radians(self, other: "Vector") -> float:
        return math.acos(self.cosine_similarity(other))

    def angle_degrees(self, other: "Vector") -> float:
        return math.degrees(self.angle_radians(other))

    def euclidean_distance(self, other: "Vector") -> float:
        return (self - other).norm_l2()

    def manhattan_distance(self, other: "Vector") -> float:
        return (self - other).norm_l1()

    def project_onto(self, other: "Vector") -> "Vector":
        """Orthogonal projection of self onto the line spanned by other.

        proj = ((self . other) / (other . other)) * other
        """
        self._check(other)
        denom = other.dot(other)
        if denom == 0.0:
            raise ValueError("cannot project onto the zero vector")
        return other.scale(self.dot(other) / denom)

    def reject_from(self, other: "Vector") -> "Vector":
        """Component of self orthogonal to other: self - proj_other(self)."""
        return self - self.project_onto(other)

    def outer(self, other: "Vector") -> list[list[float]]:
        """Outer product: matrix M with M[i][j] = self[i] * other[j]."""
        return [[a * b for b in other] for a in self]


def linear_combination(
    vectors: Sequence[Vector], coefficients: Sequence[float]
) -> Vector:
    """Return sum_i c_i * v_i."""
    if not vectors:
        raise ValueError("need at least one vector")
    if len(vectors) != len(coefficients):
        raise ValueError("vectors and coefficients must have equal length")
    result = Vector.zeros(vectors[0].dim)
    for coeff, vec in zip(coefficients, vectors):
        result = result + vec.scale(coeff)
    return result
