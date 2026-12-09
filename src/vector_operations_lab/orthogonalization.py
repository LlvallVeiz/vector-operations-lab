"""Gram-Schmidt orthogonalization, built only on Vector operations."""
from __future__ import annotations

from collections.abc import Sequence

from .vector import Vector


def gram_schmidt(
    vectors: Sequence[Vector], *, normalize: bool = True, tol: float = 1e-12
) -> list[Vector]:
    """Turn linearly independent vectors into an orthogonal set.

    Classical Gram-Schmidt: for each v, subtract its projections onto
    every vector already accepted, then (by default) normalize.

    Raises ValueError if a vector is (numerically) a linear combination
    of the previous ones -- the remainder collapses to ~zero, so there
    is no new direction to add.
    """
    if not vectors:
        raise ValueError("need at least one vector")
    basis: list[Vector] = []
    for vec in vectors:
        remainder = vec
        for accepted in basis:
            remainder = remainder - remainder.project_onto(accepted)
        if remainder.norm_l2() <= tol:
            raise ValueError(
                "vectors are linearly dependent: a remainder collapsed "
                "to zero during Gram-Schmidt"
            )
        basis.append(remainder.normalize() if normalize else remainder)
    return basis


def is_orthonormal(vectors: Sequence[Vector], tol: float = 1e-9) -> bool:
    """True when every vector is unit length and pairwise orthogonal."""
    for i, vec in enumerate(vectors):
        if abs(vec.norm_l2() - 1.0) > tol:
            return False
        for other in vectors[i + 1:]:
            if abs(vec.dot(other)) > tol:
                return False
    return True
