"""Vector operations from first principles (Python stdlib only)."""
from .orthogonalization import gram_schmidt, is_orthonormal
from .similarity import TOY_AXES, TOY_EMBEDDINGS, analogy, nearest_neighbours, similar_words
from .vector import Vector, linear_combination

__all__ = [
    "Vector",
    "linear_combination",
    "gram_schmidt",
    "is_orthonormal",
    "TOY_AXES",
    "TOY_EMBEDDINGS",
    "analogy",
    "nearest_neighbours",
    "similar_words",
]
__version__ = "0.1.0"
