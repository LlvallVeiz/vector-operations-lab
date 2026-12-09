"""Embedding similarity search over a small hand-made TOY dataset.

The vectors below were invented by hand for teaching: each dimension is
a labelled axis, so the geometry is inspectable. They are NOT learned
embeddings and must not be read as evidence about real language. Real
word vectors are learned from corpora (see docs/RESEARCH.md, Mikolov
et al. 2013); this module only shows the search arithmetic that is
applied to such vectors once they exist.
"""
from __future__ import annotations

from .vector import Vector

# Axes: [royalty, male(+)/female(-), animal, food]
TOY_AXES: tuple[str, ...] = ("royalty", "male(+)/female(-)", "animal", "food")

TOY_EMBEDDINGS: dict[str, Vector] = {
    "king": Vector([0.9, 0.8, 0.0, 0.0]),
    "queen": Vector([0.9, -0.8, 0.0, 0.0]),
    "man": Vector([0.0, 0.9, 0.0, 0.0]),
    "woman": Vector([0.0, -0.9, 0.0, 0.0]),
    "cat": Vector([0.0, 0.0, 0.9, 0.1]),
    "dog": Vector([0.0, 0.0, 0.85, 0.15]),
    "apple": Vector([0.0, 0.0, 0.05, 0.95]),
    "banana": Vector([0.0, 0.0, 0.1, 0.9]),
}


def nearest_neighbours(
    query: Vector,
    embeddings: dict[str, Vector],
    k: int = 3,
    exclude: str | None = None,
) -> list[tuple[str, float]]:
    """Exact brute-force top-k by cosine similarity, best first.

    Ties break alphabetically so results are deterministic.
    Complexity is O(N * d) per query -- fine for a toy, which is why
    production systems use approximate indexes (out of scope here).
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    scored = [
        (name, query.cosine_similarity(vec))
        for name, vec in embeddings.items()
        if name != exclude
    ]
    scored.sort(key=lambda item: (-item[1], item[0]))
    return scored[:k]


def similar_words(word: str, k: int = 3) -> list[tuple[str, float]]:
    if word not in TOY_EMBEDDINGS:
        known = ", ".join(sorted(TOY_EMBEDDINGS))
        raise KeyError(f"unknown toy word {word!r}; known words: {known}")
    return nearest_neighbours(
        TOY_EMBEDDINGS[word], TOY_EMBEDDINGS, k=k, exclude=word
    )


def analogy(a: str, b: str, c: str, k: int = 3) -> list[tuple[str, float]]:
    """Nearest neighbours of vec(a) - vec(b) + vec(c) in the toy space.

    The classic shape is king - man + woman -> queen. With hand-made
    axes this works by construction; with learned vectors it is an
    empirical regularity, not a guarantee.
    """
    for word in (a, b, c):
        if word not in TOY_EMBEDDINGS:
            raise KeyError(f"unknown toy word {word!r}")
    target = TOY_EMBEDDINGS[a] - TOY_EMBEDDINGS[b] + TOY_EMBEDDINGS[c]
    return nearest_neighbours(target, TOY_EMBEDDINGS, k=k, exclude=a)
