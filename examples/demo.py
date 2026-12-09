"""Runnable demo. From the repo root:

    PYTHONPATH=src python3 examples/demo.py
"""
from vector_operations_lab import (
    Vector,
    analogy,
    gram_schmidt,
    is_orthonormal,
    similar_words,
)


def fmt(vec: Vector) -> str:
    return "[" + ", ".join(f"{v:.6g}" for v in vec) + "]"


def main() -> None:
    a, b = Vector([3, 4]), Vector([1, 2])
    print(f"a = {fmt(a)}, b = {fmt(b)}")
    print(f"a + b = {fmt(a + b)}")
    print(f"a . b = {a.dot(b):.6g}")
    print(f"||a||_1 = {a.norm_l1():.6g}, ||a||_2 = {a.norm_l2():.6g}, "
          f"||a||_inf = {a.norm_linf():.6g}")
    print(f"cosine(a, b) = {a.cosine_similarity(b):.6f}")
    print(f"angle(a, b) = {a.angle_degrees(b):.6f} degrees")

    v, onto = Vector([3, 1]), Vector([1, 1])
    print(f"project {fmt(v)} onto {fmt(onto)} = {fmt(v.project_onto(onto))}")
    print(f"rejection = {fmt(v.reject_from(onto))}")

    print("nearest toy neighbours of 'cat' (hand-made toy vectors):")
    for name, score in similar_words("cat", k=3):
        print(f"  {name}: {score:.6f}")
    print("king - man + woman nearest neighbours (toy):")
    for name, score in analogy("king", "man", "woman", k=3):
        print(f"  {name}: {score:.6f}")

    basis = gram_schmidt([Vector([1, 1]), Vector([1, 0])])
    for i, vec in enumerate(basis, start=1):
        print(f"gram-schmidt q{i} = {fmt(vec)}")
    print(f"orthonormal: {is_orthonormal(basis)}")


if __name__ == "__main__":
    main()
