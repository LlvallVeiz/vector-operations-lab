"""Command line interface. Vectors are comma-separated, e.g. 3,4."""
from __future__ import annotations

import argparse
import sys

from .orthogonalization import gram_schmidt, is_orthonormal
from .similarity import TOY_AXES, TOY_EMBEDDINGS, analogy, similar_words
from .vector import Vector


def parse_vector(text: str) -> Vector:
    try:
        return Vector([float(part) for part in text.split(",") if part.strip()])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"invalid vector {text!r}; use comma-separated numbers like 3,4"
        ) from exc


def fmt(vec: Vector) -> str:
    return "[" + ", ".join(f"{v:.6g}" for v in vec) + "]"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vector-operations-lab",
        description="Vector operations from first principles (stdlib only).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for name, help_text in [
        ("dot", "dot product of two vectors"),
        ("cosine", "cosine similarity and angle between two vectors"),
        ("project", "project the first vector onto the second"),
    ]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("a", type=parse_vector)
        p.add_argument("b", type=parse_vector)

    p = sub.add_parser("norm", help="L1, L2 and L-infinity norms")
    p.add_argument("a", type=parse_vector)

    p = sub.add_parser("similar", help="nearest toy-embedding neighbours")
    p.add_argument("word", choices=sorted(TOY_EMBEDDINGS))
    p.add_argument("-k", type=int, default=3)

    p = sub.add_parser("analogy", help="a - b + c nearest neighbours (toy)")
    p.add_argument("a", choices=sorted(TOY_EMBEDDINGS))
    p.add_argument("b", choices=sorted(TOY_EMBEDDINGS))
    p.add_argument("c", choices=sorted(TOY_EMBEDDINGS))
    p.add_argument("-k", type=int, default=3)

    p = sub.add_parser("gram-schmidt", help="orthonormalize given vectors")
    p.add_argument("vectors", nargs="+", type=parse_vector)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "dot":
            print(f"{fmt(args.a)} . {fmt(args.b)} = {args.a.dot(args.b):.6g}")
        elif args.command == "cosine":
            print(f"cosine similarity = {args.a.cosine_similarity(args.b):.6f}")
            print(f"angle = {args.a.angle_degrees(args.b):.6f} degrees")
            print(f"euclidean distance = {args.a.euclidean_distance(args.b):.6f}")
            print(f"manhattan distance = {args.a.manhattan_distance(args.b):.6f}")
        elif args.command == "norm":
            print(f"L1 norm = {args.a.norm_l1():.6g}")
            print(f"L2 norm = {args.a.norm_l2():.6g}")
            print(f"Linf norm = {args.a.norm_linf():.6g}")
            print(f"normalized = {fmt(args.a.normalize())}")
        elif args.command == "project":
            proj = args.a.project_onto(args.b)
            rej = args.a.reject_from(args.b)
            print(f"projection of {fmt(args.a)} onto {fmt(args.b)} = {fmt(proj)}")
            print(f"rejection (orthogonal remainder) = {fmt(rej)}")
            print(f"rejection . {fmt(args.b)} = {rej.dot(args.b):.6g}")
        elif args.command == "similar":
            print(f"toy axes: {', '.join(TOY_AXES)}")
            print(f"nearest neighbours of {args.word!r} by cosine:")
            for name, score in similar_words(args.word, k=args.k):
                print(f"  {name}: {score:.6f}")
        elif args.command == "analogy":
            print(f"{args.a} - {args.b} + {args.c} nearest neighbours (toy):")
            for name, score in analogy(args.a, args.b, args.c, k=args.k):
                print(f"  {name}: {score:.6f}")
        elif args.command == "gram-schmidt":
            basis = gram_schmidt(args.vectors)
            for i, vec in enumerate(basis, start=1):
                print(f"q{i} = {fmt(vec)}")
            print(f"orthonormal: {is_orthonormal(basis)}")
    except (ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
