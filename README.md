# vector-operations-lab

Vector operations from first principles — a list-backed `Vector`
implemented from scratch in pure Python (standard library only, **no
NumPy in the core**), plus the ML connection that makes vectors matter:
embedding similarity search by cosine.

Part of a "neuron" series: small ML labs where the core math is written
by hand instead of delegated to a library.

## Theory in one page

A vector is an ordered list of numbers, `a = (a1, ..., ad)`. Almost
everything in ML geometry is built from a few operations on them:

- **Dot product** `a . b = sum_i a_i b_i`. Geometrically,
  `a . b = ||a|| ||b|| cos(theta)`, so its sign tells you whether the
  angle between the vectors is acute, right (dot = 0, orthogonal), or
  obtuse. A neural-network layer is, at its core, many dot products.
- **Norms** measure size: L1 `sum |a_i|` (Manhattan), L2
  `sqrt(sum a_i^2)` (Euclidean length), L-infinity `max |a_i|`.
  Normalizing divides by the L2 norm to get a unit vector — direction
  only, magnitude discarded.
- **Cosine similarity** `cos(theta) = (a . b) / (||a|| ||b||)` compares
  direction, ignoring magnitude. That is why it is the default score
  for embeddings: two texts of different lengths can still point the
  same way. On unit vectors, cosine *is* the dot product.
- **Projection** splits a vector into the part along another vector,
  `proj_b(a) = ((a . b)/(b . b)) b`, and the orthogonal remainder
  (rejection) `a - proj_b(a)`. Repeat that and normalize, and you have
  **Gram-Schmidt orthogonalization**.
- **Hadamard product** multiplies element-wise; **outer product**
  `a b^T` builds a matrix. Both show up constantly (gating, attention
  scores, low-rank updates).

### The ML connection: embeddings

An embedding model maps a word (or sentence, image, user) to a dense
vector so that similar meanings land in similar directions. Search
then becomes geometry: rank stored vectors by cosine similarity to the
query and return the nearest neighbours.

This repo ships a **hand-made toy** embedding set (8 words, 4 labelled
axes: royalty, male(+)/female(-), animal, food) so every number can be
checked by hand. It is labelled toy everywhere on purpose: real word
vectors are *learned* from corpora (Mikolov et al., 2013 — see
[docs/RESEARCH.md](docs/RESEARCH.md)), and the analogy
`king - man + woman -> queen` working here proves nothing about
language; it works by construction. What transfers is the arithmetic.

## Project structure

```
src/vector_operations_lab/
  vector.py             Vector class: arithmetic, dot, norms, cosine,
                        distances, projection/rejection, outer, hadamard
  similarity.py         toy embeddings + exact nearest-neighbour search
  orthogonalization.py  Gram-Schmidt + orthonormality check
  cli.py                argparse CLI (dot/cosine/norm/project/similar/
                        analogy/gram-schmidt)
  __init__.py, __main__.py
tests/                  unittest, hand-computed expected values
examples/demo.py        runnable demo (output in examples/output.txt)
docs/RESEARCH.md        sources behind the definitions
```

## Run it

No dependencies. From the repo root:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 examples/demo.py
PYTHONPATH=src python3 -m vector_operations_lab dot 1,2,3 4,5,6
PYTHONPATH=src python3 -m vector_operations_lab cosine 1,0 1,1
PYTHONPATH=src python3 -m vector_operations_lab norm 3,-4
PYTHONPATH=src python3 -m vector_operations_lab project 3,1 1,1
PYTHONPATH=src python3 -m vector_operations_lab similar cat -k 3
PYTHONPATH=src python3 -m vector_operations_lab analogy king man woman
PYTHONPATH=src python3 -m vector_operations_lab gram-schmidt 1,1 1,0
```

Or install it: `pip install .` then use the `vector-operations-lab`
command.

## Example output (real run)

From `PYTHONPATH=src python3 examples/demo.py`
(full capture in [examples/output.txt](examples/output.txt)):

```
a = [3, 4], b = [1, 2]
a + b = [4, 6]
a . b = 11
||a||_1 = 7, ||a||_2 = 5, ||a||_inf = 4
cosine(a, b) = 0.983870
angle(a, b) = 10.304846 degrees
project [3, 1] onto [1, 1] = [2, 2]
rejection = [1, -1]
nearest toy neighbours of 'cat' (hand-made toy vectors):
  dog: 0.997952
  banana: 0.219512
  apple: 0.162516
king - man + woman nearest neighbours (toy):
  queen: 0.993808
  woman: 0.743294
  apple: 0.000000
gram-schmidt q1 = [0.707107, 0.707107]
gram-schmidt q2 = [0.707107, -0.707107]
orthonormal: True
```

Tests: 18 unit tests, all passing, with expected values computed by
hand in the test comments (e.g. dot of (1,2,3) and (4,5,6) is 32;
projecting (3,1) onto (1,1) gives (2,2) with remainder (1,-1)).

## Design decisions

- **List-backed, immutable.** `Vector` copies its input into a list,
  rejects empty/non-finite components, and every operation returns a
  new vector. Dimension mismatches raise `ValueError` immediately.
- **Explicit loops over cleverness.** `dot` is a plain accumulation
  loop; nothing is vectorized away, because seeing the arithmetic is
  the point of the lab.
- **Cosine clamped to [-1, 1]** so floating-point overshoot on
  parallel vectors cannot break `acos` in the angle computation.
- **Exact search, deterministic ties.** Nearest neighbours scan all
  embeddings (O(N*d)) and break ties alphabetically.
- **Gram-Schmidt fails loudly** on linearly dependent input instead
  of returning a near-zero "basis" vector.

## Limitations

- Pure Python loops are orders of magnitude slower than NumPy/BLAS;
  this is a teaching implementation, not a production kernel.
- Classical Gram-Schmidt is less numerically stable than modified
  Gram-Schmidt or Householder QR for ill-conditioned inputs.
- The toy embeddings are invented numbers on labelled axes — useful
  for checking arithmetic, meaningless as linguistics.
- No sparse vectors, no batching, no approximate nearest-neighbour
  index; exact brute force only.

## License

MIT — see [LICENSE](LICENSE).
