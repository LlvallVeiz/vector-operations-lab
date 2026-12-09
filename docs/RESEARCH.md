# Research notes

Why these operations, and where the definitions come from. Every URL
below was returned by a web search during development; nothing here is
cited from memory alone.

## Dot product, norms, projection

- Goodfellow, Bengio & Courville, *Deep Learning* (MIT Press, 2016),
  Chapter 2 "Linear Algebra" — the free online edition. It defines the
  dot product as the matrix product x^T y, the Hadamard (element-wise)
  product as a distinct operation, and the L^p norm
  ||x||_p = (sum_i |x_i|^p)^(1/p), noting the L2 norm is Euclidean
  distance from the origin. This project follows those definitions
  exactly (`Vector.dot`, `Vector.hadamard`, `Vector.norm`).
  https://www.deeplearningbook.org/contents/linear_algebra.html
- The geometric reading used in the README,
  x . y = ||x||_2 ||y||_2 cos(theta), and the projection formula
  proj_w(v) = ((v . w) / (w . w)) w, are standard treatments; see
  e.g. the projections section of Ohio State's Ximera calculus text,
  which derives the projection formula from the dot product.
  https://ximera.osu.edu/mooculus/calculus2/dotProducts/digInProjections2E

## Gram-Schmidt and Strang's 18.06

- MIT OpenCourseWare 18.06 (Linear Algebra, Gilbert Strang) lists
  "Orthogonalization by Gram-Schmidt (factorization into A = QR)"
  among the course's key computations, with readings in Strang's
  *Introduction to Linear Algebra*.
  https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/pages/syllabus/
- The 18.06 lecture transcript on orthogonal matrices and Gram-Schmidt
  walks through the same procedure implemented here: subtract the
  projection onto each accepted orthonormal vector, then normalize;
  orthonormal columns satisfy Q^T Q = I.
  https://old.ocw.mit.edu/courses/mathematics/18-06-linear-algebra-spring-2010/video-lectures/lecture-17-orthogonal-matrices-and-gram-schmidt/0MtwqhIwdrI.pdf

## Cosine similarity and word embeddings

- Mikolov, Chen, Corrado & Dean, "Efficient Estimation of Word
  Representations in Vector Space" (2013) introduced the CBOW and
  skip-gram architectures that learn continuous word vectors from very
  large corpora; representation quality was measured on a word
  similarity task. That is the real-world origin of "words as vectors,
  similarity as geometry". The toy vectors in this repo are hand-made
  and are **not** learned this way — they only demonstrate the search
  arithmetic.
  https://arxiv.org/html/1301.3781v1
- For the retrieval view: an embedding maps text to a fixed-length
  vector so similar meanings get nearby vectors, and vector search
  finds the stored vectors closest to a query, usually by cosine
  similarity; on L2-normalized vectors cosine equals the dot product.
  Brute-force comparison is exact but O(N*d) per query, which is why
  production systems add approximate indexes — deliberately out of
  scope for this lab.
  https://dev.to/quantumbreakz/embeddings-and-vector-search-explained-cosine-similarity-hnsw-and-when-to-add-keyword-search-36ea

## Design choices that follow from the sources

1. Cosine is implemented as dot / (||a|| ||b||), not via a library,
   and clamped to [-1, 1] against floating-point overshoot.
2. Projection/rejection are separate operations because Gram-Schmidt
   is literally repeated rejection + normalization.
3. Nearest-neighbour search is exact brute force with alphabetical
   tie-breaking: deterministic, and honest about its O(N*d) cost.
