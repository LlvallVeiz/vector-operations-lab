import math
import unittest

from vector_operations_lab import Vector, gram_schmidt, is_orthonormal


class TestGramSchmidt(unittest.TestCase):
    def test_hand_computed_2d(self):
        # v1=(1,1) -> q1=(1/sqrt2, 1/sqrt2)
        # v2=(1,0): remainder (1,0)-(1/2,1/2)=(1/2,-1/2) -> q2=(1/sqrt2,-1/sqrt2)
        q1, q2 = gram_schmidt([Vector([1, 1]), Vector([1, 0])])
        s = 1 / math.sqrt(2)
        self.assertAlmostEqual(q1[0], s)
        self.assertAlmostEqual(q1[1], s)
        self.assertAlmostEqual(q2[0], s)
        self.assertAlmostEqual(q2[1], -s)
        self.assertTrue(is_orthonormal([q1, q2]))

    def test_3d_orthonormal(self):
        basis = gram_schmidt(
            [Vector([1, 0, 0]), Vector([2, 0, 3]), Vector([4, 5, 6])])
        # By hand: q1=(1,0,0), q2=(0,0,1), q3=(0,1,0)
        self.assertEqual(basis[0], Vector([1, 0, 0]))
        self.assertAlmostEqual(basis[1][2], 1.0)
        self.assertAlmostEqual(basis[2][1], 1.0)
        self.assertTrue(is_orthonormal(basis))

    def test_unnormalized_mode(self):
        basis = gram_schmidt(
            [Vector([1, 1]), Vector([1, 0])], normalize=False)
        self.assertEqual(basis[0], Vector([1, 1]))
        self.assertEqual(basis[1], Vector([0.5, -0.5]))
        self.assertFalse(is_orthonormal(basis))

    def test_dependent_vectors_rejected(self):
        with self.assertRaises(ValueError):
            gram_schmidt([Vector([1, 2]), Vector([2, 4])])
        with self.assertRaises(ValueError):
            gram_schmidt([])


if __name__ == "__main__":
    unittest.main()
