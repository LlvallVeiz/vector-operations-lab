import math
import unittest

from vector_operations_lab import Vector, linear_combination


class TestVectorArithmetic(unittest.TestCase):
    def test_add_sub_scale(self):
        a, b = Vector([1, 2, 3]), Vector([4, -5, 6])
        self.assertEqual(a + b, Vector([5, -3, 9]))
        self.assertEqual(a - b, Vector([-3, 7, -3]))
        self.assertEqual(a.scale(2), Vector([2, 4, 6]))
        self.assertEqual(2 * a, Vector([2, 4, 6]))
        self.assertEqual(-a, Vector([-1, -2, -3]))
        self.assertEqual(Vector([2, 4]) / 2, Vector([1, 2]))

    def test_hadamard_and_dot(self):
        a, b = Vector([1, 2, 3]), Vector([4, 5, 6])
        self.assertEqual(a.hadamard(b), Vector([4, 10, 18]))
        # 1*4 + 2*5 + 3*6 = 4 + 10 + 18
        self.assertEqual(a.dot(b), 32.0)
        self.assertEqual(a.dot(b), b.dot(a))

    def test_norms_3_4(self):
        v = Vector([3, -4])
        self.assertEqual(v.norm_l1(), 7.0)
        self.assertEqual(v.norm_l2(), 5.0)
        self.assertEqual(v.norm_linf(), 4.0)
        self.assertEqual(v.norm(1), 7.0)
        self.assertAlmostEqual(v.norm(3), (27 + 64) ** (1 / 3))

    def test_normalize(self):
        unit = Vector([3, 4]).normalize()
        self.assertAlmostEqual(unit[0], 0.6)
        self.assertAlmostEqual(unit[1], 0.8)
        self.assertAlmostEqual(unit.norm_l2(), 1.0)
        with self.assertRaises(ValueError):
            Vector([0, 0]).normalize()

    def test_cosine_and_angle(self):
        self.assertAlmostEqual(
            Vector([1, 0]).cosine_similarity(Vector([0, 1])), 0.0)
        self.assertAlmostEqual(
            Vector([1, 1]).cosine_similarity(Vector([2, 2])), 1.0)
        self.assertAlmostEqual(
            Vector([1, 0]).cosine_similarity(Vector([-1, 0])), -1.0)
        # cos = 1/sqrt(2) -> 45 degrees
        self.assertAlmostEqual(
            Vector([1, 0]).angle_degrees(Vector([1, 1])), 45.0)
        with self.assertRaises(ValueError):
            Vector([0, 0]).cosine_similarity(Vector([1, 0]))

    def test_distances(self):
        a, b = Vector([1, 2]), Vector([4, 6])
        self.assertEqual(a.euclidean_distance(b), 5.0)   # 3-4-5 triangle
        self.assertEqual(a.manhattan_distance(b), 7.0)   # |3| + |4|

    def test_projection_and_rejection(self):
        # Project (3,1) onto (1,1): ((3+1)/2)*(1,1) = (2,2); remainder (1,-1)
        v, onto = Vector([3, 1]), Vector([1, 1])
        self.assertEqual(v.project_onto(onto), Vector([2, 2]))
        self.assertEqual(v.reject_from(onto), Vector([1, -1]))
        self.assertEqual(v.reject_from(onto).dot(onto), 0.0)
        with self.assertRaises(ValueError):
            v.project_onto(Vector([0, 0]))

    def test_outer_product(self):
        self.assertEqual(
            Vector([1, 2]).outer(Vector([3, 4, 5])),
            [[3.0, 4.0, 5.0], [6.0, 8.0, 10.0]],
        )

    def test_linear_combination(self):
        # 2*(1,0) + 3*(0,1) = (2,3)
        result = linear_combination(
            [Vector([1, 0]), Vector([0, 1])], [2, 3])
        self.assertEqual(result, Vector([2, 3]))
        with self.assertRaises(ValueError):
            linear_combination([Vector([1])], [1, 2])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            Vector([])
        with self.assertRaises(ValueError):
            Vector([math.inf])
        with self.assertRaises(ValueError):
            Vector([1, 2]) + Vector([1])
        with self.assertRaises(ValueError):
            Vector([3, 4]).norm(0.5)


if __name__ == "__main__":
    unittest.main()
