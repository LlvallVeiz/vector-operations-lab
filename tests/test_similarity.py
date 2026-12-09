import math
import unittest

from vector_operations_lab import Vector, analogy, nearest_neighbours, similar_words
from vector_operations_lab.similarity import TOY_EMBEDDINGS


class TestSimilarity(unittest.TestCase):
    def test_nearest_neighbours_hand_computed(self):
        # query (1,0): cos with (1,1) = 1/sqrt(2), with (0,1) = 0,
        # with (-1,0) = -1
        embeddings = {
            "diag": Vector([1, 1]),
            "up": Vector([0, 1]),
            "back": Vector([-1, 0]),
        }
        result = nearest_neighbours(Vector([1, 0]), embeddings, k=3)
        self.assertEqual([name for name, _ in result], ["diag", "up", "back"])
        self.assertAlmostEqual(result[0][1], 1 / math.sqrt(2))
        self.assertAlmostEqual(result[1][1], 0.0)
        self.assertAlmostEqual(result[2][1], -1.0)

    def test_toy_cat_nearest_is_dog(self):
        result = similar_words("cat", k=3)
        self.assertEqual(result[0][0], "dog")
        # Hand check: dot = 0.9*0.85 + 0.1*0.15 = 0.78
        expected = 0.78 / (math.sqrt(0.82) * math.sqrt(0.745))
        self.assertAlmostEqual(result[0][1], expected)

    def test_toy_king_analogy_points_to_queen(self):
        result = analogy("king", "man", "woman", k=1)
        self.assertEqual(result[0][0], "queen")
        # king-man+woman = (0.9,-1.0,0,0); queen = (0.9,-0.8,0,0)
        # dot = 0.81+0.8 = 1.61; norms sqrt(1.81), sqrt(1.45)
        expected = 1.61 / (math.sqrt(1.81) * math.sqrt(1.45))
        self.assertAlmostEqual(result[0][1], expected)

    def test_excludes_self_and_unknown_word(self):
        names = [name for name, _ in similar_words("king", k=7)]
        self.assertNotIn("king", names)
        self.assertEqual(len(TOY_EMBEDDINGS), 8)
        with self.assertRaises(KeyError):
            similar_words("spaceship")


if __name__ == "__main__":
    unittest.main()
