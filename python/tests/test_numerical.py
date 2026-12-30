import math
import unittest

from algorithms import matrix, scaling, vector


class NumericalTests(unittest.TestCase):
    def test_elementwise(self):
        self.assertEqual(vector.add([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]), [5.0, 7.0, 9.0])
        self.assertEqual(vector.mul([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]), [4.0, 10.0, 18.0])

    def test_length_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            vector.dot([1.0], [1.0, 2.0])

    def test_reductions(self):
        self.assertEqual(vector.dot([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]), 32.0)
        self.assertEqual(vector.euclidean([0.0, 0.0], [3.0, 4.0]), 5.0)
        self.assertEqual(vector.moments([1.0, 2.0, 3.0, 4.0]), (10.0, 2.5, 1.25))

    def test_products(self):
        a = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        b = [[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]]
        self.assertEqual(matrix.matmul(a, b), [[58.0, 64.0], [139.0, 154.0]])
        self.assertEqual(matrix.matvec(a, [1.0, 0.0, -1.0]), [-2.0, -2.0])

    def test_scaling_with_constant_column(self):
        x = [[1.0, 7.0], [3.0, 7.0], [5.0, 7.0]]
        self.assertEqual(scaling.min_max(x), [[0.0, 0.0], [0.5, 0.0], [1.0, 0.0]])
        unit = 2.0 / math.sqrt(8.0 / 3.0)
        self.assertEqual(scaling.standardize(x), [[-unit, 0.0], [0.0, 0.0], [unit, 0.0]])


if __name__ == "__main__":
    unittest.main()
