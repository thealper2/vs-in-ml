import math
import unittest

from algorithms import knn, linear_regression, logistic_regression, shared_math


class ModelTests(unittest.TestCase):
    def test_shared_math_is_close_to_the_standard_library(self):
        for i in range(-2000, 2001):
            x = i * 0.017
            self.assertLess(abs(shared_math.exp(x) / math.exp(x) - 1.0), 1e-14)
            y = math.exp(x)
            self.assertLessEqual(abs(shared_math.ln(y) - math.log(y)), 1e-15 * max(abs(math.log(y)), 1.0))
        self.assertEqual((shared_math.exp(0.0), shared_math.ln(1.0)), (1.0, 0.0))

    def test_linear_regression_recovers_an_exact_line(self):
        x = [[-1.0], [0.0], [1.0], [2.0]]
        weights, bias, losses = linear_regression.train(x, [-1.0, 1.0, 3.0, 5.0], 0.1, 500)
        self.assertAlmostEqual(weights[0], 2.0, places=9)
        self.assertAlmostEqual(bias, 1.0, places=9)
        self.assertEqual(losses[0], 9.0)
        self.assertEqual(losses, sorted(losses, reverse=True))

    def test_logistic_regression_separates_two_groups(self):
        x = [[-2.0], [-1.0], [1.0], [2.0]]
        for functions in ((math.exp, math.log), (shared_math.exp, shared_math.ln)):
            weights, bias, losses = logistic_regression.train(x, [0.0, 0.0, 1.0, 1.0], 0.5, 200, *functions)
            self.assertAlmostEqual(losses[0], math.log(2.0), places=14)
            self.assertEqual(losses, sorted(losses, reverse=True))
            self.assertGreater(weights[0], 1.0)
            self.assertAlmostEqual(bias, 0.0, places=11)

    def test_knn_majority_and_tie_rules(self):
        x = [[0.0], [1.0], [2.0], [10.0], [11.0]]
        self.assertEqual(knn.classify(x, [0, 0, 1, 1, 1], [[0.4], [10.6]], 3), [0, 1])
        # Both rows are equally far from 1.0; the vote is a tie at k = 2.
        self.assertEqual(knn.classify([[0.0], [2.0]], [1, 0], [[1.0]], 1), [1])
        self.assertEqual(knn.classify([[0.0], [2.0]], [1, 0], [[1.0]], 2), [0])


if __name__ == "__main__":
    unittest.main()
