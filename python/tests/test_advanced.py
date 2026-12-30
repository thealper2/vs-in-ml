import math
import unittest

from algorithms import dbscan, mlp, pca


def start(cols):
    """Small, varied and reproducible parameters."""
    return [((i * 37 % 101) - 50.0) / 100.0 for i in range(mlp.parameter_count(cols))]


class AdvancedTests(unittest.TestCase):
    def assert_close(self, got, want):
        self.assertEqual(len(got), len(want))
        for g, w in zip(got, want):
            self.assertAlmostEqual(g, w, delta=1e-14)

    def test_jacobi_diagonalises_a_known_matrix(self):
        a = [[2.0, 1.0], [1.0, 2.0]]
        vectors = pca.diagonalise(a)
        half = math.sqrt(0.5)
        self.assert_close([a[0][0], a[1][1], a[0][1]], [1.0, 3.0, 0.0])
        self.assert_close(vectors[0] + vectors[1], [half, -half, half, half])

    def test_pca_finds_the_main_direction(self):
        variances, components, projected = pca.fit_transform([[1.0, 8.0], [2.0, 6.0], [3.0, 4.0], [4.0, 2.0]], 2)
        unit = 1.0 / math.sqrt(5.0)
        self.assert_close(variances, [6.25, 0.0])
        self.assert_close(components[0], [-unit, 2.0 * unit])
        self.assert_close(projected[0], [1.5 * math.sqrt(5.0), 0.0])

    def test_dbscan_separates_clusters_border_and_noise(self):
        x = [[v] for v in (0.0, 1.0, 1.5, 2.0, 50.0, 10.0, 10.5, 11.0)]
        self.assertEqual(dbscan.cluster(x, 1.0, 3), [0, 0, 0, 0, -1, 1, 1, 1])

    def test_dbscan_border_row_joins_the_first_cluster(self):
        x = [[v] for v in (0.0, 0.5, 1.0, 2.0, 3.0, 3.5, 4.0)]
        self.assertEqual(dbscan.cluster(x, 1.0, 4), [0, 0, 0, 0, 1, 1, 1])

    def test_mlp_gradient_matches_finite_differences(self):
        x, y, begin = [[0.5, -1.0], [2.0, 0.3]], [1.0, 0.0], start(2)
        after, _ = mlp.train(x, y, begin, 1.0, 2, 1, math.exp, math.log)

        def loss(at, by):
            moved = list(begin)
            moved[at] += by
            return mlp.train(x, y, moved, 0.0, 2, 1, math.exp, math.log)[1][0]

        for at in range(0, len(begin), 7):
            slope = (loss(at, 1e-6) - loss(at, -1e-6)) / 2e-6
            self.assertAlmostEqual(begin[at] - after[at], slope, delta=1e-7)

    def test_mlp_learns_exclusive_or(self):
        x = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
        _, losses = mlp.train(x, [0.0, 1.0, 1.0, 0.0], start(2), 0.1, 3, 2000, math.exp, math.log)
        self.assertLess(losses[-1], 0.05)


if __name__ == "__main__":
    unittest.main()
