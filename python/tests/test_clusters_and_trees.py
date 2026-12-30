import unittest

from algorithms import decision_tree, gaussian_nb, kmeans


class ClusterAndTreeTests(unittest.TestCase):
    def test_generator_matches_the_published_sequence(self):
        random = kmeans.split_mix_64(1234567)
        self.assertEqual([next(random), next(random)], [6457827717110365317, 3203168211198807973])

    def test_kmeans_finds_two_separate_groups_and_stops(self):
        x = [[0.0], [1.0], [2.0], [100.0], [101.0], [102.0]]
        centroids, labels, inertia, used = kmeans.cluster(x, 2, 50, 0.0, 42)
        self.assertEqual(sorted(centroids), [[1.0], [101.0]])
        self.assertEqual(inertia, 4.0)
        self.assertLess(used, 50)
        self.assertTrue(labels[0] == labels[2] != labels[3])

    def test_naive_bayes_estimates_and_classifies(self):
        x = [[0.0], [2.0], [10.0], [14.0], [12.0], [12.0]]
        model = gaussian_nb.fit(x, [0, 0, 1, 1, 1, 1])
        self.assertEqual(model, ([2 / 6, 4 / 6], [[1.0], [12.0]], [[1.0 + 1e-9], [2.0 + 1e-9]]))
        self.assertEqual(gaussian_nb.predict(model, [[-1.0], [3.0], [9.0]]), [0, 0, 1])

    def test_tree_learns_nested_thresholds(self):
        x = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [1.0, 0.2], [0.0, 0.3]]
        labels = [0, 0, 1, 0, 1, 0]
        for shared_sort in (False, True):
            nodes = decision_tree.fit(x, labels, 3, 1, shared_sort)
            self.assertEqual(len(nodes), 5)
            self.assertEqual(nodes[0], (0, 0.5, 1, 2, 0))
            self.assertEqual(decision_tree.predict(nodes, x), labels)

    def test_tree_respects_limits(self):
        x, labels = [[0.0], [1.0], [2.0], [3.0]], [0, 1, 1, 1]
        self.assertEqual(len(decision_tree.fit(x, labels, 3, 1)), 3)
        self.assertEqual(len(decision_tree.fit(x, labels, 0, 1)), 1)
        self.assertEqual(len(decision_tree.fit(x, labels, 3, 3)), 1)

    def test_merge_sort_orders_every_length(self):
        for n in range(40):
            samples = [(float(i * 7919 % 13), i) for i in range(n)]
            self.assertEqual(decision_tree.merge_sort(samples), sorted(samples))


if __name__ == "__main__":
    unittest.main()
