"""Binary classification tree with Gini impurity.

A node is a tuple (feature, threshold, left, right, class). Leaves have feature
-1; children are indices into the node list. Node 0 is the root. Rows with
value <= threshold go left.
"""


def gini(ones, n):
    """Impurity of n rows of which ones have label 1."""
    p = ones / n
    return 1.0 - p * p - (1.0 - p) * (1.0 - p)


def merge_sort(samples):
    """Bottom-up stable merge sort by value, shared by all three languages."""
    n = len(samples)
    merged = samples[:]
    width = 1
    while width < n:
        start = 0
        while start < n:
            middle = start + width if start + width < n else n
            end = start + 2 * width if start + 2 * width < n else n
            a, b = start, middle
            for slot in range(start, end):
                if a < middle and (b == end or samples[a][0] <= samples[b][0]):
                    merged[slot] = samples[a]
                    a += 1
                else:
                    merged[slot] = samples[b]
                    b += 1
            start = end
        samples, merged = merged, samples
        width *= 2
    return samples


def best_split(x, labels, rows, ones, min_leaf, shared_sort):
    """The split with the lowest weighted impurity, if any improves on the node.

    Ties prefer the lower feature, then the lower threshold.
    """
    n = len(rows)
    lowest = gini(ones, n)
    best = None
    for feature in range(len(x[0])):
        samples = [(x[row][feature], labels[row]) for row in rows]
        if shared_sort:
            samples = merge_sort(samples)
        else:
            samples.sort()
        left_ones = 0
        for i in range(1, n):
            previous, label = samples[i - 1]
            current = samples[i][0]
            left_ones += label
            if i < min_leaf or n - i < min_leaf or previous == current:
                continue
            impurity = (i * gini(left_ones, i) + (n - i) * gini(ones - left_ones, n - i)) / n
            if impurity < lowest:
                lowest = impurity
                middle = 0.5 * (previous + current)
                # Rounding could reach the upper value and misplace its row.
                best = feature, middle if middle < current else previous
    return best


def fit(x, labels, max_depth, min_leaf, shared_sort=False):
    """Return the node list. Labels must be 0 or 1."""
    if len(x) != len(labels) or not x or min_leaf < 1:
        raise ValueError("need one label per row and min_leaf >= 1")
    nodes = []

    def grow(rows, depth):
        """Add the subtree for rows and return its node index."""
        ones = 0
        for row in rows:
            ones += labels[row]
        node = len(nodes)
        nodes.append((-1, 0.0, 0, 0, int(ones * 2 > len(rows))))
        if depth == max_depth or ones == 0 or ones == len(rows):
            return node
        split = best_split(x, labels, rows, ones, min_leaf, shared_sort)
        if split:
            feature, threshold = split
            left = grow([row for row in rows if x[row][feature] <= threshold], depth + 1)
            right = grow([row for row in rows if x[row][feature] > threshold], depth + 1)
            nodes[node] = feature, threshold, left, right, 0
        return node

    grow(list(range(len(x))), 0)
    return nodes


def predict(nodes, x):
    out = []
    for row in x:
        feature, threshold, left, right, label = nodes[0]
        while feature >= 0:
            feature, threshold, left, right, label = nodes[left if row[feature] <= threshold else right]
        out.append(label)
    return out
