"""Brute-force k-nearest-neighbour classification."""


def classify(x, labels, queries, k):
    """Predict a class for every query row.

    Rows are ranked by squared Euclidean distance, which gives the same order
    as the distance itself. Equal distances prefer the earlier training row;
    equal votes prefer the smaller class.
    """
    if not 0 < k <= len(labels):
        raise ValueError("k must be between 1 and the number of training rows")
    classes = 0
    for label in labels:
        if label >= classes:
            classes = label + 1
    out = []
    for query in queries:
        # The k best rows so far, nearest first.
        nearest = [(float("inf"), 0)] * k
        worst = nearest[-1][0]
        for row, label in zip(x, labels, strict=True):
            distance = 0.0
            for a, b in zip(row, query):
                distance += (a - b) * (a - b)
            if distance < worst:
                at = k - 1
                while at > 0 and distance < nearest[at - 1][0]:
                    nearest[at] = nearest[at - 1]
                    at -= 1
                nearest[at] = (distance, label)
                worst = nearest[-1][0]
        votes = [0] * classes
        for _, label in nearest:
            votes[label] += 1
        best = 0
        for label in range(1, classes):
            if votes[label] > votes[best]:
                best = label
        out.append(best)
    return out
