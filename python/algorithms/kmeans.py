"""K-means clustering (Lloyd's algorithm)."""

MASK = 0xFFFFFFFFFFFFFFFF


def split_mix_64(state):
    """SplitMix64, written the same way in all three languages."""
    while True:
        state = (state + 0x9E3779B97F4A7C15) & MASK
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        yield z ^ (z >> 31)


def initial_centroids(x, clusters, seed):
    """Start from distinct random rows."""
    random = split_mix_64(seed)
    chosen = []
    while len(chosen) < clusters:
        row = next(random) % len(x)
        if row not in chosen:
            chosen.append(row)
    return [list(x[row]) for row in chosen]


def cluster(x, clusters, iterations, tolerance, seed):
    """Return (centroids, labels, inertia, iterations used).

    Stops once no centroid moves further than tolerance, as a squared distance;
    a negative tolerance always runs every iteration. Equal distances prefer the
    lower cluster number. A cluster that loses all its rows keeps its centroid.
    labels and inertia come from the last assignment, before the final update.
    """
    if not 0 < clusters <= len(x):
        raise ValueError("clusters must be between 1 and the number of rows")
    centroids = initial_centroids(x, clusters, seed)
    labels = [0] * len(x)
    inertia = 0.0
    used = 0
    while used < iterations:
        used += 1
        sums = [[0.0] * len(x[0]) for _ in range(clusters)]
        counts = [0] * clusters
        inertia = 0.0
        for i, row in enumerate(x):
            best = 0
            best_distance = float("inf")
            for c, centroid in enumerate(centroids):
                distance = 0.0
                for a, b in zip(row, centroid):
                    distance += (a - b) * (a - b)
                if distance < best_distance:
                    best = c
                    best_distance = distance
            labels[i] = best
            inertia += best_distance
            counts[best] += 1
            sums[best] = [s + v for s, v in zip(sums[best], row)]
        largest_move = 0.0
        for c, count in enumerate(counts):
            if count == 0:
                continue
            updated = [s / count for s in sums[c]]
            moved = 0.0
            for new, old in zip(updated, centroids[c]):
                moved += (new - old) * (new - old)
            centroids[c] = updated
            if moved > largest_move:
                largest_move = moved
        if largest_move <= tolerance:
            break
    return centroids, labels, inertia, used
