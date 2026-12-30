"""Density-based clustering (DBSCAN) with a brute-force neighbour search."""

NOISE = -1
UNVISITED = -2


def cluster(x, radius, min_rows):
    """Label every row with its cluster number, or NOISE.

    Rows within radius are neighbours, and a row is its own neighbour. A row
    with at least min_rows neighbours is a core row. Clusters are numbered by
    their first core row. A border row joins the first cluster that reaches it.
    """
    limit = radius * radius
    labels = [UNVISITED] * len(x)
    clusters = 0
    for start in range(len(x)):
        if labels[start] != UNVISITED:
            continue
        neighbours = find_neighbours(x, x[start], limit)
        if len(neighbours) < min_rows:
            labels[start] = NOISE
            continue
        labels[start] = clusters
        queue = []
        claim(neighbours, clusters, labels, queue)
        for row in queue:  # grows while it is being read
            neighbours = find_neighbours(x, x[row], limit)
            if len(neighbours) >= min_rows:
                claim(neighbours, clusters, labels, queue)
        clusters += 1
    return labels


def claim(neighbours, number, labels, queue):
    """Add free rows to the cluster. Rows never searched before join the queue;
    noise rows are already known not to be core rows."""
    for row in neighbours:
        if labels[row] == UNVISITED:
            queue.append(row)
        if labels[row] < 0:
            labels[row] = number


def find_neighbours(x, query, limit):
    out = []
    for i, row in enumerate(x):
        distance = 0.0
        for a, b in zip(row, query):
            distance += (a - b) * (a - b)
        if distance <= limit:
            out.append(i)
    return out
