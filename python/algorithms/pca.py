"""Principal component analysis: covariance matrix, then cyclic Jacobi."""
import math

# Sweeps stop once the squared off-diagonal part is this small relative to the
# squared size of the whole matrix.
CONVERGED = 1e-24
MAX_SWEEPS = 50


def fit_transform(x, count):
    """Find the count directions of largest variance and project every row.

    Returns (variances, components, projected rows), largest variance first.
    Each component's largest entry by magnitude (the first, if tied) is
    positive. Equal variances keep the order in which Jacobi leaves them.
    """
    if not x or count > len(x[0]):
        raise ValueError("need rows, and no more components than columns")
    means = column_means(x)
    matrix = covariance(x, means)
    vectors = diagonalise(matrix)

    order = []
    for i in range(len(means)):
        at = 0
        while at < len(order) and matrix[i][i] <= matrix[order[at]][order[at]]:
            at += 1
        order.insert(at, i)
    variances = [matrix[i][i] for i in order[:count]]
    components = []
    for i in order[:count]:
        largest = 0.0
        for v in vectors[i]:
            if abs(v) > abs(largest):
                largest = v
        components.append([-v for v in vectors[i]] if largest < 0.0 else vectors[i])

    projected = []
    for row in x:
        centered = [v - m for v, m in zip(row, means)]
        out = []
        for component in components:
            total = 0.0
            for a, b in zip(centered, component):
                total += a * b
            out.append(total)
        projected.append(out)
    return variances, components, projected


def column_means(x):
    means = [0.0] * len(x[0])
    for row in x:
        means = [m + v for m, v in zip(means, row)]
    return [m / len(x) for m in means]


def covariance(x, means):
    """Population covariance. Only the upper triangle is summed, then mirrored."""
    cols = len(means)
    upper = [[0.0] * (cols - i) for i in range(cols)]
    for row in x:
        centered = [v - m for v, m in zip(row, means)]
        for i, factor in enumerate(centered):
            upper[i] = [s + factor * v for s, v in zip(upper[i], centered[i:])]
    out = [[0.0] * cols for _ in range(cols)]
    for i, sums in enumerate(upper):
        for j, total in enumerate(sums, i):
            out[i][j] = out[j][i] = total / len(x)
    return out


def diagonalise(a):
    """Turn the symmetric matrix a into a diagonal one by cyclic Jacobi rotations.

    Returns the eigenvectors, one per row.
    """
    n = len(a)
    vectors = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    size = 0.0
    for row in a:
        for v in row:
            size += v * v
    for _ in range(MAX_SWEEPS):
        off = 0.0
        for p in range(n):
            for v in a[p][p + 1:]:
                off += v * v
        if off <= CONVERGED * size:
            break
        for p in range(n):
            for q in range(p + 1, n):
                rotate(a, vectors, p, q)
    return vectors


def rotate(a, vectors, p, q):
    """One Jacobi rotation that makes a[p][q] zero."""
    apq = a[p][q]
    if apq == 0.0:
        return
    theta = (a[q][q] - a[p][p]) / (2.0 * apq)
    size = 1.0 / (abs(theta) + math.sqrt(theta * theta + 1.0))
    t = -size if theta < 0.0 else size
    c = 1.0 / math.sqrt(t * t + 1.0)
    s = t * c
    for row in a:
        kp, kq = row[p], row[q]
        row[p] = c * kp - s * kq
        row[q] = s * kp + c * kq
    for m in (a, vectors):
        row_p, row_q = m[p], m[q]
        m[p] = [c * u - s * v for u, v in zip(row_p, row_q)]
        m[q] = [s * u + c * v for u, v in zip(row_p, row_q)]
