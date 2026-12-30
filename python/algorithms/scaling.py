"""Column-wise feature scaling over lists of row lists."""
import math


def min_max(x):
    """Scale each column to [0, 1]. Constant columns become 0."""
    low = list(x[0])
    high = list(x[0])
    for row in x:
        for j, v in enumerate(row):
            if v < low[j]:
                low[j] = v
            if v > high[j]:
                high[j] = v
    span = [hi - lo if hi > lo else 1.0 for lo, hi in zip(low, high)]
    return [[(v - lo) / s for v, lo, s in zip(row, low, span)] for row in x]


def standardize(x):
    """Shift each column to mean 0 and population standard deviation 1.

    Constant columns become 0.
    """
    n = float(len(x))
    mean = [0.0] * len(x[0])
    for row in x:
        for j, v in enumerate(row):
            mean[j] += v
    mean = [m / n for m in mean]
    scale = [0.0] * len(mean)
    for row in x:
        for j, v in enumerate(row):
            scale[j] += (v - mean[j]) * (v - mean[j])
    scale = [math.sqrt(s / n) or 1.0 for s in scale]
    return [[(v - m) / s for v, m, s in zip(row, mean, scale)] for row in x]
