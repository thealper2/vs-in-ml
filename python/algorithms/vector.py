"""Element-wise operations and reductions over lists of floats.

Aggregating built-ins (sum, min, max, math.sumprod, math.dist) are not used:
they run in C, and sum() on floats is a different, compensated algorithm.
"""
import math


def add(a, b):
    return [x + y for x, y in zip(a, b, strict=True)]


def mul(a, b):
    return [x * y for x, y in zip(a, b, strict=True)]


def dot(a, b):
    total = 0.0
    for x, y in zip(a, b, strict=True):
        total += x * y
    return total


def moments(a):
    """Sum, mean and population variance, in two passes."""
    n = len(a)
    total = 0.0
    for x in a:
        total += x
    mean = total / n
    squares = 0.0
    for x in a:
        squares += (x - mean) * (x - mean)
    return total, mean, squares / n


def euclidean(a, b):
    total = 0.0
    for x, y in zip(a, b, strict=True):
        total += (x - y) * (x - y)
    return math.sqrt(total)
