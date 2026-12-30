"""Gaussian naive Bayes classification."""
import math

# Added to every variance, so constant features cannot divide by zero.
SMOOTHING = 1e-9


def fit(x, labels):
    """Return (priors, means, variances), the last two with one row per class.

    Every class from 0 to the largest label must occur.
    """
    classes = 0
    for label in labels:
        if label >= classes:
            classes = label + 1
    counts = [0] * classes
    means = [[0.0] * len(x[0]) for _ in range(classes)]
    for row, label in zip(x, labels, strict=True):
        counts[label] += 1
        means[label] = [m + v for m, v in zip(means[label], row)]
    if 0 in counts:
        raise ValueError("every class needs a row")
    means = [[m / count for m in row] for row, count in zip(means, counts)]
    variances = [[0.0] * len(x[0]) for _ in range(classes)]
    for row, label in zip(x, labels):
        variances[label] = [s + (v - m) * (v - m) for s, v, m in zip(variances[label], row, means[label])]
    variances = [[s / count + SMOOTHING for s in row] for row, count in zip(variances, counts)]
    return [count / len(labels) for count in counts], means, variances


def predict(model, x):
    """The class with the highest log probability for every row.

    Ties prefer the smaller class.
    """
    # The part of each log density that does not depend on the row.
    constants = []
    for prior, _, variances in zip(*model):
        spread = 0.0
        for variance in variances:
            spread += math.log(math.tau * variance)
        constants.append(math.log(prior) - 0.5 * spread)
    classes = list(zip(constants, model[1], model[2]))
    out = []
    for row in x:
        best = 0
        best_score = -math.inf
        for label, (constant, means, variances) in enumerate(classes):
            distance = 0.0
            for v, m, s in zip(row, means, variances):
                distance += (v - m) * (v - m) / s
            score = constant - 0.5 * distance
            if score > best_score:
                best = label
                best_score = score
        out.append(best)
    return out
