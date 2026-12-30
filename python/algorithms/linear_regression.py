"""Ordinary least squares fitted by full-batch gradient descent."""


def train(x, y, learning_rate, iterations):
    """Minimise the mean squared error, starting from zero weights.

    Returns (weights, bias, losses); losses[i] is the loss before update i.
    """
    n = float(len(y))
    step = learning_rate * 2.0 / n
    weights = [0.0] * len(x[0])
    bias = 0.0
    losses = []
    for _ in range(iterations):
        gradient = [0.0] * len(weights)
        bias_gradient = 0.0
        loss = 0.0
        for row, target in zip(x, y, strict=True):
            predicted = 0.0
            for v, w in zip(row, weights):
                predicted += v * w
            error = predicted + bias - target
            loss += error * error
            bias_gradient += error
            gradient = [g + error * v for g, v in zip(gradient, row)]
        weights = [w - step * g for w, g in zip(weights, gradient)]
        bias -= step * bias_gradient
        losses.append(loss / n)
    return weights, bias, losses
