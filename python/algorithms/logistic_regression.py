"""Binary logistic regression fitted by full-batch gradient descent."""

# Keeps probabilities away from 0 and 1, where the loss is infinite.
MIN_PROBABILITY = 1e-15


def train(x, y, learning_rate, iterations, exp, ln):
    """Minimise the binary cross-entropy, starting from zero weights.

    Labels are 0.0 or 1.0. exp and ln are parameters so a control can replace
    them. Returns (weights, bias, losses); losses[i] is the loss before update i.
    """
    n = float(len(y))
    step = learning_rate / n
    weights = [0.0] * len(x[0])
    bias = 0.0
    losses = []
    for _ in range(iterations):
        gradient = [0.0] * len(weights)
        bias_gradient = 0.0
        loss = 0.0
        for row, label in zip(x, y, strict=True):
            score = 0.0
            for v, w in zip(row, weights):
                score += v * w
            probability = 1.0 / (1.0 + exp(-(score + bias)))
            likelihood = probability if label > 0.5 else 1.0 - probability
            loss -= ln(MIN_PROBABILITY if likelihood < MIN_PROBABILITY else likelihood)
            error = probability - label
            bias_gradient += error
            gradient = [g + error * v for g, v in zip(gradient, row)]
        weights = [w - step * g for w, g in zip(weights, gradient)]
        bias -= step * bias_gradient
        losses.append(loss / n)
    return weights, bias, losses
