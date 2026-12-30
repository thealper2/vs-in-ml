"""Neural network with two ReLU hidden layers and one sigmoid output unit,
trained by mini-batch gradient descent on the binary cross-entropy."""

# Units in the two hidden layers.
HIDDEN = (32, 16)
# Keeps probabilities away from 0 and 1, where the loss is infinite.
MIN_PROBABILITY = 1e-15


class Layer:
    def __init__(self, inputs, units, parameters):
        """Takes its weights (one row per unit) and biases from an iterator."""
        self.weights = [[next(parameters) for _ in range(inputs)] for _ in range(units)]
        self.biases = [next(parameters) for _ in range(units)]
        self.clear_gradients()

    def clear_gradients(self):
        self.weight_gradients = [[0.0] * len(unit) for unit in self.weights]
        self.bias_gradients = [0.0] * len(self.biases)

    def scores(self, values):
        """The weighted sum of every unit."""
        out = []
        for unit, bias in zip(self.weights, self.biases):
            total = 0.0
            for w, v in zip(unit, values):
                total += w * v
            out.append(total + bias)
        return out

    def accumulate(self, errors, values):
        """Add one row's gradient, given the loss gradient of every unit's score."""
        gradients = self.weight_gradients
        for i, error in enumerate(errors):
            gradients[i] = [g + error * v for g, v in zip(gradients[i], values)]
        self.bias_gradients = [g + error for g, error in zip(self.bias_gradients, errors)]

    def propagate(self, errors, values):
        """Pass the errors back to the ReLU layer that produced values."""
        out = [0.0] * len(values)
        for error, unit in zip(errors, self.weights):
            out = [o + error * w for o, w in zip(out, unit)]
        return [o if v > 0.0 else 0.0 for o, v in zip(out, values)]

    def update(self, step):
        """Apply the summed gradients and reset them."""
        self.weights = [
            [w + -step * g for w, g in zip(unit, gradients)]
            for unit, gradients in zip(self.weights, self.weight_gradients)
        ]
        self.biases = [b + -step * g for b, g in zip(self.biases, self.bias_gradients)]
        self.clear_gradients()


def relu(values):
    return [v if v > 0.0 else 0.0 for v in values]


def parameter_count(cols):
    return (cols + 1) * HIDDEN[0] + (HIDDEN[0] + 1) * HIDDEN[1] + HIDDEN[1] + 1


def train(x, y, start, learning_rate, batch, epochs, exp, ln):
    """Train from the given starting parameters; return (parameters, losses).

    Parameters are listed layer by layer: weights (one row per unit), then
    biases. losses[i] is the mean loss seen during epoch i. Rows are used in
    order, without shuffling, and the last batch may be smaller. Labels are 0.0
    or 1.0.
    """
    cols = len(x[0])
    if len(x) != len(y) or len(start) != parameter_count(cols):
        raise ValueError("wrong number of labels or starting parameters")
    parameters = iter(start)
    hidden1 = Layer(cols, HIDDEN[0], parameters)
    hidden2 = Layer(HIDDEN[0], HIDDEN[1], parameters)
    output = Layer(HIDDEN[1], 1, parameters)
    losses = []
    for _ in range(epochs):
        loss = 0.0
        for at in range(0, len(x), batch):
            labels = y[at:at + batch]
            for row, label in zip(x[at:at + batch], labels):
                values1 = relu(hidden1.scores(row))
                values2 = relu(hidden2.scores(values1))
                probability = 1.0 / (1.0 + exp(-output.scores(values2)[0]))
                likelihood = probability if label > 0.5 else 1.0 - probability
                loss -= ln(MIN_PROBABILITY if likelihood < MIN_PROBABILITY else likelihood)

                error = [probability - label]
                errors2 = output.propagate(error, values2)
                errors1 = hidden2.propagate(errors2, values1)
                output.accumulate(error, values2)
                hidden2.accumulate(errors2, values1)
                hidden1.accumulate(errors1, row)
            step = learning_rate / len(labels)
            for layer in (hidden1, hidden2, output):
                layer.update(step)
        losses.append(loss / len(y))
    trained = []
    for layer in (hidden1, hidden2, output):
        for unit in layer.weights:
            trained.extend(unit)
        trained.extend(layer.biases)
    return trained, losses
