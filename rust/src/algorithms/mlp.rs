//! Neural network with two ReLU hidden layers and one sigmoid output unit,
//! trained by mini-batch gradient descent on the binary cross-entropy.
use super::{add_scaled, dot};

/// Units in the two hidden layers.
const HIDDEN: [usize; 2] = [32, 16];
/// Keeps probabilities away from 0 and 1, where the loss is infinite.
const MIN_PROBABILITY: f64 = 1e-15;

#[derive(Clone, Copy)]
pub struct Settings {
    pub learning_rate: f64,
    pub batch: usize,
    pub epochs: usize,
}

/// `parameters` holds, layer by layer, the weights (one row per unit) and then
/// the biases. `losses[i]` is the mean loss seen during epoch `i`.
#[derive(Default)]
pub struct Network {
    pub parameters: Vec<f64>,
    pub losses: Vec<f64>,
}

struct Layer {
    inputs: usize,
    weights: Vec<f64>,
    biases: Vec<f64>,
    weight_gradients: Vec<f64>,
    bias_gradients: Vec<f64>,
}

impl Layer {
    fn new(inputs: usize, units: usize, parameters: &[f64]) -> Self {
        let (weights, biases) = parameters.split_at(inputs * units);
        assert!(biases.len() == units);
        Layer {
            inputs,
            weights: weights.to_vec(),
            biases: biases.to_vec(),
            weight_gradients: vec![0.0; inputs * units],
            bias_gradients: vec![0.0; units],
        }
    }

    /// The weighted sum of every unit.
    fn scores(&self, input: &[f64], out: &mut [f64]) {
        for ((o, unit), bias) in out.iter_mut().zip(self.weights.chunks_exact(self.inputs)).zip(&self.biases) {
            *o = dot(unit, input) + bias;
        }
    }

    /// Add one row's gradient, given the loss gradient of every unit's score.
    fn accumulate(&mut self, errors: &[f64], input: &[f64]) {
        let gradients = self.weight_gradients.chunks_exact_mut(self.inputs).zip(&mut self.bias_gradients);
        for (error, (weight_gradients, bias_gradient)) in errors.iter().zip(gradients) {
            add_scaled(*error, input, weight_gradients);
            *bias_gradient += error;
        }
    }

    /// Pass the errors back to the ReLU layer that produced `input`.
    fn propagate(&self, errors: &[f64], input: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        for (error, unit) in errors.iter().zip(self.weights.chunks_exact(self.inputs)) {
            add_scaled(*error, unit, out);
        }
        for (o, v) in out.iter_mut().zip(input) {
            *o = if *v > 0.0 { *o } else { 0.0 };
        }
    }

    /// Apply the summed gradients and reset them.
    fn update(&mut self, step: f64) {
        add_scaled(-step, &self.weight_gradients, &mut self.weights);
        add_scaled(-step, &self.bias_gradients, &mut self.biases);
        self.weight_gradients.fill(0.0);
        self.bias_gradients.fill(0.0);
    }
}

fn relu(values: &mut [f64]) {
    for v in values {
        *v = if *v > 0.0 { *v } else { 0.0 };
    }
}

/// Number of parameters of a network with `cols` inputs.
fn parameter_counts(cols: usize) -> [usize; 3] {
    [(cols + 1) * HIDDEN[0], (HIDDEN[0] + 1) * HIDDEN[1], HIDDEN[1] + 1]
}

/// Train from the given starting parameters. Rows are used in order, without
/// shuffling, and the last batch may be smaller. Labels are 0.0 or 1.0.
#[inline(never)]
pub fn train(
    x: &[f64],
    cols: usize,
    y: &[f64],
    start: &[f64],
    settings: Settings,
    exp: impl Fn(f64) -> f64,
    ln: impl Fn(f64) -> f64,
) -> Network {
    let counts = parameter_counts(cols);
    assert!(cols > 0 && !y.is_empty() && x.len() == y.len() * cols && settings.batch > 0);
    assert!(start.len() == counts.iter().sum::<usize>());
    let (first, rest) = start.split_at(counts[0]);
    let (second, third) = rest.split_at(counts[1]);
    let mut hidden1 = Layer::new(cols, HIDDEN[0], first);
    let mut hidden2 = Layer::new(HIDDEN[0], HIDDEN[1], second);
    let mut output = Layer::new(HIDDEN[1], 1, third);
    let (mut values1, mut errors1) = (vec![0.0; HIDDEN[0]], vec![0.0; HIDDEN[0]]);
    let (mut values2, mut errors2) = (vec![0.0; HIDDEN[1]], vec![0.0; HIDDEN[1]]);
    let mut score = [0.0];
    let mut losses = Vec::with_capacity(settings.epochs);
    for _ in 0..settings.epochs {
        let mut loss = 0.0;
        for (rows, labels) in x.chunks(settings.batch * cols).zip(y.chunks(settings.batch)) {
            for (row, &label) in rows.chunks_exact(cols).zip(labels) {
                hidden1.scores(row, &mut values1);
                relu(&mut values1);
                hidden2.scores(&values1, &mut values2);
                relu(&mut values2);
                output.scores(&values2, &mut score);

                let probability = 1.0 / (1.0 + exp(-score[0]));
                let likelihood = if label > 0.5 { probability } else { 1.0 - probability };
                loss -= ln(if likelihood < MIN_PROBABILITY { MIN_PROBABILITY } else { likelihood });

                let error = [probability - label];
                output.propagate(&error, &values2, &mut errors2);
                hidden2.propagate(&errors2, &values1, &mut errors1);
                output.accumulate(&error, &values2);
                hidden2.accumulate(&errors2, &values1);
                hidden1.accumulate(&errors1, row);
            }
            let step = settings.learning_rate / labels.len() as f64;
            for layer in [&mut hidden1, &mut hidden2, &mut output] {
                layer.update(step);
            }
        }
        losses.push(loss / y.len() as f64);
    }
    let parameters = [hidden1, hidden2, output].iter().flat_map(|l| [&l.weights[..], &l.biases[..]].concat()).collect();
    Network { parameters, losses }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn start(cols: usize) -> Vec<f64> {
        // Small, varied and reproducible.
        (0..parameter_counts(cols).iter().sum()).map(|i| ((i * 37 % 101) as f64 - 50.0) / 100.0).collect()
    }

    #[test]
    fn gradient_matches_finite_differences() {
        let (x, y) = ([0.5, -1.0, 2.0, 0.3], [1.0, 0.0]);
        let run = |from: &[f64], learning_rate| {
            train(&x, 2, &y, from, Settings { learning_rate, batch: 2, epochs: 1 }, f64::exp, f64::ln)
        };
        let from = start(2);
        let after = run(&from, 1.0).parameters;
        for at in (0..from.len()).step_by(7) {
            let shifted = |by: f64| {
                let mut moved = from.clone();
                moved[at] += by;
                run(&moved, 0.0).losses[0]
            };
            let slope = (shifted(1e-6) - shifted(-1e-6)) / 2e-6;
            assert!((from[at] - after[at] - slope).abs() < 1e-7, "parameter {at}");
        }
    }

    #[test]
    fn learns_exclusive_or() {
        let (x, y) = ([0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 0.0]);
        let settings = Settings { learning_rate: 0.1, batch: 3, epochs: 2000 };
        let losses = train(&x, 2, &y, &start(2), settings, f64::exp, f64::ln).losses;
        assert!(losses[1999] < 0.05, "loss {}", losses[1999]);
    }
}
