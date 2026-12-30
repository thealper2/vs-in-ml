//! Binary logistic regression fitted by full-batch gradient descent.
use super::{Descent, LinearModel};

/// Keeps probabilities away from 0 and 1, where the loss is infinite.
const MIN_PROBABILITY: f64 = 1e-15;

/// Minimise the binary cross-entropy, starting from zero weights. Labels are
/// 0.0 or 1.0. `exp` and `ln` are parameters so a control can replace them.
#[inline(never)]
pub fn train(
    x: &[f64],
    cols: usize,
    y: &[f64],
    settings: Descent,
    exp: impl Fn(f64) -> f64,
    ln: impl Fn(f64) -> f64,
) -> LinearModel {
    assert!(cols > 0 && !y.is_empty() && x.len() == y.len() * cols);
    let n = y.len() as f64;
    let step = settings.learning_rate / n;
    let mut weights = vec![0.0; cols];
    let mut bias = 0.0;
    let mut losses = Vec::with_capacity(settings.iterations);
    for _ in 0..settings.iterations {
        let mut gradient = vec![0.0; cols];
        let mut bias_gradient = 0.0;
        let mut loss = 0.0;
        for (row, &label) in x.chunks_exact(cols).zip(y) {
            let score = row.iter().zip(&weights).map(|(v, w)| v * w).sum::<f64>() + bias;
            let probability = 1.0 / (1.0 + exp(-score));
            let likelihood = if label > 0.5 { probability } else { 1.0 - probability };
            loss -= ln(if likelihood < MIN_PROBABILITY { MIN_PROBABILITY } else { likelihood });
            let error = probability - label;
            bias_gradient += error;
            for (g, v) in gradient.iter_mut().zip(row) {
                *g += error * v;
            }
        }
        for (w, g) in weights.iter_mut().zip(&gradient) {
            *w -= step * g;
        }
        bias -= step * bias_gradient;
        losses.push(loss / n);
    }
    LinearModel { weights, bias, losses }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algorithms::shared_math;

    #[test]
    fn separates_two_groups() {
        let x = [-2.0, -1.0, 1.0, 2.0];
        let y = [0.0, 0.0, 1.0, 1.0];
        let settings = Descent { learning_rate: 0.5, iterations: 200 };
        for model in [
            train(&x, 1, &y, settings, f64::exp, f64::ln),
            train(&x, 1, &y, settings, shared_math::exp, shared_math::ln),
        ] {
            assert!((model.losses[0] - 2f64.ln()).abs() < 1e-15);
            assert!(model.losses.windows(2).all(|pair| pair[1] < pair[0]));
            assert!(model.weights[0] > 1.0 && model.bias.abs() < 1e-12);
        }
    }
}
