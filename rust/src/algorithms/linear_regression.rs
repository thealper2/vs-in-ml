//! Ordinary least squares fitted by full-batch gradient descent.
use super::{Descent, LinearModel};

/// Minimise the mean squared error, starting from zero weights.
/// `x` is row-major with `cols` columns and one row per target.
#[inline(never)]
pub fn train(x: &[f64], cols: usize, y: &[f64], settings: Descent) -> LinearModel {
    assert!(cols > 0 && !y.is_empty() && x.len() == y.len() * cols);
    let n = y.len() as f64;
    let step = settings.learning_rate * 2.0 / n;
    let mut weights = vec![0.0; cols];
    let mut bias = 0.0;
    let mut losses = Vec::with_capacity(settings.iterations);
    for _ in 0..settings.iterations {
        let mut gradient = vec![0.0; cols];
        let mut bias_gradient = 0.0;
        let mut loss = 0.0;
        for (row, target) in x.chunks_exact(cols).zip(y) {
            let predicted = row.iter().zip(&weights).map(|(v, w)| v * w).sum::<f64>() + bias;
            let error = predicted - target;
            loss += error * error;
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

    #[test]
    fn recovers_an_exact_line() {
        let x = [-1.0, 0.0, 1.0, 2.0];
        let y = [-1.0, 1.0, 3.0, 5.0];
        let model = train(&x, 1, &y, Descent { learning_rate: 0.1, iterations: 500 });
        assert!((model.weights[0] - 2.0).abs() < 1e-9 && (model.bias - 1.0).abs() < 1e-9);
        assert_eq!(model.losses[0], 9.0);
        assert!(model.losses.windows(2).all(|pair| pair[1] <= pair[0]));
    }
}
