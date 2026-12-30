//! Gaussian naive Bayes classification.
use std::f64::consts::TAU;

/// Added to every variance, so constant features cannot divide by zero.
const SMOOTHING: f64 = 1e-9;

/// `means` and `variances` are row-major with one row per class.
#[derive(Default)]
pub struct Model {
    pub priors: Vec<f64>,
    pub means: Vec<f64>,
    pub variances: Vec<f64>,
}

/// Estimate the class priors and the mean and variance of every feature.
/// Every class from 0 to the largest label must occur.
#[inline(never)]
pub fn fit(x: &[f64], cols: usize, labels: &[usize]) -> Model {
    assert!(cols > 0 && !labels.is_empty() && x.len() == labels.len() * cols);
    let classes = labels.iter().max().map_or(0, |c| c + 1);
    let mut counts = vec![0usize; classes];
    let mut means = vec![0.0; classes * cols];
    for (row, &label) in x.chunks_exact(cols).zip(labels) {
        counts[label] += 1;
        for (m, v) in means[label * cols..(label + 1) * cols].iter_mut().zip(row) {
            *m += v;
        }
    }
    assert!(counts.iter().all(|&count| count > 0), "every class needs a row");
    for (class_means, &count) in means.chunks_exact_mut(cols).zip(&counts) {
        for m in class_means {
            *m /= count as f64;
        }
    }
    let mut variances = vec![0.0; classes * cols];
    for (row, &label) in x.chunks_exact(cols).zip(labels) {
        let span = label * cols..(label + 1) * cols;
        for ((s, v), m) in variances[span.clone()].iter_mut().zip(row).zip(&means[span]) {
            *s += (v - m) * (v - m);
        }
    }
    for (class_variances, &count) in variances.chunks_exact_mut(cols).zip(&counts) {
        for s in class_variances {
            *s = *s / count as f64 + SMOOTHING;
        }
    }
    let priors = counts.iter().map(|&count| count as f64 / labels.len() as f64).collect();
    Model { priors, means, variances }
}

/// The class with the highest log probability for every row. Ties prefer the
/// smaller class.
#[inline(never)]
pub fn predict(model: &Model, x: &[f64], cols: usize) -> Vec<usize> {
    assert!(cols > 0 && x.len() % cols == 0 && model.means.len() == model.priors.len() * cols);
    // The part of each log density that does not depend on the row.
    let constants: Vec<f64> = model
        .priors
        .iter()
        .zip(model.variances.chunks_exact(cols))
        .map(|(prior, variances)| {
            let spread: f64 = variances.iter().map(|variance| (TAU * variance).ln()).sum();
            prior.ln() - 0.5 * spread
        })
        .collect();
    x.chunks_exact(cols)
        .map(|row| {
            let mut best = 0;
            let mut best_score = f64::NEG_INFINITY;
            let classes = model.means.chunks_exact(cols).zip(model.variances.chunks_exact(cols));
            for (class, ((means, variances), constant)) in classes.zip(&constants).enumerate() {
                let distance: f64 =
                    row.iter().zip(means).zip(variances).map(|((v, m), s)| (v - m) * (v - m) / s).sum();
                let score = constant - 0.5 * distance;
                if score > best_score {
                    best = class;
                    best_score = score;
                }
            }
            best
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn estimates_and_classifies() {
        let x = [0.0, 2.0, 10.0, 14.0, 12.0, 12.0];
        let labels = [0, 0, 1, 1, 1, 1];
        let model = fit(&x, 1, &labels);
        assert_eq!(model.priors, [2.0 / 6.0, 4.0 / 6.0]);
        assert_eq!(model.means, [1.0, 12.0]);
        assert_eq!(model.variances, [1.0 + SMOOTHING, 2.0 + SMOOTHING]);
        assert_eq!(predict(&model, &[-1.0, 3.0, 9.0], 1), [0, 0, 1]);
    }
}
