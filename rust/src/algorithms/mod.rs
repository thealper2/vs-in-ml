pub mod dbscan;
pub mod decision_tree;
pub mod gaussian_nb;
pub mod kmeans;
pub mod knn;
pub mod linear_regression;
pub mod logistic_regression;
pub mod matrix;
pub mod mlp;
pub mod pca;
pub mod scaling;
pub mod shared_math;
pub mod vector;

/// Settings for full-batch gradient descent.
#[derive(Clone, Copy)]
pub struct Descent {
    pub learning_rate: f64,
    pub iterations: usize,
}

/// A fitted linear model. `losses[i]` is the loss before update `i`.
#[derive(Default)]
pub struct LinearModel {
    pub weights: Vec<f64>,
    pub bias: f64,
    pub losses: Vec<f64>,
}

/// Sum of products, left to right.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0.0, |sum, (x, y)| sum + x * y)
}

/// `out += factor * row`
fn add_scaled(factor: f64, row: &[f64], out: &mut [f64]) {
    for (o, v) in out.iter_mut().zip(row) {
        *o += factor * v;
    }
}
