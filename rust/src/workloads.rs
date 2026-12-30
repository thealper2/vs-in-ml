//! Maps algorithm names to kernels: load inputs, measure, report.
use crate::algorithms::{
    dbscan, decision_tree, gaussian_nb, kmeans, knn, linear_regression, logistic_regression, matrix, mlp, pca, scaling,
    shared_math, vector, Descent, LinearModel,
};
use crate::data::{read_matrix, write_vector, Matrix};
use crate::harness::{measure, report, reset_peak_rss, Config, Mode, Timing};
use std::hint::black_box;
use std::time::Instant;

pub fn run(cfg: &Config) -> Result<(), String> {
    let start = Instant::now();
    let inputs = cfg.inputs.iter().map(|p| read_matrix(p)).collect::<Result<Vec<_>, _>>()?;
    let load_ns = start.elapsed().as_nanos() as u64;
    reset_peak_rss();
    if cfg.mode == Mode::Load {
        report(load_ns, &Timing::default(), &[]);
        return Ok(());
    }
    let (timing, output) = execute(cfg, &inputs)?;
    report(load_ns, &timing, &output);
    if cfg.mode == Mode::Verify {
        write_vector(&cfg.out, &output)?;
    }
    Ok(())
}

fn execute(cfg: &Config, inputs: &[Matrix]) -> Result<(Timing, Vec<f64>), String> {
    let bad_inputs = || format!("{}: wrong number or shape of inputs", cfg.algo);
    match (cfg.algo.as_str(), inputs) {
        ("noop", _) => Ok((measure(cfg, || { black_box(0u64); }), Vec::new())),
        ("moments", [a]) => {
            let mut last = [0.0; 3];
            let timing = measure(cfg, || {
                let m = vector::moments(black_box(&a.values));
                last = black_box([m.sum, m.mean, m.variance]);
            });
            Ok((timing, last.to_vec()))
        }
        ("vec_add" | "vec_mul" | "dot" | "euclidean", [a, b]) if a.values.len() == b.values.len() => {
            let (a, b) = (&a.values, &b.values);
            match cfg.algo.as_str() {
                "vec_add" => Ok(into_buffer(cfg, a.len(), |out| vector::add(black_box(a), black_box(b), out))),
                "vec_mul" => Ok(into_buffer(cfg, a.len(), |out| vector::mul(black_box(a), black_box(b), out))),
                "dot" => Ok(scalar(cfg, || vector::dot(black_box(a), black_box(b)))),
                _ => Ok(scalar(cfg, || vector::euclidean(black_box(a), black_box(b)))),
            }
        }
        ("matmul", [a, b]) if a.cols == b.rows => Ok(into_buffer(cfg, a.rows * b.cols, |out| {
            matrix::matmul(black_box(&a.values), black_box(&b.values), a.cols, b.cols, out)
        })),
        ("matvec", [a, v]) if a.cols == v.values.len() => {
            Ok(into_buffer(cfg, a.rows, |out| matrix::matvec(black_box(&a.values), black_box(&v.values), out)))
        }
        ("min_max", [x]) => {
            Ok(into_buffer(cfg, x.values.len(), |out| scaling::min_max(black_box(&x.values), x.cols, out)))
        }
        ("standardize", [x]) => {
            Ok(into_buffer(cfg, x.values.len(), |out| scaling::standardize(black_box(&x.values), x.cols, out)))
        }
        ("linreg" | "logreg" | "logreg_shared", [x, y]) if x.rows == y.values.len() => {
            let settings =
                Descent { learning_rate: cfg.param("lr")?, iterations: cfg.param("iterations")? as usize };
            let (y, cols) = (&y.values, x.cols);
            let x = &x.values;
            match cfg.algo.as_str() {
                "linreg" => {
                    Ok(model(cfg, || linear_regression::train(black_box(x), cols, black_box(y), settings)))
                }
                "logreg" => Ok(model(cfg, || {
                    logistic_regression::train(black_box(x), cols, black_box(y), settings, f64::exp, f64::ln)
                })),
                _ => Ok(model(cfg, || {
                    let (exp, ln) = (shared_math::exp, shared_math::ln);
                    logistic_regression::train(black_box(x), cols, black_box(y), settings, exp, ln)
                })),
            }
        }
        ("knn", [x, y, q]) if x.rows == y.values.len() && x.cols == q.cols => {
            let k = cfg.param("k")? as usize;
            let labels = class_labels(y);
            let mut last = Vec::new();
            let timing = measure(cfg, || {
                last = black_box(knn::classify(black_box(&x.values), x.cols, &labels, black_box(&q.values), k));
            });
            Ok((timing, last.into_iter().map(|class| class as f64).collect()))
        }
        ("kmeans", [x]) => {
            let settings = kmeans::Settings {
                clusters: cfg.param("k")? as usize,
                iterations: cfg.param("iterations")? as usize,
                tolerance: cfg.param("tolerance")?,
                seed: cfg.param("seed")? as u64,
            };
            let mut last = kmeans::Clustering::default();
            let timing = measure(cfg, || last = black_box(kmeans::cluster(black_box(&x.values), x.cols, settings)));
            let mut output = last.centroids;
            output.extend(last.labels.iter().map(|&label| label as f64));
            output.extend([last.inertia, last.iterations as f64]);
            Ok((timing, output))
        }
        ("pca", [x]) => {
            let count = cfg.param("components")? as usize;
            let mut last = pca::Pca::default();
            let timing = measure(cfg, || last = black_box(pca::fit_transform(black_box(&x.values), x.cols, count)));
            Ok((timing, [last.variances, last.components, last.projected].concat()))
        }
        ("dbscan", [x]) => {
            let (radius, min_rows) = (cfg.param("radius")?, cfg.param("min_rows")? as usize);
            let mut last = Vec::new();
            let timing =
                measure(cfg, || last = black_box(dbscan::cluster(black_box(&x.values), x.cols, radius, min_rows)));
            Ok((timing, last.iter().map(|&label| label as f64).collect()))
        }
        ("mlp" | "mlp_shared", [x, y, start]) if x.rows == y.values.len() => {
            let settings = mlp::Settings {
                learning_rate: cfg.param("lr")?,
                batch: cfg.param("batch")? as usize,
                epochs: cfg.param("epochs")? as usize,
            };
            let mut last = mlp::Network::default();
            let (labels, start) = (&y.values, &start.values);
            let timing = if cfg.algo == "mlp" {
                measure(cfg, || {
                    last = black_box(mlp::train(black_box(&x.values), x.cols, labels, start, settings, f64::exp, f64::ln))
                })
            } else {
                let (exp, ln) = (shared_math::exp, shared_math::ln);
                measure(cfg, || {
                    last = black_box(mlp::train(black_box(&x.values), x.cols, labels, start, settings, exp, ln))
                })
            };
            Ok((timing, [last.parameters, last.losses].concat()))
        }
        ("gnb", [x, y]) if x.rows == y.values.len() => {
            let labels = class_labels(y);
            let mut last = (gaussian_nb::Model::default(), Vec::new());
            let timing = measure(cfg, || {
                let model = gaussian_nb::fit(black_box(&x.values), x.cols, &labels);
                let predicted = gaussian_nb::predict(&model, black_box(&x.values), x.cols);
                last = black_box((model, predicted));
            });
            let (model, predicted) = last;
            let mut output = [model.priors, model.means, model.variances].concat();
            output.extend(predicted.iter().map(|&class| class as f64));
            Ok((timing, output))
        }
        ("tree" | "tree_shared", [x, y]) if x.rows == y.values.len() => {
            let settings = decision_tree::Settings {
                max_depth: cfg.param("depth")? as usize,
                min_leaf: cfg.param("min_leaf")? as usize,
                shared_sort: cfg.algo == "tree_shared",
            };
            let labels = class_labels(y);
            let mut last = (Vec::new(), Vec::new());
            let timing = measure(cfg, || {
                let nodes = decision_tree::fit(black_box(&x.values), x.cols, &labels, settings);
                let predicted = decision_tree::predict(&nodes, black_box(&x.values), x.cols);
                last = black_box((nodes, predicted));
            });
            let (nodes, predicted) = last;
            let mut output: Vec<f64> = nodes.iter().flat_map(|node| node.to_row()).collect();
            output.extend(predicted.iter().map(|&class| class as f64));
            Ok((timing, output))
        }
        _ => Err(bad_inputs()),
    }
}

/// Measure a kernel that fills a reused output buffer.
fn into_buffer(cfg: &Config, len: usize, mut kernel: impl FnMut(&mut [f64])) -> (Timing, Vec<f64>) {
    let mut out = vec![0.0; len];
    let timing = measure(cfg, || kernel(black_box(&mut out)));
    (timing, out)
}

/// Measure a kernel that returns one number.
fn scalar(cfg: &Config, mut kernel: impl FnMut() -> f64) -> (Timing, Vec<f64>) {
    let mut last = 0.0;
    let timing = measure(cfg, || last = black_box(kernel()));
    (timing, vec![last])
}

/// Measure a training run. The output is the weights, the bias, then the losses.
fn model(cfg: &Config, mut train: impl FnMut() -> LinearModel) -> (Timing, Vec<f64>) {
    let mut last = LinearModel::default();
    let timing = measure(cfg, || last = black_box(train()));
    let mut output = last.weights;
    output.push(last.bias);
    output.extend(last.losses);
    (timing, output)
}

/// Labels are stored as f64; convert them before timing starts.
fn class_labels(y: &Matrix) -> Vec<usize> {
    y.values.iter().map(|&label| label as usize).collect()
}
