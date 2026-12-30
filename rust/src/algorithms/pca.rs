//! Principal component analysis: covariance matrix, then cyclic Jacobi.
use super::{add_scaled, dot};

/// Sweeps stop once the squared off-diagonal part is this small relative to
/// the squared size of the whole matrix.
const CONVERGED: f64 = 1e-24;
const MAX_SWEEPS: usize = 50;

/// `components` has one unit vector per row, largest variance first.
/// `projected` is row-major with one column per component.
#[derive(Default)]
pub struct Pca {
    pub variances: Vec<f64>,
    pub components: Vec<f64>,
    pub projected: Vec<f64>,
}

/// Find the `count` directions of largest variance and project every row.
///
/// Each component's largest entry by magnitude (the first, if tied) is
/// positive. Equal variances keep the order in which Jacobi leaves them.
#[inline(never)]
pub fn fit_transform(x: &[f64], cols: usize, count: usize) -> Pca {
    assert!(cols > 0 && !x.is_empty() && x.len() % cols == 0 && count <= cols);
    let means = column_means(x, cols);
    let mut matrix = covariance(x, cols, &means);
    let vectors = diagonalise(&mut matrix, cols);

    let mut order: Vec<usize> = Vec::with_capacity(cols);
    for i in 0..cols {
        let at = order.iter().position(|&j| matrix[i * cols + i] > matrix[j * cols + j]);
        order.insert(at.unwrap_or(order.len()), i);
    }
    let mut variances = Vec::with_capacity(count);
    let mut components = Vec::with_capacity(count * cols);
    for &i in &order[..count] {
        variances.push(matrix[i * cols + i]);
        let vector = &vectors[i * cols..(i + 1) * cols];
        let mut largest = 0.0f64;
        for &v in vector {
            if v.abs() > largest.abs() {
                largest = v;
            }
        }
        components.extend(vector.iter().map(|&v| if largest < 0.0 { -v } else { v }));
    }

    let mut projected = Vec::with_capacity(x.len() / cols * count);
    let mut centered = vec![0.0; cols];
    for row in x.chunks_exact(cols) {
        center(row, &means, &mut centered);
        projected.extend(components.chunks_exact(cols).map(|component| dot(&centered, component)));
    }
    Pca { variances, components, projected }
}

fn column_means(x: &[f64], cols: usize) -> Vec<f64> {
    let mut means = vec![0.0; cols];
    for row in x.chunks_exact(cols) {
        for (m, v) in means.iter_mut().zip(row) {
            *m += v;
        }
    }
    let n = (x.len() / cols) as f64;
    for m in &mut means {
        *m /= n;
    }
    means
}

fn center(row: &[f64], means: &[f64], out: &mut [f64]) {
    for ((o, v), m) in out.iter_mut().zip(row).zip(means) {
        *o = v - m;
    }
}

/// Population covariance. Only the upper triangle is summed, then mirrored.
fn covariance(x: &[f64], cols: usize, means: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; cols * cols];
    let mut centered = vec![0.0; cols];
    for row in x.chunks_exact(cols) {
        center(row, means, &mut centered);
        for i in 0..cols {
            add_scaled(centered[i], &centered[i..], &mut out[i * cols + i..(i + 1) * cols]);
        }
    }
    let n = (x.len() / cols) as f64;
    for i in 0..cols {
        for j in i..cols {
            let value = out[i * cols + j] / n;
            out[i * cols + j] = value;
            out[j * cols + i] = value;
        }
    }
    out
}

/// Turn the symmetric matrix `a` into a diagonal one by cyclic Jacobi
/// rotations. Returns the eigenvectors, one per row.
fn diagonalise(a: &mut [f64], n: usize) -> Vec<f64> {
    let mut vectors = vec![0.0; n * n];
    for i in 0..n {
        vectors[i * n + i] = 1.0;
    }
    let limit = CONVERGED * dot(a, a);
    for _ in 0..MAX_SWEEPS {
        let mut off = 0.0;
        for p in 0..n {
            for q in p + 1..n {
                off += a[p * n + q] * a[p * n + q];
            }
        }
        if off <= limit {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                rotate(a, &mut vectors, n, p, q);
            }
        }
    }
    vectors
}

/// One Jacobi rotation that makes `a[p][q]` zero.
fn rotate(a: &mut [f64], vectors: &mut [f64], n: usize, p: usize, q: usize) {
    let apq = a[p * n + q];
    if apq == 0.0 {
        return;
    }
    let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
    let size = 1.0 / (theta.abs() + (theta * theta + 1.0).sqrt());
    let t = if theta < 0.0 { -size } else { size };
    let c = 1.0 / (t * t + 1.0).sqrt();
    let s = t * c;
    for k in 0..n {
        let (kp, kq) = (a[k * n + p], a[k * n + q]);
        a[k * n + p] = c * kp - s * kq;
        a[k * n + q] = s * kp + c * kq;
    }
    for m in [a, vectors] {
        for k in 0..n {
            let (pk, qk) = (m[p * n + k], m[q * n + k]);
            m[p * n + k] = c * pk - s * qk;
            m[q * n + k] = s * pk + c * qk;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-14
    }

    #[test]
    fn diagonalises_a_known_matrix() {
        let mut a = [2.0, 1.0, 1.0, 2.0];
        let vectors = diagonalise(&mut a, 2);
        assert!(close(a[0], 1.0) && close(a[3], 3.0) && close(a[1], 0.0));
        let half = 0.5f64.sqrt();
        assert!(close(vectors[0], half) && close(vectors[1], -half));
        assert!(close(vectors[2], half) && close(vectors[3], half));
    }

    #[test]
    fn finds_the_main_direction() {
        // Points on the line y = -2x, away from the origin.
        let x = [1.0, 8.0, 2.0, 6.0, 3.0, 4.0, 4.0, 2.0];
        let found = fit_transform(&x, 2, 2);
        assert!(close(found.variances[0], 6.25) && close(found.variances[1], 0.0));
        let unit = 1.0 / 5f64.sqrt();
        assert!(close(found.components[0], -unit) && close(found.components[1], 2.0 * unit));
        assert!(close(found.projected[0], 1.5 * 5f64.sqrt()) && close(found.projected[1], 0.0));
    }
}
