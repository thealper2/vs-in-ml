//! Column-wise feature scaling over flat row-major storage.

/// Scale each column to [0, 1]. Constant columns become 0.
#[inline(never)]
pub fn min_max(x: &[f64], cols: usize, out: &mut [f64]) {
    assert!(cols > 0 && x.len() >= cols && x.len() == out.len());
    let mut low = x[..cols].to_vec();
    let mut high = low.clone();
    for row in x.chunks_exact(cols) {
        for ((v, lo), hi) in row.iter().zip(&mut low).zip(&mut high) {
            if *v < *lo {
                *lo = *v;
            }
            if *v > *hi {
                *hi = *v;
            }
        }
    }
    let range: Vec<f64> = low.iter().zip(&high).map(|(lo, hi)| if hi > lo { hi - lo } else { 1.0 }).collect();
    for (row, out_row) in x.chunks_exact(cols).zip(out.chunks_exact_mut(cols)) {
        for (((o, v), lo), r) in out_row.iter_mut().zip(row).zip(&low).zip(&range) {
            *o = (v - lo) / r;
        }
    }
}

/// Shift each column to mean 0 and population standard deviation 1.
/// Constant columns become 0.
#[inline(never)]
pub fn standardize(x: &[f64], cols: usize, out: &mut [f64]) {
    assert!(cols > 0 && x.len() >= cols && x.len() == out.len());
    let n = (x.len() / cols) as f64;
    let mut mean = vec![0.0; cols];
    for row in x.chunks_exact(cols) {
        for (m, v) in mean.iter_mut().zip(row) {
            *m += v;
        }
    }
    for m in &mut mean {
        *m /= n;
    }
    let mut scale = vec![0.0; cols];
    for row in x.chunks_exact(cols) {
        for ((s, v), m) in scale.iter_mut().zip(row).zip(&mean) {
            *s += (v - m) * (v - m);
        }
    }
    for s in &mut scale {
        let deviation = (*s / n).sqrt();
        *s = if deviation > 0.0 { deviation } else { 1.0 };
    }
    for (row, out_row) in x.chunks_exact(cols).zip(out.chunks_exact_mut(cols)) {
        for (((o, v), m), s) in out_row.iter_mut().zip(row).zip(&mean).zip(&scale) {
            *o = (v - m) / s;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const X: [f64; 6] = [1.0, 7.0, 3.0, 7.0, 5.0, 7.0];

    #[test]
    fn min_max_with_constant_column() {
        let mut out = [9.0; 6];
        min_max(&X, 2, &mut out);
        assert_eq!(out, [0.0, 0.0, 0.5, 0.0, 1.0, 0.0]);
    }

    #[test]
    fn standardize_with_constant_column() {
        let mut out = [9.0; 6];
        standardize(&X, 2, &mut out);
        let unit = 2.0 / (8.0f64 / 3.0).sqrt();
        assert_eq!(out, [-unit, 0.0, 0.0, 0.0, unit, 0.0]);
    }
}
