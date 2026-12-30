//! Dense matrix products over flat row-major storage.

/// `out = a * b` with the i-k-j loop order. `a` is n x m, `b` is m x p.
#[inline(never)]
pub fn matmul(a: &[f64], b: &[f64], m: usize, p: usize, out: &mut [f64]) {
    assert!(m > 0 && p > 0 && b.len() == m * p && a.len() / m * p == out.len());
    for (a_row, out_row) in a.chunks_exact(m).zip(out.chunks_exact_mut(p)) {
        out_row.fill(0.0);
        for (x, b_row) in a_row.iter().zip(b.chunks_exact(p)) {
            for (o, y) in out_row.iter_mut().zip(b_row) {
                *o += x * y;
            }
        }
    }
}

/// `out = a * v` where `a` has `v.len()` columns.
#[inline(never)]
pub fn matvec(a: &[f64], v: &[f64], out: &mut [f64]) {
    assert!(!v.is_empty() && a.len() == out.len() * v.len());
    for (row, o) in a.chunks_exact(v.len()).zip(out) {
        *o = row.iter().zip(v).map(|(x, y)| x * y).sum();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rectangular_product() {
        let mut out = [9.0; 4];
        matmul(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[7.0, 8.0, 9.0, 10.0, 11.0, 12.0], 3, 2, &mut out);
        assert_eq!(out, [58.0, 64.0, 139.0, 154.0]);
    }

    #[test]
    fn matrix_vector() {
        let mut out = [0.0; 2];
        matvec(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[1.0, 0.0, -1.0], &mut out);
        assert_eq!(out, [-2.0, -2.0]);
    }
}
