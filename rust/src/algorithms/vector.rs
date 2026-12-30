//! Element-wise operations and reductions over vectors.

pub struct Moments {
    pub sum: f64,
    pub mean: f64,
    pub variance: f64,
}

#[inline(never)]
pub fn add(a: &[f64], b: &[f64], out: &mut [f64]) {
    assert!(a.len() == b.len() && out.len() == a.len());
    for ((o, x), y) in out.iter_mut().zip(a).zip(b) {
        *o = x + y;
    }
}

#[inline(never)]
pub fn mul(a: &[f64], b: &[f64], out: &mut [f64]) {
    assert!(a.len() == b.len() && out.len() == a.len());
    for ((o, x), y) in out.iter_mut().zip(a).zip(b) {
        *o = x * y;
    }
}

#[inline(never)]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Sum, mean and population variance, in two passes.
#[inline(never)]
pub fn moments(a: &[f64]) -> Moments {
    assert!(!a.is_empty());
    let n = a.len() as f64;
    let sum: f64 = a.iter().sum();
    let mean = sum / n;
    let squares: f64 = a.iter().map(|x| (x - mean) * (x - mean)).sum();
    Moments { sum, mean, variance: squares / n }
}

#[inline(never)]
pub fn euclidean(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f64>().sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elementwise() {
        let mut out = [0.0; 3];
        add(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], &mut out);
        assert_eq!(out, [5.0, 7.0, 9.0]);
        mul(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], &mut out);
        assert_eq!(out, [4.0, 10.0, 18.0]);
    }

    #[test]
    fn reductions() {
        assert_eq!(dot(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]), 32.0);
        assert_eq!(euclidean(&[0.0, 0.0], &[3.0, 4.0]), 5.0);
        let m = moments(&[1.0, 2.0, 3.0, 4.0]);
        assert_eq!((m.sum, m.mean, m.variance), (10.0, 2.5, 1.25));
    }
}
