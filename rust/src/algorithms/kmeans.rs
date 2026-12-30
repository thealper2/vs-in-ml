//! K-means clustering (Lloyd's algorithm).

#[derive(Clone, Copy)]
pub struct Settings {
    pub clusters: usize,
    pub iterations: usize,
    /// Stop once no centroid moves further than this, as a squared distance.
    /// A negative value always runs every iteration.
    pub tolerance: f64,
    pub seed: u64,
}

/// `labels` and `inertia` come from the last assignment, before the final
/// centroid update.
#[derive(Default)]
pub struct Clustering {
    pub centroids: Vec<f64>,
    pub labels: Vec<usize>,
    pub inertia: f64,
    pub iterations: usize,
}

/// SplitMix64, written the same way in all three languages.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// Start from distinct random rows.
fn initial_centroids(x: &[f64], cols: usize, settings: Settings) -> Vec<f64> {
    let rows = (x.len() / cols) as u64;
    let mut random = SplitMix64(settings.seed);
    let mut chosen: Vec<usize> = Vec::with_capacity(settings.clusters);
    while chosen.len() < settings.clusters {
        let row = (random.next() % rows) as usize;
        if !chosen.contains(&row) {
            chosen.push(row);
        }
    }
    chosen.iter().flat_map(|row| &x[row * cols..(row + 1) * cols]).copied().collect()
}

/// Equal distances prefer the lower cluster number. A cluster that loses all
/// its rows keeps its centroid.
#[inline(never)]
pub fn cluster(x: &[f64], cols: usize, settings: Settings) -> Clustering {
    let k = settings.clusters;
    assert!(cols > 0 && x.len() % cols == 0 && k > 0 && k <= x.len() / cols);
    let mut centroids = initial_centroids(x, cols, settings);
    let mut labels = vec![0; x.len() / cols];
    let mut inertia = 0.0;
    let mut iterations = 0;
    while iterations < settings.iterations {
        iterations += 1;
        let mut sums = vec![0.0; k * cols];
        let mut counts = vec![0usize; k];
        inertia = 0.0;
        for (row, label) in x.chunks_exact(cols).zip(&mut labels) {
            let mut best = 0;
            let mut best_distance = f64::INFINITY;
            for (c, centroid) in centroids.chunks_exact(cols).enumerate() {
                let distance: f64 = row.iter().zip(centroid).map(|(a, b)| (a - b) * (a - b)).sum();
                if distance < best_distance {
                    best = c;
                    best_distance = distance;
                }
            }
            *label = best;
            inertia += best_distance;
            counts[best] += 1;
            for (s, v) in sums[best * cols..(best + 1) * cols].iter_mut().zip(row) {
                *s += v;
            }
        }
        let mut largest_move = 0.0;
        for ((centroid, sum), &count) in
            centroids.chunks_exact_mut(cols).zip(sums.chunks_exact(cols)).zip(&counts)
        {
            if count == 0 {
                continue;
            }
            let mut moved = 0.0;
            for (c, s) in centroid.iter_mut().zip(sum) {
                let next = s / count as f64;
                moved += (next - *c) * (next - *c);
                *c = next;
            }
            if moved > largest_move {
                largest_move = moved;
            }
        }
        if largest_move <= settings.tolerance {
            break;
        }
    }
    Clustering { centroids, labels, inertia, iterations }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generator_matches_the_published_sequence() {
        let mut random = SplitMix64(1234567);
        assert_eq!(random.next(), 6457827717110365317);
        assert_eq!(random.next(), 3203168211198807973);
    }

    #[test]
    fn finds_two_separate_groups_and_stops() {
        let x = [0.0, 1.0, 2.0, 100.0, 101.0, 102.0];
        let settings = Settings { clusters: 2, iterations: 50, tolerance: 0.0, seed: 42 };
        let found = cluster(&x, 1, settings);
        let mut centers = found.centroids.clone();
        centers.sort_by(f64::total_cmp);
        assert_eq!(centers, [1.0, 101.0]);
        assert_eq!(found.inertia, 4.0);
        assert!(found.iterations < 50);
        assert!(found.labels[0] == found.labels[2] && found.labels[0] != found.labels[3]);
    }
}
