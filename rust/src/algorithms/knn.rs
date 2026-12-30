//! Brute-force k-nearest-neighbour classification.

/// Predict a class for every query row.
///
/// Rows are ranked by squared Euclidean distance, which gives the same order
/// as the distance itself. Equal distances prefer the earlier training row;
/// equal votes prefer the smaller class.
#[inline(never)]
pub fn classify(x: &[f64], cols: usize, labels: &[usize], queries: &[f64], k: usize) -> Vec<usize> {
    assert!(cols > 0 && x.len() == labels.len() * cols && queries.len() % cols == 0);
    assert!(k > 0 && k <= labels.len());
    let classes = labels.iter().max().map_or(0, |c| c + 1);
    queries
        .chunks_exact(cols)
        .map(|query| {
            // The k best rows so far, nearest first.
            let mut nearest = vec![(f64::INFINITY, 0); k];
            for (row, &label) in x.chunks_exact(cols).zip(labels) {
                let distance: f64 = row.iter().zip(query).map(|(a, b)| (a - b) * (a - b)).sum();
                if distance < nearest[k - 1].0 {
                    let mut at = k - 1;
                    while at > 0 && distance < nearest[at - 1].0 {
                        nearest[at] = nearest[at - 1];
                        at -= 1;
                    }
                    nearest[at] = (distance, label);
                }
            }
            let mut votes = vec![0; classes];
            for (_, label) in nearest {
                votes[label] += 1;
            }
            let mut best = 0;
            for class in 1..classes {
                if votes[class] > votes[best] {
                    best = class;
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
    fn majority_and_tie_rules() {
        let x = [0.0, 1.0, 2.0, 10.0, 11.0];
        let labels = [0, 0, 1, 1, 1];
        assert_eq!(classify(&x, 1, &labels, &[0.4, 10.6], 3), [0, 1]);
        // Rows 0 and 2 are equally far from 1.0; the vote is a tie at k = 2.
        assert_eq!(classify(&[0.0, 2.0], 1, &[1, 0], &[1.0], 1), [1]);
        assert_eq!(classify(&[0.0, 2.0], 1, &[1, 0], &[1.0], 2), [0]);
    }
}
