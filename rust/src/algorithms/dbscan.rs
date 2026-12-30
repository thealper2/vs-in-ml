//! Density-based clustering (DBSCAN) with a brute-force neighbour search.

pub const NOISE: i64 = -1;
const UNVISITED: i64 = -2;

/// Label every row with its cluster number, or `NOISE`.
///
/// Rows within `radius` are neighbours, and a row is its own neighbour. A row
/// with at least `min_rows` neighbours is a core row. Clusters are numbered by
/// their first core row. A border row joins the first cluster that reaches it.
#[inline(never)]
pub fn cluster(x: &[f64], cols: usize, radius: f64, min_rows: usize) -> Vec<i64> {
    assert!(cols > 0 && x.len() % cols == 0);
    let limit = radius * radius;
    let mut labels = vec![UNVISITED; x.len() / cols];
    let mut clusters = 0;
    let mut neighbours = Vec::new();
    let mut queue = Vec::new();
    for start in 0..labels.len() {
        if labels[start] != UNVISITED {
            continue;
        }
        find_neighbours(x, cols, start, limit, &mut neighbours);
        if neighbours.len() < min_rows {
            labels[start] = NOISE;
            continue;
        }
        labels[start] = clusters;
        queue.clear();
        claim(&neighbours, clusters, &mut labels, &mut queue);
        let mut next = 0;
        while next < queue.len() {
            find_neighbours(x, cols, queue[next], limit, &mut neighbours);
            next += 1;
            if neighbours.len() >= min_rows {
                claim(&neighbours, clusters, &mut labels, &mut queue);
            }
        }
        clusters += 1;
    }
    labels
}

/// Add free rows to the cluster. Rows never searched before join the queue;
/// noise rows are already known not to be core rows.
fn claim(neighbours: &[usize], cluster: i64, labels: &mut [i64], queue: &mut Vec<usize>) {
    for &row in neighbours {
        if labels[row] == UNVISITED {
            queue.push(row);
        }
        if labels[row] < 0 {
            labels[row] = cluster;
        }
    }
}

fn find_neighbours(x: &[f64], cols: usize, center: usize, limit: f64, out: &mut Vec<usize>) {
    out.clear();
    let query = &x[center * cols..(center + 1) * cols];
    for (i, row) in x.chunks_exact(cols).enumerate() {
        let distance: f64 = row.iter().zip(query).map(|(a, b)| (a - b) * (a - b)).sum();
        if distance <= limit {
            out.push(i);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn separates_clusters_border_and_noise() {
        // 0.0 is noise at first, then becomes a border row of cluster 0.
        let x = [0.0, 1.0, 1.5, 2.0, 50.0, 10.0, 10.5, 11.0];
        assert_eq!(cluster(&x, 1, 1.0, 3), [0, 0, 0, 0, NOISE, 1, 1, 1]);
    }

    #[test]
    fn border_row_joins_the_first_cluster() {
        // 2.0 is within reach of a core row on each side but is not one itself.
        let x = [0.0, 0.5, 1.0, 2.0, 3.0, 3.5, 4.0];
        assert_eq!(cluster(&x, 1, 1.0, 4), [0, 0, 0, 0, 1, 1, 1]);
    }
}
