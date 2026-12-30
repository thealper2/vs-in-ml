//! Binary classification tree with Gini impurity.

#[derive(Clone, Copy)]
pub struct Settings {
    pub max_depth: usize,
    /// Smallest number of rows allowed on either side of a split.
    pub min_leaf: usize,
    /// Control: use the merge sort shared by all three languages.
    pub shared_sort: bool,
}

/// Nodes live in one vector and point to their children by index. Node 0 is
/// the root. Rows with `value <= threshold` go left.
#[derive(Clone, Copy)]
pub enum Node {
    Leaf { class: usize },
    Split { feature: usize, threshold: f64, left: usize, right: usize },
}

impl Node {
    /// Feature (-1 for a leaf), threshold, left, right, class.
    pub fn to_row(self) -> [f64; 5] {
        match self {
            Node::Leaf { class } => [-1.0, 0.0, 0.0, 0.0, class as f64],
            Node::Split { feature, threshold, left, right } => {
                [feature as f64, threshold, left as f64, right as f64, 0.0]
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Sample {
    value: f64,
    label: usize,
}

struct Builder<'a> {
    x: &'a [f64],
    cols: usize,
    labels: &'a [usize],
    settings: Settings,
    nodes: Vec<Node>,
}

/// Labels must be 0 or 1.
#[inline(never)]
pub fn fit(x: &[f64], cols: usize, labels: &[usize], settings: Settings) -> Vec<Node> {
    assert!(cols > 0 && !labels.is_empty() && x.len() == labels.len() * cols && settings.min_leaf > 0);
    let mut builder = Builder { x, cols, labels, settings, nodes: Vec::new() };
    let rows: Vec<usize> = (0..labels.len()).collect();
    builder.grow(&rows, 0);
    builder.nodes
}

/// Impurity of `n` rows of which `ones` have label 1.
fn gini(ones: usize, n: usize) -> f64 {
    let p = ones as f64 / n as f64;
    1.0 - p * p - (1.0 - p) * (1.0 - p)
}

impl Builder<'_> {
    /// Add the subtree for `rows` and return its node index.
    fn grow(&mut self, rows: &[usize], depth: usize) -> usize {
        let ones: usize = rows.iter().map(|&row| self.labels[row]).sum();
        let id = self.nodes.len();
        self.nodes.push(Node::Leaf { class: usize::from(ones * 2 > rows.len()) });
        if depth == self.settings.max_depth || ones == 0 || ones == rows.len() {
            return id;
        }
        if let Some((feature, threshold)) = self.best_split(rows, ones) {
            let (left_rows, right_rows): (Vec<usize>, Vec<usize>) =
                rows.iter().partition(|&&row| self.x[row * self.cols + feature] <= threshold);
            let left = self.grow(&left_rows, depth + 1);
            let right = self.grow(&right_rows, depth + 1);
            self.nodes[id] = Node::Split { feature, threshold, left, right };
        }
        id
    }

    /// The split with the lowest weighted impurity, if any improves on the
    /// node. Ties prefer the lower feature, then the lower threshold.
    fn best_split(&self, rows: &[usize], ones: usize) -> Option<(usize, f64)> {
        let n = rows.len();
        let min_leaf = self.settings.min_leaf;
        let mut lowest = gini(ones, n);
        let mut best = None;
        let mut samples = Vec::with_capacity(n);
        for feature in 0..self.cols {
            samples.clear();
            samples.extend(
                rows.iter().map(|&row| Sample { value: self.x[row * self.cols + feature], label: self.labels[row] }),
            );
            if self.settings.shared_sort {
                merge_sort(&mut samples);
            } else {
                samples.sort_by(|a, b| a.value.total_cmp(&b.value));
            }
            let mut left_ones = 0;
            for i in 1..n {
                let (previous, current) = (samples[i - 1], samples[i]);
                left_ones += previous.label;
                if i < min_leaf || n - i < min_leaf || previous.value == current.value {
                    continue;
                }
                let left = i as f64 * gini(left_ones, i);
                let right = (n - i) as f64 * gini(ones - left_ones, n - i);
                let impurity = (left + right) / n as f64;
                if impurity < lowest {
                    lowest = impurity;
                    let middle = 0.5 * (previous.value + current.value);
                    // Rounding could reach the upper value and misplace its row.
                    best = Some((feature, if middle < current.value { middle } else { previous.value }));
                }
            }
        }
        best
    }
}

/// Bottom-up stable merge sort by value.
fn merge_sort(samples: &mut Vec<Sample>) {
    let n = samples.len();
    let mut merged = samples.clone();
    let mut width = 1;
    while width < n {
        let mut start = 0;
        while start < n {
            let middle = (start + width).min(n);
            let end = (start + 2 * width).min(n);
            let (mut a, mut b) = (start, middle);
            for slot in &mut merged[start..end] {
                if a < middle && (b == end || samples[a].value <= samples[b].value) {
                    *slot = samples[a];
                    a += 1;
                } else {
                    *slot = samples[b];
                    b += 1;
                }
            }
            start = end;
        }
        std::mem::swap(samples, &mut merged);
        width *= 2;
    }
}

#[inline(never)]
pub fn predict(nodes: &[Node], x: &[f64], cols: usize) -> Vec<usize> {
    assert!(cols > 0 && x.len() % cols == 0);
    x.chunks_exact(cols)
        .map(|row| {
            let mut at = 0;
            loop {
                match nodes[at] {
                    Node::Leaf { class } => return class,
                    Node::Split { feature, threshold, left, right } => {
                        at = if row[feature] <= threshold { left } else { right };
                    }
                }
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const SETTINGS: Settings = Settings { max_depth: 3, min_leaf: 1, shared_sort: false };

    #[test]
    fn learns_nested_thresholds() {
        // Label 1 only when the first feature is high and the second is low.
        let x = [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.2, 0.0, 0.3];
        let labels = [0, 0, 1, 0, 1, 0];
        for shared_sort in [false, true] {
            let nodes = fit(&x, 2, &labels, Settings { shared_sort, ..SETTINGS });
            assert_eq!(nodes.len(), 5);
            assert_eq!(nodes[0].to_row(), [0.0, 0.5, 1.0, 2.0, 0.0]);
            assert_eq!(predict(&nodes, &x, 2), labels);
        }
    }

    #[test]
    fn respects_limits() {
        let x = [0.0, 1.0, 2.0, 3.0];
        let stump = |settings| fit(&x, 1, &[0, 1, 1, 1], settings).len();
        assert_eq!(stump(SETTINGS), 3);
        assert_eq!(stump(Settings { max_depth: 0, ..SETTINGS }), 1);
        assert_eq!(stump(Settings { min_leaf: 3, ..SETTINGS }), 1);
    }

    #[test]
    fn merge_sort_orders_every_length() {
        for n in 0..40u64 {
            let mut samples: Vec<Sample> =
                (0..n).map(|i| Sample { value: (i * 7919 % 13) as f64, label: i as usize }).collect();
            merge_sort(&mut samples);
            assert!(samples.windows(2).all(|p| (p[0].value, p[0].label) < (p[1].value, p[1].label)));
        }
    }
}
