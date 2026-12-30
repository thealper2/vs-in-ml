# Blood vs Rust vs Python: machine learning benchmark

Machine learning algorithms written from scratch in three languages and timed on one CPU core.

**Status:** Nine numerical operations and nine algorithms are implemented and verified: linear regression, logistic regression, KNN, K-means, Gaussian naive Bayes, decision tree, PCA, DBSCAN and a small neural network. The final measurements of these idiomatic versions are done. Optimised versions and a rerun from a fresh copy are not.

**Start with [docs/report.md](docs/report.md)**: the findings, with charts. [docs/results.md](docs/results.md) has the detailed tables and investigations.

| Read | For |
|---|---|
| [docs/implementation-plan.md](docs/implementation-plan.md) | Goals, fairness problems, steps |
| [docs/methodology.md](docs/methodology.md) | How measurements are taken |
| [docs/algorithms.md](docs/algorithms.md) | Definitions and language differences |
| [docs/environment.md](docs/environment.md) | Hardware and tool versions |

## Reproduce

Needs Linux x86-64 with AVX2, Blood 0.0.27, Clang, Python 3.12, and Rust 1.101.0 (as `stable`) plus 1.81.0.

```bash
sh scripts/run_all.sh my-run
```

The CPU numbers used for pinning are set in `scripts/process.py`.
