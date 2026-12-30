"""Draw the report figures into results/figures/ (needs Matplotlib).

Reads results/processed/combined.csv, written by combine.py, and results/raw/hints.json.
"""
import csv
import json
import math
import pathlib
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter, NullLocator  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIGURES = ROOT / "results/figures"
COLORS = {"blood": "#257de0", "rust": "#f47230", "python": "#00b894"}
MARKERS = {"blood": "o", "rust": "s", "python": "D"}
NAMES = {"blood": "Blood", "rust": "Rust", "python": "Python"}
INK, MUTED, GRID, NEUTRAL = "#191919", "#666666", "#e4e4e4", "#a8a8a8"
LABELS = {
    "vec_add": "Vector add", "vec_mul": "Vector multiply", "matmul": "Matrix × matrix", "dot": "Dot product",
    "euclidean": "Euclidean distance", "moments": "Mean and variance", "matvec": "Matrix × vector",
    "min_max": "Min-max scaling", "standardize": "Standardization", "linreg": "Linear regression",
    "logreg": "Logistic regression", "logreg_shared": "Logistic, shared exp/ln", "gnb": "Naive Bayes",
    "pca": "PCA", "mlp": "Neural network", "mlp_shared": "Network, shared exp/ln", "knn": "KNN",
    "kmeans": "K-means", "dbscan": "DBSCAN", "tree": "Decision tree", "tree_shared": "Tree, shared sort",
}
NOTE = "Single thread, Ryzen 7 260 under WSL2."

plt.rcParams.update({
    "font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
    "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "ytick.major.size": 0,
    "xtick.major.size": 0, "legend.frameon": False, "savefig.dpi": 200, "savefig.facecolor": "white",
})


def load():
    with open(ROOT / "results/processed/combined.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    groups = {}
    for row in rows:
        groups.setdefault(row["algorithm"], []).append(row)
    return rows, groups


def num(row, field):
    return float(row[field])


def size(row):
    samples, features = int(row["samples"]), int(row["features"])
    return f"{samples:,}" if features == 1 else f"{samples:,} × {features}"


def times(value, _=None):
    """1500000 ns -> 1.5 ms"""
    for unit, scale in (("s", 1e9), ("ms", 1e6), ("µs", 1e3)):
        if value >= scale:
            return f"{value / scale:g} {unit}"
    return f"{value:g} ns"


def count(value, _=None):
    for unit, scale in (("M", 1e6), ("k", 1e3)):
        if value >= scale:
            return f"{value / scale:g}{unit}"
    return f"{value:g}"


def factor(value, _=None):
    return f"{value:g}×"


def legend(fig, entries, y):
    """entries: (label, colour, marker)"""
    handles = [Line2D([], [], color=c, marker=m, linestyle="", markersize=7, label=label) for label, c, m in entries]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, y), ncols=len(handles), fontsize=9,
               handletextpad=0.2, columnspacing=1.4)


def finish(fig, name, title, subtitle, note=NOTE):
    height = fig.get_figheight()
    fig.text(0.012, 1 - 0.12 / height, title, fontsize=13, fontweight="bold", va="top")
    fig.text(0.012, 1 - 0.40 / height, subtitle, fontsize=9, color=MUTED, va="top")
    fig.text(0.012, 0.08 / height, note, fontsize=7.5, color=MUTED, va="bottom")
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)


def log_axis(axis, formatter):
    axis.set_major_formatter(FuncFormatter(formatter))
    axis.set_minor_formatter(NullFormatter())
    axis.set_minor_locator(NullLocator())


def rows_chart(labels, height_per_row=0.30, width=8.6):
    """An empty chart with one named row per label, first label on top."""
    fig, ax = plt.subplots(figsize=(width, 1.65 + height_per_row * len(labels)))
    height = fig.get_figheight()
    fig.subplots_adjust(left=0.30, right=0.97, top=1 - 0.98 / height, bottom=0.62 / height)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.4, -0.6)
    ax.grid(axis="y", visible=False)
    return fig, ax


def language_dots(picked, name, title, subtitle, field, formatter, xlabel, languages=("blood", "rust", "python"), scale=1.0, ticks=None):
    fig, ax = rows_chart([f"{LABELS[r['algorithm']]}  ({size(r)})" for r in picked])
    for y, row in enumerate(picked):
        points = [num(row, field.format(language)) * scale for language in languages]
        ax.plot([min(points), max(points)], [y, y], color=GRID, linewidth=2, zorder=1)
        for language, x in zip(languages, points):
            # Blood sits slightly higher and Rust lower, so that equal values stay visible.
            shift = {"blood": -0.14, "rust": 0.14, "python": 0}[language]
            ax.scatter(x, y + shift, s=36, color=COLORS[language], marker=MARKERS[language], edgecolor="white", linewidth=0.8, zorder=3)
    ax.set_xscale("log")
    if ticks:
        ax.set_xticks(ticks)
    log_axis(ax.xaxis, formatter)
    ax.set_xlabel(xlabel)
    legend(fig, [(NAMES[l], COLORS[l], MARKERS[l]) for l in languages], 1 - 0.58 / fig.get_figheight())
    finish(fig, name, title, subtitle)


def blood_vs_rust(groups):
    order = list(groups)
    fig, ax = rows_chart([LABELS[a] for a in order], height_per_row=0.42)
    fig.subplots_adjust(bottom=0.75 / fig.get_figheight())
    for y, algo in enumerate(order):
        rows = groups[algo]
        for i, row in enumerate(rows):
            at = y + (i - (len(rows) - 1) / 2) * 0.17
            value = num(row, "rust_over_blood_value")
            clear = row["rust_over_blood_verdict"] == "different"
            color = NEUTRAL if not clear else COLORS["blood"] if value > 1 else COLORS["rust"]
            marker = "D" if not clear else MARKERS["blood"] if value > 1 else MARKERS["rust"]
            ax.plot([num(row, "rust_over_blood_ci_low"), num(row, "rust_over_blood_ci_high")], [at, at], color=color, linewidth=1.3)
            ax.scatter(value, at, s=22, color=color, marker=marker, zorder=3)
        if y:
            ax.axhline(y - 0.5, color=GRID, linewidth=0.6)
    ax.axvline(1, color=INK, linewidth=1)
    ax.set_xscale("log")
    ax.set_xticks([0.4, 0.5, 0.6, 0.8, 1, 1.25, 1.5])
    log_axis(ax.xaxis, factor)
    ax.set_xlabel("Rust time ÷ Blood time = speedup of Blood over Rust (log scale)")
    legend(fig, [("Blood faster", COLORS["blood"], MARKERS["blood"]), ("Rust faster", COLORS["rust"], MARKERS["rust"]),
                 ("No clear difference", NEUTRAL, "D")], 1 - 0.58 / fig.get_figheight())
    finish(fig, "3_blood_vs_rust", "Blood vs Rust, every algorithm and size",
           "One mark per size, smallest on top; lines are 95% intervals. Left of 1×: Rust is faster.",
           "Memory alignment, not faster code, explains Blood's lead in matrix × matrix and the smallest vector and standardization runs.\n" + NOTE)


def scaling(groups):
    fig, axes = plt.subplots(6, 4, figsize=(10, 13.2))
    fig.subplots_adjust(left=0.07, right=0.985, top=0.912, bottom=0.05, hspace=0.62, wspace=0.34)
    for ax, algo in zip(axes.flat, groups):
        for language in COLORS:
            xs = [num(r, "values") for r in groups[algo]]
            ys = [num(r, f"{language}_median_ns") for r in groups[algo]]
            ax.plot(xs, ys, color=COLORS[language], marker=MARKERS[language], linewidth=2 if language != "rust" else 1.4,
                    markersize=5 if language != "rust" else 4, markeredgecolor="white", markeredgewidth=0.6)
        ax.set_xscale("log")
        ax.set_yscale("log")
        log_axis(ax.xaxis, count)
        log_axis(ax.yaxis, times)
        ax.tick_params(labelsize=7.5)
        ax.set_title(LABELS[algo], fontsize=9.5, loc="left", color=INK)
    for ax in list(axes.flat)[len(groups):]:
        ax.set_visible(False)
    legend(fig, [(NAMES[l], COLORS[l], MARKERS[l]) for l in COLORS], 1 - 0.58 / 13.2)
    finish(fig, "5_scaling", "Time by input size",
           "Median time of one run against the number of input values (rows × columns). Both axes are logarithmic; each panel has its own range.",
           "Column counts grow with the rows (8, 16, 32), so these are not pure row-scaling curves. " + NOTE)


def geometric_mean(values):
    return math.exp(statistics.mean(map(math.log, values)))


def categories(rows):
    names = list(dict.fromkeys(r["category"] for r in rows))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    fig.subplots_adjust(left=0.235, right=0.98, top=0.72, bottom=0.18, wspace=0.08)
    panels = [("Blood speedup over Rust", [("blood", "rust_over_blood_value", 0)]),
              ("Speedup over Python", [("blood", "python_over_blood_value", -0.16), ("rust", "python_over_rust_value", 0.16)])]
    for ax, (title, series) in zip(axes, panels):
        for language, field, shift in series:
            for y, name in enumerate(names):
                values = [num(r, field) for r in rows if r["category"] == name]
                ax.scatter(values, [y + shift] * len(values), s=16, color=COLORS[language], alpha=0.35, linewidth=0)
                mean = geometric_mean(values)
                ax.scatter(mean, y + shift, s=70, color=COLORS[language], marker=MARKERS[language], edgecolor="white", linewidth=1, zorder=3)
                if len(series) == 1:
                    ax.annotate(f"{mean:.2f}×", (mean, y), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8)
        ax.set_xscale("log")
        ax.set_title(title, fontsize=10, loc="left", color=INK)
        ax.grid(axis="y", visible=False)
    axes[0].set_xticks([0.4, 0.6, 0.8, 1, 1.25])
    axes[0].axvline(1, color=INK, linewidth=1)
    axes[1].set_xticks([10, 30, 100, 300])
    for ax in axes:
        log_axis(ax.xaxis, factor)
        ax.set_xlabel("Speedup (log scale)")
    axes[0].set_yticks(range(len(names)), names)
    axes[0].set_ylim(len(names) - 0.4, -0.6)
    legend(fig, [("Blood", COLORS["blood"], MARKERS["blood"]), ("Rust", COLORS["rust"], MARKERS["rust"])], 1 - 0.58 / 4.3)
    finish(fig, "6_categories", "Speedup by kind of work",
           "Small dots are single configurations, large marks their geometric mean.")


def build_options(rows):
    options = [("blood", "blood_lto_over_blood", "Blood: thin LTO"), ("blood", "blood_native_over_blood", "Blood: native CPU"),
               ("rust", "rust_lto_over_rust", "Rust: thin LTO"), ("rust", "rust_native_over_rust", "Rust: native CPU"),
               ("rust", "rust_aligned_over_rust", "Rust: aligned memory")]
    # One mid-sized configuration per workload: the one where every option was measured.
    chosen = {}
    for row in rows:
        if row["blood_lto_over_blood_value"] and row["algorithm"] not in chosen:
            chosen[row["algorithm"]] = row
    picked = list(chosen.values())
    fig, axes = plt.subplots(1, 5, figsize=(11, 7), sharey=True, sharex=True)
    fig.subplots_adjust(left=0.235, right=0.985, top=0.83, bottom=0.115, wspace=0.08)
    for ax, (language, field, title) in zip(axes, options):
        ax.axvline(0, color=INK, linewidth=1)
        for y, row in enumerate(picked):
            change = (num(row, f"{field}_value") - 1) * 100
            clear = row[f"{field}_verdict"] == "different"
            color = COLORS[language] if clear else NEUTRAL
            ax.plot([0, change], [y, y], color=color, linewidth=2)
            ax.scatter(change, y, s=34, color=color, marker=MARKERS[language] if clear else "D", zorder=3)
        ax.set_title(title, fontsize=9.5, loc="left", color=INK)
        ax.grid(axis="y", visible=False)
        ax.set_xticks([-30, 0, 30, 60])
        ax.tick_params(axis="x", labelsize=8)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0f}%" if v else "0"))
    axes[2].set_xlabel("Change in time against the default build (negative = faster)")
    axes[0].set_yticks(range(len(picked)), [f"{LABELS[r['algorithm']]}  ({size(r)})" for r in picked])
    axes[0].set_ylim(len(picked) - 0.4, -0.6)
    legend(fig, [("Blood, clear change", COLORS["blood"], MARKERS["blood"]), ("Rust, clear change", COLORS["rust"], MARKERS["rust"]),
                 ("No clear change", NEUTRAL, "D")], 1 - 0.58 / 7)
    finish(fig, "7a_build_options", "What compiler options change",
           "Same source code, one mid-sized configuration each.")


def hints():
    record = json.loads((ROOT / "results/raw/hints.json").read_text())
    rows = sorted(record["rows"], key=lambda r: (list(LABELS).index(r["algorithm"]), r["samples"]))
    fig, ax = rows_chart([f"{LABELS[r['algorithm']]}  ({r['samples']:,} × {r['features']})" for r in rows])
    for y, row in enumerate(rows):
        base = statistics.median(row["samples_ns"]["blood"])
        hinted, rust = (statistics.median(row["samples_ns"][p]) / base for p in ("blood_hints", "rust"))
        ax.plot([hinted, 1], [y, y], color=COLORS["blood"], linewidth=2, alpha=0.4)
        ax.scatter(1, y, s=46, facecolor="white", edgecolor=COLORS["blood"], linewidth=1.6, zorder=3)
        ax.scatter(rust, y, s=46, color=COLORS["rust"], marker="s", edgecolor="white", linewidth=1, zorder=3)
        ax.scatter(hinted, y, s=46, color=COLORS["blood"], edgecolor="white", linewidth=1, zorder=4)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Time relative to the benchmarked Blood program (lower is faster)")
    height = fig.get_figheight()
    handles = [Line2D([], [], marker="o", linestyle="", markersize=7, markerfacecolor="white", markeredgecolor=COLORS["blood"], label="Blood as benchmarked"),
               Line2D([], [], marker="o", linestyle="", markersize=7, color=COLORS["blood"], label="Blood with length hints"),
               Line2D([], [], marker="s", linestyle="", markersize=7, color=COLORS["rust"], label="Rust as benchmarked")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 1 - 0.58 / height), ncols=3, handletextpad=0.2, columnspacing=1.4)
    finish(fig, "7b_length_hints", "Length hints close Blood's gap, except in logistic regression",
           "Hints let Blood's compiler drop a bounds check in the row loops. A diagnostic, not part of the benchmark.")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    rows, groups = load()
    largest = [g[-1] for g in groups.values()]
    language_dots(largest, "1_execution_time", "Execution time at the largest size measured",
                  "Median time of one run. Logarithmic axis: each gridline is ten times the one before.",
                  "{}_median_ns", times, "Time (log scale, lower is faster)")
    speedups = [{**r, "blood_x": r["python_over_blood_value"], "rust_x": r["python_over_rust_value"]} for r in largest]
    language_dots(speedups, "2_speedup_over_python", "Speedup over pure Python at the largest size measured",
                  "Python time divided by Blood or Rust time.", "{}_x", factor, "Speedup (log scale, higher is faster)", ("blood", "rust"),
                  ticks=[10, 20, 50, 100, 200, 300])
    blood_vs_rust(groups)
    language_dots(largest, "4_memory", "Peak memory at the largest size measured",
                  "Whole process while the algorithm runs, input included. One run each.",
                  "{}_peak_kb", lambda v, _: f"{v:g} MiB", "Peak resident memory (log scale)", scale=1 / 1024)
    scaling(groups)
    categories(rows)
    build_options(rows)
    hints()
    print("\n".join(str(p.relative_to(ROOT)) for p in sorted(FIGURES.glob("*.png"))))


if __name__ == "__main__":
    main()
