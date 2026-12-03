"""Describe the released Adult/a9a covariates and binary label distribution."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bregman_admm.adult import load_adult

COLORS = ("#305987", "#bc5730")


def lag_correlations(data, lags):
    """Pearson correlations between rows separated by each file-order lag."""
    correlated = []
    for lag in lags:
        left, right = data[:-lag], data[lag:]
        left = left - left.mean(axis=0)
        right = right - right.mean(axis=0)
        numerator = np.einsum("ij,ij->j", left, right)
        denominator = np.sqrt(np.einsum("ij,ij->j", left, left)
                              * np.einsum("ij,ij->j", right, right))
        correlated.append(np.divide(numerator, denominator, out=np.full_like(numerator, np.nan),
                                    where=denominator > 0))
    return np.array(correlated)


def plot_data(train, test_labels, output):
    features, labels = train
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.0, "axes.linewidth": 0.55})
    figure, axes = plt.subplots(1, 3, figsize=(7.22, 2.10), layout="constrained",
                                gridspec_kw={"width_ratios": [1.13, 1.18, 1]})
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(length=2.5, width=0.55)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e1e6ed", linewidth=0.4)

    centered = features - features.mean(axis=0)
    eigenvalues, vectors = np.linalg.eigh(centered.T @ centered)
    weights = vectors[:, -2:][:, ::-1]
    for component in weights.T:
        if component[np.abs(component).argmax()] < 0:
            component *= -1
    scores = centered @ weights
    explained = 100 * eigenvalues[-2:][::-1] / eigenvalues.sum()
    rng = np.random.default_rng(2026)
    sample = rng.permutation(labels.size)[:5000]
    for target, color, name in zip((0, 1), COLORS, ("≤$50k", ">$50k")):
        points = scores[sample[labels[sample] == target]]
        axes[0].scatter(points[:, 0], points[:, 1], s=2, alpha=.28, linewidth=0,
                        c=color, label=name)
    axes[0].legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none",
                   markerscale=2.4, fontsize=6.5,
                   handletextpad=.1, labelspacing=.2)
    axes[0].set(title="(a) Training PCA", xlabel=f"PC1 ({explained[0]:.1f}%)",
                ylabel=f"PC2 ({explained[1]:.1f}%)")

    lags = np.arange(1, 21)
    data = np.column_stack((labels, features[:, features.std(axis=0) > 0]))
    correlations = lag_correlations(data, lags)
    lo, median, hi = np.nanpercentile(correlations[:, 1:], [10, 50, 90], axis=1)
    axes[1].fill_between(lags, lo, hi, color=COLORS[0], alpha=.18, linewidth=0)
    axes[1].plot(lags, median, color=COLORS[0], linewidth=1.2, label="Feature median")
    axes[1].plot(lags, correlations[:, 0], color=COLORS[1], linewidth=1.2, linestyle="--", label="Label")
    axes[1].axhline(0, color="#9da6b2", linewidth=.55)
    axes[1].set(title="(b) Row-order autocorrelation", xlabel="Row lag",
                ylabel="Pearson correlation", xticks=[1, 5, 10, 15, 20])
    axes[1].legend(loc="best", frameon=False, fontsize=6.5, handlelength=1.5, labelspacing=.3)

    for i, values in enumerate((labels, test_labels)):
        fractions = 100 * np.bincount(values, minlength=2) / len(values)
        start = 0
        for fraction, color in zip(fractions, COLORS):
            axes[2].barh(i, fraction, left=start, color=color, height=.49)
            axes[2].text(start + fraction / 2, i, f"{fraction:.1f}%", color="white",
                         ha="center", va="center", fontsize=7.2)
            start += fraction
    axes[2].grid(False)
    axes[2].invert_yaxis()
    axes[2].set(title="(c) Class balance", xlim=(0, 100), xticks=[0, 50, 100],
                xlabel="Share of split (%)", yticks=[0, 1], yticklabels=["Train", "Test"])
    axes[2].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS],
                   labels=["≤$50k", ">$50k"], loc="center", bbox_to_anchor=(.5, .5),
                   ncols=2, frameon=False, fontsize=6.3, columnspacing=.6, handlelength=.8)
    figure.savefig(output, dpi=600, metadata={"Software": None})
    plt.close(figure)


def write_statistics(features, csv_path, table_path):
    quantiles = np.quantile(features, [0, .25, .5, .75, 1], axis=0).T
    if not (np.all(quantiles[:, 0] == 0) and np.all(quantiles[:, -1] == 1)):
        raise ValueError("The reported a9a training features must each attain both 0 and 1.")
    means = features.mean(axis=0)
    sd = features.std(axis=0, ddof=1)
    values = np.column_stack((quantiles, means, sd))
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("feature", "min", "q1", "median", "q3", "max", "mean", "sample_sd"))
        for i, row in enumerate(values, 1):
            writer.writerow((f"x{i:03}", *row))

    blocks = []
    index_blocks = np.array_split(np.arange(len(values)), 4)
    for indices in index_blocks:
        lines = [r"\begin{tabular}[t]{@{}rrrrrr@{}}", r"\toprule",
                 r"ID & Q1 & Med. & Q3 & Mean & SD \\", r"\midrule"]
        for index in indices:
            row = values[index]
            quartiles = [f"{value:g}" for value in row[1:4]]
            lines.append(" & ".join([f"{index + 1:03}", *quartiles,
                                     f"{row[-2]:.5f}", f"{row[-1]:.4f}"]) + r" \\")
        lines.extend([r"& & & & & \\"] * (len(index_blocks[0]) - len(indices)))
        lines.extend([r"\bottomrule", r"\end{tabular}"])
        blocks.append("\n".join(lines))
    table_path.write_text("% Generated by scripts.profile_adult.\n"
                          + "%\n\\hspace{0.9em}%\n".join(blocks) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/adult"))
    parser.add_argument("--output", type=Path, default=Path("paper/generated"))
    parser.add_argument("--csv", type=Path, default=Path("results/benchmark/adult-features.csv"))
    args = parser.parse_args()
    train, test = load_adult(args.data)
    features = train[0].numpy().astype(np.float64)
    args.output.mkdir(parents=True, exist_ok=True)
    write_statistics(features, args.csv, args.output / "feature-table.tex")
    plot_data((features, train[1].numpy()), test[1].numpy(), args.output / "adult-data.png")


if __name__ == "__main__":
    main()
