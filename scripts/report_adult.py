"""Regenerate the IEEE manuscript's Adult figures and numerical tables."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.benchmark_adult import METHODS, QUADRATIC_SWEEP, SEEDS, method_label

LABELS = {"quadratic": "Quadratic SISA", "logcosh": "Log-cosh", "pseudohuber": "Pseudo-Huber"}
STYLES = {"quadratic": ("#344050", "-"), "logcosh": ("#007c83", "--"),
          "pseudohuber": ("#bc4e36", "-.")}
PUBLISHED_SISA = 82.21
SISA_SOURCE_YEAR = 2026
ACCURACY_THRESHOLD = 80
SUSTAINED_ROUNDS = 10
FINAL_ROUND = 500
SWEEP_METHODS = tuple(method_label("quadratic", scale) for scale in QUADRATIC_SWEEP)
PNG_OPTIONS = {"dpi": 600, "metadata": {"Software": None}}


def read_benchmark(path, methods=METHODS):
    runs = {(method, seed): {} for method in methods for seed in SEEDS}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            run = runs[row["method"], int(row["seed"])]
            round_index = int(row["round"])
            if round_index in run:
                raise ValueError(f"Duplicate observation for {row['method']}, {row['seed']}, {round_index}")
            run[round_index] = row
    if any(set(run) != set(range(FINAL_ROUND + 1)) for run in runs.values()):
        raise ValueError(f"{path}: expected rounds 0–{FINAL_ROUND} for all {len(runs)} runs")
    return runs


def observations(runs, method, metric, rounds):
    values = np.array([[float(runs[method, seed][k][metric]) for k in rounds] for seed in SEEDS])
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite observations for {method} {metric}")
    return values


def mean_band(axis, runs, metric, rounds, scale=1):
    for method in METHODS:
        color, line_style = STYLES[method]
        measured = scale * observations(runs, method, metric, rounds)
        center = measured.mean(axis=0)
        spread = measured.std(axis=0, ddof=1)
        axis.fill_between(rounds, center - spread, center + spread, color=color, alpha=0.12, linewidth=0)
        label = LABELS[method]
        if method == "quadratic":
            label = f"{label} ({SISA_SOURCE_YEAR})"
        axis.plot(rounds, center, label=label, color=color, linestyle=line_style, linewidth=1.15)
    axis.spines[["right", "top"]].set_visible(False)
    axis.grid(axis="y", color="#dce2ea", linewidth=0.45)
    axis.set_axisbelow(True)
    axis.tick_params(length=2.5, width=0.55)
    axis.set_xlim(0, 500)
    axis.set_xticks(range(0, 501, 100))


def save_figures(runs, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5,
                         "pdf.fonttype": 42, "axes.linewidth": 0.55})
    figure, axes = plt.subplots(2, 1, figsize=(3.53, 3.06), sharex=True, layout="constrained")
    mean_band(axes[0], runs, "test_accuracy", range(10, 501), scale=100)
    mean_band(axes[1], runs, "test_f1", range(10, 501), scale=100)
    axes[0].axhline(PUBLISHED_SISA, color="#665b69", linestyle=":", linewidth=0.85,
                    label=f"SISA ({SISA_SOURCE_YEAR})")
    axes[0].set(ylabel="Test accuracy (%)")
    axes[1].set(xlabel="Communication round", ylabel="Test F1, >$50k (%)",
                xlim=(10, 500), xticks=[10, 100, 200, 300, 400, 500])
    axes[1].set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncols=2, fontsize=6.4, handlelength=1.6,
                  handletextpad=0.5, columnspacing=1.4, frameon=False)
    figure.savefig(output / "accuracy.png", **PNG_OPTIONS)
    plt.close(figure)

    figure, axes = plt.subplots(2, 1, figsize=(3.53, 2.42), sharex=True, layout="constrained")
    mean_band(axes[0], runs, "test_loss", range(0, 501))
    mean_band(axes[1], runs, "train_objective", range(0, 501, 25))
    axes[0].set_ylabel("Test CE")
    axes[1].set(ylabel="Training objective", xlabel="Communication round")
    axes[0].legend(loc="upper right", ncols=1, frameon=False, fontsize=6.2, handlelength=1.6,
                   borderaxespad=0.1, labelspacing=0.2)
    figure.savefig(output / "loss.png", **PNG_OPTIONS)
    plt.close(figure)


def crossing_rounds(accuracy, consecutive):
    """Return one-based starts of the first qualifying streak, censored at the budget."""
    crossings = []
    for trajectory in accuracy:
        streak = 0
        start = len(trajectory) + 1
        for round_index, score in enumerate(trajectory, start=1):
            streak = streak + 1 if score >= ACCURACY_THRESHOLD else 0
            if streak == consecutive:
                start = round_index - consecutive + 1
                break
        crossings.append(start)
    return crossings


def mean_sd(values, decimals):
    return "$" + f"{values.mean():.{decimals}f}\\pm{values.std(ddof=1):.{decimals}f}$"


def format_round(index):
    return str(int(index)) if index <= FINAL_ROUND else "NR"


def write_crossings(runs, macros):
    methods = (METHODS[0], *SWEEP_METHODS, *METHODS[1:])
    labels = dict(LABELS)
    for method, scale in zip(SWEEP_METHODS, QUADRATIC_SWEEP):
        labels[method] = rf"Quadratic ($\times {scale:g}$)"
    medians = {}
    rows = []
    for method in methods:
        trajectory = 100 * observations(runs, method, "test_accuracy", range(1, FINAL_ROUND + 1))
        first = crossing_rounds(trajectory, 1)
        sustained = crossing_rounds(trajectory, SUSTAINED_ROUNDS)
        medians[method] = format_round(np.median(sustained))
        timing = [", ".join(map(format_round, first)), format_round(np.median(first)),
                  ", ".join(map(format_round, sustained)), medians[method]]
        final = [mean_sd(scale * observations(runs, method, metric, [FINAL_ROUND]).ravel(), 2)
                 for metric, scale in (("test_accuracy", 100), ("test_f1", 100), ("residual", 1000))]
        rows.append(" & ".join([labels[method], *timing, *final]) + r" \\")
    macros["CrossingRows"] = "\n" + "\n".join(rows) + "\n"
    macros["Threshold"] = str(ACCURACY_THRESHOLD)
    macros["StreakLength"] = str(SUSTAINED_ROUNDS)
    for name, method in (("QuadSustained", "quadratic"), ("LogSustained", "logcosh"),
                         ("HuberSustained", "pseudohuber"), ("MidStepSustained", SWEEP_METHODS[1]),
                         ("DoubleStepSustained", SWEEP_METHODS[2])):
        macros[name] = medians[method]


def write_metrics(runs, path):
    final = {method: 100 * observations(runs, method, "test_accuracy", [FINAL_ROUND]).ravel()
             for method in METHODS}

    macros = {}
    accuracy_rows = []
    for method, prefix in zip(METHODS, ("Quad", "Log", "Huber")):
        macros[f"{prefix}Final"] = f"{final[method].mean():.2f}"
        tested = ("train_accuracy", "test_accuracy", "test_f1", "test_macro_f1")
        scores = [mean_sd(100 * observations(runs, method, metric, [FINAL_ROUND]).ravel(), 2)
                  for metric in tested]
        label = LABELS[method]
        if method != "quadratic":
            label = r"\textbf{" + label + "}"
            scores = [r"{\boldmath " + score + "}" for score in scores]
        accuracy_rows.append(" & ".join([label, *scores]) + r" \\")
    macros["AccuracyRows"] = "\n" + "\n".join(accuracy_rows) + "\n"
    log_delta = final["logcosh"] - final["quadratic"]
    huber_delta = final["pseudohuber"] - final["quadratic"]
    macros["LogDelta"] = f"{log_delta.mean():+.2f}"
    macros["HuberDelta"] = f"{huber_delta.mean():+.2f}"
    write_crossings(runs, macros)
    primal = {method: observations(runs, method, "residual", [FINAL_ROUND]).mean() for method in METHODS}
    mirror = {method: observations(runs, method, "mirror_residual", [FINAL_ROUND]).mean() for method in METHODS}
    for method, prefix in (("logcosh", "Log"), ("pseudohuber", "Huber")):
        macros[f"{prefix}GeometryRatio"] = f"{primal[method] / mirror[method]:.2f}"
        macros[f"{prefix}MirrorRatio"] = f"{mirror[method] / mirror['quadratic']:.1f}"
    largest = int(log_delta.argmax())
    macros["ResultText"] = (
        f"The paired sample standard deviations were {log_delta.std(ddof=1):.2f} and "
        f"{huber_delta.std(ddof=1):.2f} percentage points, respectively. "
        f"At seed {SEEDS[largest]}, the paired gains were "
        f"{log_delta[largest]:+.2f} and {huber_delta[largest]:+.2f} percentage points. "
        f"Across the other four seeds, the mean changes were "
        f"{np.delete(log_delta, largest).mean():+.2f} and "
        f"{np.delete(huber_delta, largest).mean():+.2f} percentage points."
    )
    path.write_text("% Generated by scripts.report_adult from the round-level CSV.\n"
                    + "\n".join(r"\newcommand{\%s}{%s}" % item for item in macros.items()) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/benchmark/adult.csv"))
    parser.add_argument("--ablation", type=Path, default=Path("results/benchmark/adult-quadratic-sweep.csv"))
    parser.add_argument("--output", type=Path, default=Path("paper/generated"))
    args = parser.parse_args()
    runs = read_benchmark(args.input)
    sweep = read_benchmark(args.ablation, SWEEP_METHODS)
    args.output.mkdir(parents=True, exist_ok=True)
    save_figures(runs, args.output)
    write_metrics({**runs, **sweep}, args.output / "metrics.tex")


if __name__ == "__main__":
    main()
