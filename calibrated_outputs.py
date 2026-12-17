"""Create a paired-seed figure and paper subsection from completed control runs."""

import argparse
import csv
import math
from pathlib import Path
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


SEEDS = (0, 1, 2)
PLACEMENTS = {
    "early": ("Early block", 6410, 0),
    "split": ("Split", 3205, 3205),
    "head": ("Classifier", 0, 6410),
}
RATES = (1e-3, 1e-4, 1e-5)
TEST_SIZE = 2000


def read_rows(path, columns):
    if not path.is_file():
        return []
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(columns).difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path.name} is missing fields {', '.join(sorted(missing))}")
        return list(reader)


def accuracy(value):
    score = float(value)
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError(f"Expected an accuracy fraction in [0, 1], got {value!r}")
    return score


def read_results(directory):
    rows = read_rows(
        directory / "matched_results.csv",
        ("seed", "method", "trainable_params", "early_params", "head_params", "lr",
         "best_epoch", "val_accuracy", "test_accuracy", "n_test"),
    )
    scores = {}
    for row in rows:
        seed = int(row["seed"])
        method = row["method"]
        key = (seed, method)
        if seed not in SEEDS or method not in PLACEMENTS or key in scores:
            raise ValueError(f"Unexpected or duplicate matched result {key}")
        _, early, head = PLACEMENTS[method]
        budget = (int(row["trainable_params"]), int(row["early_params"]), int(row["head_params"]))
        if budget != (6410, early, head):
            raise ValueError(f"Incorrect trainable parameter budget for {key}: {budget}")
        if int(row["n_test"]) != TEST_SIZE:
            raise ValueError(f"Expected {TEST_SIZE:,} test examples for {key}")
        if float(row["lr"]) not in RATES or not 1 <= int(row["best_epoch"]) <= 16:
            raise ValueError(f"Unexpected selected learning rate or epoch for {key}")
        accuracy(row["val_accuracy"])
        scores[key] = accuracy(row["test_accuracy"])
    return scores


def read_baselines(directory):
    rows = read_rows(
        directory / "permutation_baseline.csv",
        ("seed", "n_test", "blur_accuracy", "remapped_accuracy"),
    )
    scores = {}
    for row in rows:
        seed = int(row["seed"])
        if seed not in SEEDS or seed in scores or int(row["n_test"]) != TEST_SIZE:
            raise ValueError(f"Unexpected or duplicate frozen baseline row for seed {seed}")
        blur = accuracy(row["blur_accuracy"])
        remapped = accuracy(row["remapped_accuracy"])
        if blur != remapped:
            raise ValueError(f"Frozen prediction permutation failed its accuracy check for seed {seed}")
        scores[seed] = remapped
    return scores


def plot_results(scores, directory):
    with plt.rc_context({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }):
        fig, ax = plt.subplots(figsize=(6.4, 4.0), layout="constrained")
        for seed, color, marker, shift in zip(
            SEEDS, ("#147d73", "#6359a3", "#a47a28"), ("o", "s", "^"), (-0.08, 0, 0.08)
        ):
            ax.plot(
                [i + shift for i in range(len(PLACEMENTS))],
                [scores[seed, method] for method in PLACEMENTS],
                label=f"Seed {seed}", color=color, marker=marker, alpha=0.78,
                linewidth=1.25, markersize=5, zorder=3,
            )
        per_method = [[scores[seed, method] for seed in SEEDS] for method in PLACEMENTS]
        means = [statistics.mean(values) for values in per_method]
        deviation = [statistics.stdev(values) for values in per_method]
        ax.errorbar(
            [i + 0.2 for i in range(len(PLACEMENTS))], means, yerr=deviation,
            fmt="D", markersize=5, color="#171821", capsize=4, linewidth=1.25,
            markerfacecolor="white", label="Mean ± sample SD", zorder=4,
        )
        minimum = min(*scores.values(), *(mean - sd for mean, sd in zip(means, deviation)))
        maximum = max(*scores.values(), *(mean + sd for mean, sd in zip(means, deviation)))
        margin = max(0.035, (maximum - minimum) * 0.12)
        ax.set_ylim(max(0, minimum - margin), min(1, maximum + margin))
        ax.set_xlim(-0.36, 2.43)
        ax.set_xticks(range(len(PLACEMENTS)), [
            f"{name}\n{early:,} early / {head:,} classifier"
            for name, early, head in PLACEMENTS.values()
        ])
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.grid(axis="y", color="#d7dade", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.set_ylabel("Held-out test accuracy")
        ax.set_title("Fixed-budget tuning on blur and label reversal", loc="left", pad=10, weight="bold")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, frameon=False, fontsize=8)
        fig.savefig(directory / "matched_control_figure.pdf", bbox_inches="tight")
        fig.savefig(directory / "matched_control_figure.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


def fmt_accuracy(value):
    return f"{100 * value:.2f}%"


def fmt_difference(value):
    return f"{100 * value:+.2f}"


def write_subsection(scores, baselines, directory):
    lines = [
        "### Matched trainable-parameter control",
        "",
        "**Methods.** We adapted the original RobustBench Standard WideResNet-28-10 checkpoint "
        r"(corruptions threat model) to severity-5 defocus blur and the label reversal \(y \mapsto 9-y\). "
        "Each arm updated 6,410 parameters. Early-block tuning used 6,410 selected convolution weights, "
        "classifier tuning used all 6,410 classifier parameters, and split tuning used 3,205 parameters "
        "at each location. We held the sparse masks fixed across seeds. For each repository seed "
        "(0, 1, 2), we reused the original 500 training, 500 validation, and 2,000 test images "
        "across the three placements. We used Adam with weight decay of 0.0001, batch size 16, "
        "frozen BatchNorm statistics, and a budget of 16 epochs per learning rate. Each method "
        "searched the same rates (0.001, 0.0001, and 0.00001). We chose the rate and epoch with the "
        "highest validation accuracy, kept the first candidate on ties, and then evaluated the selected "
        "checkpoint on its held-out test images.",
        "",
        "**Results.** Test accuracies below give the mean and sample SD across three seeds, "
        "with accuracy differences computed within each seed.",
        "",
        "| Placement | Mean test accuracy | Seed SD (pp) | Paired difference vs. classifier (pp) |",
        "|---|---:|---:|---:|",
    ]
    for method, (label, _, _) in PLACEMENTS.items():
        values = [scores[seed, method] for seed in SEEDS]
        gaps = [scores[seed, method] - scores[seed, "head"] for seed in SEEDS]
        mean = fmt_accuracy(statistics.mean(values))
        deviation = f"{100 * statistics.stdev(values):.2f}"
        contrast = (
            "Reference" if method == "head"
            else f"{fmt_difference(statistics.mean(gaps))} ± {100 * statistics.stdev(gaps):.2f}"
        )
        lines.append(f"| {label} | {mean} | {deviation} | {contrast} |")
    lines.append("")
    for method in ("early", "split"):
        gaps = [scores[seed, method] - scores[seed, "head"] for seed in SEEDS]
        label = PLACEMENTS[method][0]
        paired = ", ".join(fmt_difference(gap) for gap in gaps)
        lines.append(f"{label} minus classifier gave {paired} percentage points for seeds 0, 1, and 2, respectively.")
    winners = []
    for seed in SEEDS:
        highest = max(scores[seed, method] for method in PLACEMENTS)
        winners.append([method for method in PLACEMENTS if scores[seed, method] == highest])
    if len(winners[0]) == 1 and all(winner == winners[0] for winner in winners):
        label = PLACEMENTS[winners[0][0]][0]
        lines.append(f"The {label.lower()} placement scored highest at the fixed budget on all three splits.")
    elif all(len(winner) == len(PLACEMENTS) for winner in winners):
        lines.append("All placements reached the same test accuracy within every split.")
    else:
        leaders = [
            " and ".join(PLACEMENTS[method][0].lower() for method in winner)
            for winner in winners
        ]
        lines.append(f"The leading placements by seed were {leaders[0]} (0), {leaders[1]} (1), and {leaders[2]} (2).")
    if set(baselines) == set(SEEDS):
        baseline_mean = fmt_accuracy(statistics.mean(baselines.values()))
        lines.append(
            f"The frozen checkpoint with the known output remapping averaged {baseline_mean} "
            "on the same held-out splits."
        )
    lines.extend([
        "",
        "The comparison addresses placement for this combined shift and these fixed masks. "
        "The three seed results describe variation across the repository splits.",
        "",
        "**Figure caption.** Test accuracy with 6,410 trainable parameters placed in the early "
        "block, split across early block and classifier, or placed in the classifier. Colored lines "
        "connect results from the same split. Black diamonds and bars show the mean ± sample SD "
        "of the three seed scores.",
        "",
    ])
    (directory / "matched_control_subsection.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    directory = args.out_dir
    baselines = read_baselines(directory)
    if baselines:
        print("Frozen checkpoint after label remapping")
        for seed, value in sorted(baselines.items()):
            print(f"  Seed {seed}: {fmt_accuracy(value)}")
    if args.baseline_only:
        if set(baselines) != set(SEEDS):
            raise ValueError("The baseline subsection needs all three seed results.")
        values = [baselines[seed] for seed in SEEDS]
        by_seed = ", ".join(fmt_accuracy(value) for value in values)
        (directory / "label_permutation_subsection.md").write_text(
            "### Frozen label-permutation baseline\n\n"
            "We evaluated the pretrained RobustBench CIFAR-10 Standard checkpoint on the "
            "repository's severity-5 defocus-blur test split for each seed. We applied the "
            "known label reversal to its predicted class without training. The remapped "
            "accuracy exactly equaled the checkpoint's accuracy under the original labels "
            f"on each split. Accuracy was {by_seed} for seeds 0, 1, and 2, respectively "
            f"(mean {fmt_accuracy(statistics.mean(values))}). This provides a reference for "
            "how much accuracy learned adaptation adds beyond applying the known label map.\n",
            encoding="utf-8",
        )
        return
    scores = read_results(directory)
    required = {(seed, method) for seed in SEEDS for method in PLACEMENTS}
    if scores.keys() != required:
        print(f"Matched control has {len(scores)} of {len(required)} results. "
              "The paper figure and subsection require complete paired data.")
        return
    plot_results(scores, directory)
    write_subsection(scores, baselines, directory)
    print("Saved matched_control_figure.pdf, matched_control_figure.png, and matched_control_subsection.md.")


if __name__ == "__main__":
    main()
