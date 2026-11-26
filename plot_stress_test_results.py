import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent
ORANGE = "#d55e00"
BLUE = "#0072b2"
GREEN = "#007f5f"
GRAY = "#59636f"
DARK = "#17212b"
output_dir = ROOT / "evaluation_images/plots"


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def one(rows, scope, group, condition):
    for row in rows:
        if row["scope"] == scope and row["group"] == group and row["condition"] == condition:
            return row
    raise ValueError("Missing summary row: " + group + "/" + condition)


def rate(row, denominator):
    return 100 * int(row["identified_yes"]) / int(row[denominator])


def style_axis(ax):
    ax.set_ylim(0, 60)
    ax.set_yticks(range(0, 61, 10))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.grid(axis="y", color="#e5e9ed", linewidth=.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#b7c0c8")
    ax.tick_params(colors=GRAY, labelsize=11, length=0, pad=8)


def save_jpg(fig, output_dir, stem):
    path = output_dir / f"{stem}.jpg"
    fig.savefig(path, dpi=220, facecolor="white", pil_kwargs={"quality": 95, "subsampling": 0})
    plt.close(fig)
    return [path]


def noise_series(grid):
    series = []
    for degradation, title in (("dead_pixel", "Dead-pixel noise"), ("hot_pixel", "Hot-pixel noise"), ("salt_and_pepper", "Salt-and-pepper noise")):
        x, noisy, filtered = [], [], []
        for intensity in ("low", "medium", "high"):
            group = degradation + "/" + intensity
            raw = one(grid, scope="combination", group=group, condition="noisy")
            denoised = one(grid, scope="combination", group=group, condition="denoised")
            x.append(100 * float(raw["noise_amount"]))
            noisy.append(rate(raw, "valid_point_trials"))
            filtered.append(rate(denoised, "valid_point_trials"))
        series.append((degradation, title, x, noisy, filtered))
    return series


def filtering_figure(clean, filtered_clean, noisy, filtered_noisy, output_dir):
    fig, ax = plt.subplots(figsize=(10.2, 6.8), facecolor="white")
    fig.suptitle("Before and after 5×5 median filtering", x=.105, y=.975,
                 ha="left", fontsize=21, fontweight="bold", color=DARK)
    fig.text(.105, .90, "Clean inputs compared with the nine-condition noisy average", fontsize=12, color=GRAY)
    ax.plot([0, 1], [clean, filtered_clean], color=GREEN, linewidth=2.7, marker="o", markersize=11,
            markerfacecolor="white", markeredgewidth=2, label="Clean images", zorder=3)
    ax.plot([0, 1], [noisy, filtered_noisy], color=ORANGE, linewidth=2.7, marker="o", markersize=6,
            label="Noisy images (nine-condition average)", zorder=4)
    ax.annotate(f"{clean:.2f}%", (0, clean), xytext=(-12, -4), textcoords="offset points", ha="right", fontsize=12, color=GREEN, fontweight="bold")
    ax.annotate(f"{noisy:.2f}%", (0, noisy), xytext=(-12, -4), textcoords="offset points", ha="right", fontsize=12, color=ORANGE, fontweight="bold")
    for label, value, color, dy in (("Noisy avg", filtered_noisy, ORANGE, 21), ("Clean", filtered_clean, GREEN, -23)):
        ax.annotate(f"{label}: {value:.2f}%", (1, value), xytext=(25, dy), textcoords="offset points", va="center",
                    fontsize=12, color=color, fontweight="bold", arrowprops=dict(arrowstyle="-", color=color, linewidth=1.1))
    style_axis(ax)
    ax.set_xlim(-.23, 1.57)
    ax.set_xticks([0, 1], ["No median filter", "5×5 median filter"])
    ax.set_ylabel("Nurse-point hit rate (%)", fontsize=12, color=DARK, labelpad=12)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.10, .86), frameon=False, fontsize=11, ncol=2)
    fig.subplots_adjust(left=.105, right=.98, top=.74, bottom=.21)
    difference = filtered_noisy - filtered_clean
    fig.text(.105, .085, f"After filtering, the pooled noisy rate is {difference:.2f} percentage points above the filtered-clean control.", fontsize=11, color=DARK)
    fig.text(.105, .038, "384 images. Clean: 1,148 point tests. Noisy: 10,332 tests, repeating the same nurse points over nine combinations.", fontsize=9.8, color=GRAY)
    return save_jpg(fig, output_dir, "filtering_comparison_median5")


def noise_bars(grid, clean, filtered_clean, output_dir):
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 6.5), sharey=True, facecolor="white")
    fig.suptitle("Filtering compared across all nine noise conditions", x=.065, y=.985,
                 ha="left", fontsize=21, fontweight="bold", color=DARK)
    fig.text(.065, .91, "Each pair compares the same noisy input before and after 5×5 median filtering.", fontsize=12, color=GRAY)
    for ax, (_, title, amounts, noisy, filtered) in zip(axes, noise_series(grid)):
        positions = list(range(3))
        ax.axhline(clean, color=GRAY, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
        ax.axhline(filtered_clean, color=GREEN, linewidth=1.8, linestyle=(0, (1.5, 2.5)), zorder=1)
        raw_bars = ax.bar([x - .18 for x in positions], noisy, .33, color=ORANGE, zorder=3)
        filtered_bars = ax.bar([x + .18 for x in positions], filtered, .33, color=BLUE, zorder=3)
        for bars, color in ((raw_bars, ORANGE), (filtered_bars, BLUE)):
            ax.bar_label(bars, labels=[f"{bar.get_height():.2f}%" for bar in bars],
                         padding=6, fontsize=10.5, fontweight="bold", color=color)
        style_axis(ax)
        ax.set_title(title, loc="left", fontsize=14, color=DARK, pad=15, fontweight="bold")
        ax.set_xticks(positions, [f"{amount:g}%" for amount in amounts])
        ax.set_xlim(-.62, 2.62)
        ax.set_xlabel("Noise level", fontsize=11, color=GRAY, labelpad=13)
    axes[0].set_ylabel("Nurse-point hit rate (%)", fontsize=12, color=DARK, labelpad=12)
    handles = [Patch(facecolor=ORANGE, label="Noisy input"), Patch(facecolor=BLUE, label="Noisy input + 5×5 median"),
               Line2D([], [], color=GRAY, linewidth=1.5, linestyle=(0, (6, 4)), label=f"Clean baseline: {clean:.2f}%"),
               Line2D([], [], color=GREEN, linewidth=1.8, linestyle=(0, (1.5, 2.5)), label=f"Clean + 5×5 median: {filtered_clean:.2f}%")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.06, .865), ncol=2,
               frameon=False, fontsize=11, handlelength=3.2, columnspacing=3)
    fig.subplots_adjust(left=.065, right=.985, top=.715, bottom=.14, wspace=.15)
    return save_jpg(fig, output_dir, "noise_conditions_bars_median5")


def individual_noise_bars(grid, clean, filtered_clean, output_dir):
    paths = []
    for degradation, title, amounts, noisy, filtered in noise_series(grid):
        fig, ax = plt.subplots(figsize=(8.6, 7.2), facecolor="white")
        fig.suptitle(title, x=.12, y=.975, ha="left", fontsize=21,
                     fontweight="bold", color=DARK)
        fig.text(.12, .915, "Before and after 5×5 median filtering", fontsize=12, color=GRAY)
        positions = list(range(3))
        ax.axhline(clean, color=GRAY, linewidth=1.5, linestyle=(0, (6, 4)),
                   label=f"Clean baseline: {clean:.2f}%", zorder=1)
        ax.axhline(filtered_clean, color=GREEN, linewidth=1.8, linestyle=(0, (1.5, 2.5)),
                   label=f"Clean + 5×5 median: {filtered_clean:.2f}%", zorder=1)
        for offset, values, color, label in ((-.18, noisy, ORANGE, "Noisy input"),
                                             (.18, filtered, BLUE, "Noisy input + 5×5 median")):
            bars = ax.bar([x + offset for x in positions], values, .33,
                          color=color, label=label, zorder=3)
            ax.bar_label(bars, labels=[f"{v:.2f}%" for v in values], padding=7,
                         fontsize=12, fontweight="bold", color=color)
        style_axis(ax)
        ax.set_xlim(-.62, 2.62)
        ax.set_xticks(positions, [f"{amount:g}%" for amount in amounts])
        ax.set_xlabel("Noise level", fontsize=12, color=GRAY, labelpad=13)
        ax.set_ylabel("Nurse-point hit rate (%)", fontsize=12, color=DARK, labelpad=12)
        handles, labels = ax.get_legend_handles_labels()
        order = [2, 3, 0, 1]
        fig.legend([handles[i] for i in order], [labels[i] for i in order],
                   loc="upper left", bbox_to_anchor=(.11, .875), frameon=False,
                   fontsize=10.5, ncol=2, columnspacing=1.4)
        fig.subplots_adjust(left=.12, right=.98, top=.72, bottom=.12)
        path = output_dir / f"{degradation}_bars_median5.jpg"
        fig.savefig(path, dpi=220, facecolor="white", pil_kwargs={"quality": 95, "subsampling": 0})
        plt.close(fig)
        paths.append(path)
    return paths


def main():
    parser = argparse.ArgumentParser(description="Make JPG charts from the saved results.")
    parser.add_argument("--output-dir", type=Path, default=output_dir)
    args = parser.parse_args()
    grid = read_rows(ROOT / "evaluation_images/stress_test_1_5_10_median5_summary.csv")
    control = read_rows(ROOT / "evaluation_images/clean_denoised_control_median5_summary.csv")
    clean_row = one(control, scope="overall", group="all", condition="clean")
    filtered_clean_row = one(control, scope="overall", group="all", condition="clean_denoised")
    clean = rate(clean_row, "valid_nurse_points")
    filtered_clean = rate(filtered_clean_row, "valid_nurse_points")
    noisy = rate(one(grid, scope="overall", group="all", condition="noisy"), "valid_point_trials")
    filtered_noisy = rate(one(grid, scope="overall", group="all", condition="denoised"), "valid_point_trials")
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = filtering_figure(clean, filtered_clean, noisy, filtered_noisy, args.output_dir)
    paths += noise_bars(grid, clean, filtered_clean, args.output_dir)
    paths += individual_noise_bars(grid, clean, filtered_clean, args.output_dir)
    for path in paths:
        print(path)
    print("Saved the five JPG charts.")


if __name__ == "__main__":
    main()
