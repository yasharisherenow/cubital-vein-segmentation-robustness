"""Validate and redraw the retained muestra_0 comparison without model inference."""

import argparse
import csv
import runpy
from pathlib import Path

import cv2 as cv
import numpy as np
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "evaluation_images/examples/muestra_0_salt_and_pepper_5pct_median5"
CONDITIONS = (
    ("clean", "Clean"),
    ("noisy", "Noisy: salt-and-pepper 5%"),
    ("denoised", "Denoised: noisy + median 5x5"),
    ("clean_denoised", "Median 5x5 on clean"),
)
NURSES = (
    ("Aleyda", "A", "#e69f00"),
    ("Danithsa", "D", "#00bfe6"),
    ("Paula", "P", "#cc00cc"),
)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_gray(path):
    pixels = cv.imread(str(path), cv.IMREAD_GRAYSCALE)
    if pixels is None:
        raise ValueError(f"Cannot read image: {path}")
    return pixels


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_example(source):
    manifest = read_rows(ROOT / "evaluation_set.csv")
    selected = [row for row in manifest if row["image_id"] == "muestra_0"]
    require(len(selected) == 1, "Expected one muestra_0 manifest record.")
    record = selected[0]
    bounds = tuple(int(record[k]) for k in (
        "roi_y_start", "roi_y_stop_exclusive", "roi_x_start", "roi_x_stop_exclusive"
    ))
    require(bounds == (0, 1080, 540, 1620), "Unexpected model-input crop.")
    points = {
        row["nurse"]: row
        for row in read_rows(ROOT / "evaluation_images/nurse_evaluation_pairs.csv")
        if row["image_id"] == record["image_id"]
    }
    require(set(points) == {name for name, _, _ in NURSES}, "Missing nurse reference points.")
    require(all(p["point_status"] == "valid_point" for p in points.values()),
            "The example requires three usable nurse points.")
    rows = read_rows(source / "point_hits.csv")
    scores = {(row["condition"], row["nurse"]): row for row in rows}
    expected_keys = {(condition, nurse) for condition, _ in CONDITIONS for nurse, _, _ in NURSES}
    require(len(rows) == 12 and set(scores) == expected_keys,
            "Expected exactly 12 condition/nurse scores.")
    inputs, masks = {}, {}
    for condition, _ in CONDITIONS:
        inputs[condition] = load_gray(source / f"{condition}_input.png")
        masks[condition] = load_gray(source / f"{condition}_mask.png")
        require(inputs[condition].shape == (1080, 1080), f"Invalid input size: {condition}")
        require(masks[condition].shape == (512, 512), f"Invalid mask size: {condition}")
        require(set(np.unique(masks[condition])).issubset({0, 255}),
                f"Mask is not binary: {condition}")
        for nurse, _, _ in NURSES:
            point = points[nurse]
            x, y = int(point["model_x"]), int(point["model_y"])
            score = scores[(condition, nurse)]
            require(0 <= x < 512 and 0 <= y < 512, f"Invalid coordinate: {nurse}")
            identified = "YES" if masks[condition][y, x] == 255 else "NO"
            require(score["identified"] == identified,
                    f"Mask/score disagreement: {condition}/{nurse}")
            require((int(score["predicted_class"]) == 2) == (identified == "YES"),
                    f"Class/score disagreement: {condition}/{nurse}")

    y0, y1, x0, x1 = bounds
    clean = load_gray(ROOT / record["input_image"])[y0:y1, x0:x1]
    seed = int(record["salt_and_pepper_medium_seed"])
    add_noise = runpy.run_path(str(ROOT / "Salt-and-pepper noise.py"))["add_impulse_noise"]
    noisy = add_noise(clean, .05, np.ones(clean.shape, dtype=bool), seed=seed)
    from denoising import denoise_image
    crop_bounds = (0, 1080, 0, 1080)
    expected_inputs = {
        "clean": clean,
        "noisy": noisy,
        "denoised": denoise_image(noisy, crop_bounds, kernel_size=5),
        "clean_denoised": denoise_image(clean, crop_bounds, kernel_size=5),
    }
    for condition, expected in expected_inputs.items():
        require(np.array_equal(inputs[condition], expected),
                f"Saved input differs from the recorded seed/filter pipeline: {condition}")
    hit_counts = [sum(scores[(condition, nurse)]["identified"] == "YES" for nurse, _, _ in NURSES)
                  for condition, _ in CONDITIONS]
    require(hit_counts == [2, 0, 2, 2], "Example hit counts differ from the reported comparison.")

    # Use the same source-space close-up bounds in all four conditions.
    cx = round(np.mean([float(p["original_x"]) - x0 for p in points.values()]))
    cy = round(np.mean([float(p["original_y"]) - y0 for p in points.values()]))
    left, top = min(max(cx - 128, 0), 824), min(max(cy - 128, 0), 824)
    zoom = (left, top, left + 256, top + 256)
    return inputs, masks, points, scores, seed, zoom


def markers(ax, points, zoom=None):
    for name, letter, color in NURSES:
        point = points[name]
        if zoom is None:
            x, y = int(point["model_x"]), int(point["model_y"])
        else:
            x = float(point["original_x"]) - 540 - zoom[0]
            y = float(point["original_y"]) - zoom[1]
        ax.plot(x, y, marker="o", markersize=5, markerfacecolor="none",
                markeredgecolor=color, markeredgewidth=1)
        ax.annotate(letter, (x, y), xytext=(5, -3), textcoords="offset points",
                    fontsize=8, fontweight="bold", color=color)


def panels(axes, condition, inputs, masks, points, scores, zoom):
    hits = sum(scores[(condition, nurse)]["identified"] == "YES" for nurse, _, _ in NURSES)
    axes[0].imshow(inputs[condition], cmap="gray", vmin=0, vmax=255)
    axes[1].imshow(masks[condition], cmap="gray", vmin=0, vmax=255)
    markers(axes[1], points)
    axes[1].set_title(f"Predicted vein mask: {hits}/3 hits", fontsize=10)
    outcome = "   ".join(f"{letter}: {scores[(condition, name)]['identified']}"
                         for name, letter, _ in NURSES)
    axes[1].text(.5, -.045, outcome, transform=axes[1].transAxes,
                 ha="center", va="top", fontsize=8)
    full_mask = cv.resize(masks[condition], (1080, 1080), interpolation=cv.INTER_NEAREST)
    overlay = cv.cvtColor(inputs[condition], cv.COLOR_GRAY2RGB)
    overlay[full_mask == 255] = (0, 200, 0)
    left, top, right, bottom = zoom
    axes[2].imshow(overlay[top:bottom, left:right])
    markers(axes[2], points, zoom)
    axes[2].set_title("Same nurse-area close-up", fontsize=10)
    for ax in axes:
        ax.set_axis_off()


def render(data, output, orientation):
    inputs, masks, points, scores, seed, zoom = data
    wide = orientation == "columns"
    fig, axes = plt.subplots(3 if wide else 4, 4 if wide else 3,
                             figsize=(16.8, 12.8) if wide else (12.8, 16.8))
    fig.suptitle("Clean, noisy, denoised and filtered-clean inputs\n"
                 f"muestra_0 | Salt-and-pepper 5% | Median 5x5 | Seed {seed}",
                 fontsize=14, y=.98)
    legend = [Line2D([], [], marker="o", linestyle="none", markerfacecolor="none",
                     color=color, label=f"{letter} = {name}") for name, letter, color in NURSES]
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.5, .94),
               ncol=3, frameon=False, fontsize=10)
    for index, (condition, title) in enumerate(CONDITIONS):
        group = axes[:, index] if wide else axes[index, :]
        panels(group, condition, inputs, masks, points, scores, zoom)
        group[0].set_title(title, fontsize=10)
    fig.text(.5, .012,
             "White/green = predicted vein. Rings = fixed nurse points. "
             "All close-ups use identical bounds. One image; not aggregate results.",
             ha="center", fontsize=9)
    fig.subplots_adjust(left=.03, right=.98, top=.89, bottom=.04,
                        wspace=.15, hspace=.20)
    target = output / ("four_columns.jpg" if wide else "four_rows.jpg")
    fig.savefig(target, dpi=220, facecolor="white",
                pil_kwargs={"quality": 95, "subsampling": 0})
    plt.close(fig)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=SOURCE,
                        help="Retained input PNGs, masks and point_hits.csv for the reported example.")
    parser.add_argument("--output-dir", type=Path, default=SOURCE / "rebuilt",
                        help="Destination for comparison JPGs; defaults to a separate rebuilt folder.")
    parser.add_argument("--check-only", action="store_true",
                        help="Validate inputs, recorded seed/filter settings and point hits without writing figures.")
    args = parser.parse_args()
    data = load_example(args.source_dir)
    print(f"Verified muestra_0: seed {data[4]}, salt-and-pepper 5%, median 5x5; hits 2/3, 0/3, 2/3, 2/3.")
    if args.check_only:
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for orientation in ("columns", "rows"):
        print(render(data, args.output_dir, orientation))
    print("Redrawn from retained inputs and masks; no model inference or result CSV updates.")


if __name__ == "__main__":
    main()
