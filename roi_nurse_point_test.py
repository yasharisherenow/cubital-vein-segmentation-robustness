"""HISTORICAL: earlier single-image ROI test; see HISTORICAL.md.

Default: image 1513 / nurse muestra_0, salt-and-pepper 20%, 40%, 60%,
five noise seeds. Historical helpers require an unavailable baseline module.
Use stress-test.py for the reported 1%, 5%, 10% experiment with a 5 x 5 filter.
"""

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from nurse_noise_reduction import PROJECT_ROOT, VEIN_LABEL, load_reference, predict_mask, save


ROI_LEFT, ROI_RIGHT = 540, 1620


def corrupt_roi(clean, fraction, seed):
    """Modify distinct pixels only in the exact crop consumed by the model."""
    crop = clean[:, ROI_LEFT:ROI_RIGHT].copy()
    selected = np.random.default_rng(seed).choice(crop.size, round(crop.size * fraction), replace=False)
    crop.flat[selected[:len(selected) // 2]] = 0
    crop.flat[selected[len(selected) // 2:]] = 255
    result = clean.copy()
    result[:, ROI_LEFT:ROI_RIGHT] = crop
    return result, len(selected)


def denoise_roi(pixels, kernel_size):
    result = pixels.copy()
    result[:, ROI_LEFT:ROI_RIGHT] = cv2.medianBlur(pixels[:, ROI_LEFT:ROI_RIGHT], kernel_size)
    return result


def point_is_hit(labels, point):
    """One model pixel, no neighborhood search or annotation-area overlap."""
    x, y = point
    return bool(labels[y, x] == VEIN_LABEL)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def annotate(model_input, labels, nurses):
    panel = (cv2.cvtColor(model_input, cv2.COLOR_GRAY2BGR).astype(float) * .55).astype(np.uint8)
    panel[labels == VEIN_LABEL] = (0, 255, 255)
    for nurse in nurses:
        point = nurse["center"]
        color = (0, 255, 0) if point_is_hit(labels, point) else (0, 0, 255)
        cv2.circle(panel, point, 9, color, 2, cv2.LINE_AA)
        cv2.circle(panel, point, 1, (255, 255, 255), -1)
        label_point = (point[0] + 12, point[1] - 6)
        cv2.putText(panel, nurse["name"][0], label_point, cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(panel, nurse["name"][0], label_point, cv2.FONT_HERSHEY_SIMPLEX, .55, color, 1, cv2.LINE_AA)
    return panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--levels", type=float, nargs=3, default=[.2, .4, .6])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--median-size", type=int, default=3)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT.parent / "roi_nurse_point_results")
    args = parser.parse_args()
    if len(set(args.levels)) != 3 or any(not 0 < level <= 1 for level in args.levels):
        parser.error("Choose three distinct noise fractions greater than 0 and at most 1.")
    if args.repeats < 1 or args.median_size < 3 or args.median_size % 2 == 0:
        parser.error("Use positive repeats and an odd median kernel of at least 3.")
    clean, nurses = load_reference(PROJECT_ROOT.parent)
    for nurse in nurses:
        x, y = nurse["center"]
        if not (0 <= x < 512 and 0 <= y < 512):
            raise ValueError(f"Nurse point outside model crop: {nurse['name']}")
    args.output.mkdir(parents=True, exist_ok=True)
    print("Loading model for a fixed-point test: ROI-only noise at " + ", ".join(f"{l:.0%}" for l in args.levels), flush=True)
    predict = tf.saved_model.load(str(PROJECT_ROOT / "edgeai/models/unet_multi")).signatures["serving_default"]
    rows, baseline_hits, baseline_view = [], {}, None

    def evaluate(condition, full_input, level=0.0, seed=None, selected_count=0):
        # Both noise and filtering must leave every pixel outside the crop intact.
        if not np.array_equal(full_input[:, :ROI_LEFT], clean[:, :ROI_LEFT]) or not np.array_equal(full_input[:, ROI_RIGHT:], clean[:, ROI_RIGHT:]):
            raise ValueError("A condition changed pixels outside the model ROI.")
        labels, model_input = predict_mask(full_input, predict)
        if condition == "clean":
            previous = PROJECT_ROOT.parent / "nurse_reference/predicted_labels_1513.png"
            if previous.is_file() and not np.array_equal(labels, cv2.imread(str(previous), cv2.IMREAD_GRAYSCALE)):
                raise ValueError("Clean prediction changed from the verified reference.")
        folder = args.output / (condition if seed is None else f"level_{100 * level:g}pct/seed_{seed}")
        folder.mkdir(parents=True, exist_ok=True)
        labels_path = folder / f"{condition}_labels.png"
        save(labels_path, labels)
        save(folder / f"{condition}_model_input.png", model_input)
        overlay = annotate(model_input, labels, nurses)
        save(folder / f"{condition}_overlay.png", overlay)
        if seed is None or seed == args.seed:
            save(folder / f"{condition}_full_input.png", full_input)
        hits = {}
        for nurse in nurses:
            x, y = nurse["center"]
            hit = point_is_hit(labels, (x, y))
            if condition == "clean":
                baseline_hits[nurse["name"]] = hit
            hits[nurse["name"]] = hit
            rows.append(dict(condition=condition, noise_percent=100 * level, seed=seed if seed is not None else "", nurse=nurse["name"], model_x=x, model_y=y, predicted_class=int(labels[y, x]), identified="YES" if hit else "NO", clean_identified="YES" if baseline_hits[nurse["name"]] else "NO", change_from_clean=int(hit) - int(baseline_hits[nurse["name"]]), selected_noise_pixels=selected_count, roi_pixels=clean[:, ROI_LEFT:ROI_RIGHT].size, prediction_file=str(labels_path.resolve())))
        return model_input, overlay, hits

    baseline_view = evaluate("clean", clean)
    evaluate("clean_median_control", denoise_roi(clean, args.median_size))
    for level in sorted(args.levels):
        for seed in range(args.seed, args.seed + args.repeats):
            noisy, selected = corrupt_roi(clean, level, seed)
            noisy_view = evaluate("noisy", noisy, level, seed, selected)
            denoised_view = evaluate("median_denoised", denoise_roi(noisy, args.median_size), level, seed, selected)
            print(f"{100 * level:g}% | seed {seed}: noisy {noisy_view[2]} | denoised {denoised_view[2]}", flush=True)
            if seed == args.seed:
                panels = []
                for title, view in [("Clean baseline", baseline_view), (f"{100 * level:g}% ROI noise", noisy_view), (f"Same noise + median {args.median_size}x{args.median_size}", denoised_view)]:
                    header = np.full((100, 512, 3), 245, np.uint8)
                    cv2.putText(header, title, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, .65, (20, 20, 20), 2, cv2.LINE_AA)
                    result = " | ".join(f"{n[0]}: {'YES' if hit else 'NO'}" for n, hit in view[2].items())
                    cv2.putText(header, result, (12, 53), cv2.FONT_HERSHEY_SIMPLEX, .52, (20, 20, 20), 1, cv2.LINE_AA)
                    cv2.putText(header, "Yellow veins | Green YES | Red NO", (12, 75), cv2.FONT_HERSHEY_SIMPLEX, .46, (40, 40, 40), 1, cv2.LINE_AA)
                    cv2.putText(header, "Score uses exact point; rings enlarged for display", (12, 94), cv2.FONT_HERSHEY_SIMPLEX, .43, (40, 40, 40), 1, cv2.LINE_AA)
                    panels.append(np.vstack((header, cv2.cvtColor(view[0], cv2.COLOR_GRAY2BGR), view[1])))
                save(args.output / f"comparison_{100 * level:g}pct.png", np.hstack(panels))
        write_csv(args.output / "point_results.csv", rows)

    summary = []
    for level in sorted(args.levels):
        for condition in ("noisy", "median_denoised"):
            for nurse in nurses:
                group = [r for r in rows if r["noise_percent"] == 100 * level and r["condition"] == condition and r["nurse"] == nurse["name"]]
                yes_count = sum(r["identified"] == "YES" for r in group)
                summary.append(dict(noise_percent=100 * level, condition=condition, nurse=nurse["name"], identified_runs=yes_count, total_runs=len(group), hit_rate=yes_count / len(group), clean_identified="YES" if baseline_hits[nurse["name"]] else "NO"))
    write_csv(args.output / "summary.csv", summary)
    settings = dict(image_id="1513", nurse_sample="muestra_0.png", roi=dict(x_start=ROI_LEFT, x_stop_exclusive=ROI_RIGHT, y_start=0, y_stop_exclusive=clean.shape[0], width=ROI_RIGHT - ROI_LEFT, height=clean.shape[0]), levels=args.levels, seeds=list(range(args.seed, args.seed + args.repeats)), median_size=args.median_size, noise="Salt-and-pepper; distinct pixels sampled only inside the original-resolution model crop, before resize to 512x512.", denoise="Median filtering applied to the same noisy crop; outside pixels preserved.", point_definition="Centroid of each original nurse annotation, scaled and rounded as in the existing visual reference; one fixed model pixel per nurse. YES iff argmax predicted class at that pixel is 2. No tolerance radius or annotation-area coverage.", nurses=[dict(name=n["name"], model_point_xy=n["center"]) for n in nurses], limitation="Single-image demonstration with current TensorFlow model. Hit rate is across random noise patterns, not across patients and not the authors' 83% metric.", inference_runs=2 + 2 * len(args.levels) * args.repeats, point_checks=len(rows))
    (args.output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    levels = sorted(args.levels)
    positions = np.arange(len(levels))
    for offset, condition, label, color in [(-.18, "noisy", "Noisy -> model", "#bd5035"), (.18, "median_denoised", "Same noise -> median -> model", "#087f8c")]:
        counts = [sum(r["identified_runs"] for r in summary if r["noise_percent"] == level * 100 and r["condition"] == condition) for level in levels]
        bars = ax.bar(positions + offset, counts, .34, label=label, color=color)
        ax.bar_label(bars, labels=[f"{n}/{3 * args.repeats}" for n in counts], padding=3)
    ax.set_xticks(positions, [f"{level:.0%}" for level in levels])
    ax.set(xlabel="Salt-and-pepper noise inside model ROI", ylabel="Nurse points identified (YES checks)", ylim=(0, 3 * args.repeats + 3), title="Exact nurse-point test: one image, three noise levels")
    ax.set_yticks(range(0, 3 * args.repeats + 1, max(1, args.repeats)))
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=.2)
    fig.supxlabel(f"3 nurse points x {args.repeats} noise patterns per level | Clean: {sum(baseline_hits.values())}/3 points identified", fontsize=10)
    fig.savefig(args.output / "point_hits.png", dpi=170)
    plt.close(fig)
    print(json.dumps(settings, indent=2), flush=True)
    print(f"Output: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
