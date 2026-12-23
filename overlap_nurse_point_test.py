"""HISTORICAL: earlier ROI noise point test; see HISTORICAL.md.

Uses earlier settings and historical helpers, including an unavailable baseline
module. Use stress-test.py for the reported experiment. The code below is retained
as a record of the earlier workflow.
"""

import argparse
import csv
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from roi_nurse_point_test import ROI_LEFT, ROI_RIGHT, annotate, corrupt_roi, denoise_roi, point_is_hit
from nurse_noise_reduction import PROJECT_ROOT, predict_mask, save


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sample_sort_key(value):
    suffix = str(value).rsplit("_", 1)[-1]
    return int(suffix) if suffix.isdigit() else str(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=PROJECT_ROOT / "nurse_evaluation_pairs.csv")
    parser.add_argument("--levels", type=float, nargs=3, default=[.2, .4, .6])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--median-size", type=int, default=3)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT.parent / "nurse_evaluation_384/results")
    parser.add_argument("--validate-only", action="store_true", help="Validate all reference points and paths without running the model.")
    args = parser.parse_args()
    if len(set(args.levels)) != 3 or any(not 0 < l <= 1 for l in args.levels) or args.repeats < 1:
        parser.error("Use three distinct fractions in (0,1] and positive repeats.")
    if args.median_size < 3 or args.median_size % 2 == 0:
        parser.error("Median kernel must be odd and at least 3.")
    with args.pairs.open(newline="", encoding="utf-8") as stream:
        pairs = list(csv.DictReader(stream))
    if not pairs:
        parser.error("No verified overlapping images found.")
    grouped = defaultdict(list)
    for pair in pairs:
        grouped[pair["image_id"]].append(pair)
    args.output.mkdir(parents=True, exist_ok=True)

    # Validate and freeze the nurse points before any inference or noise.
    points, exclusions, inventory = {}, [], []
    for image_id, group in sorted(grouped.items(), key=lambda item: sample_sort_key(item[0])):
        raw_bgr = cv2.imread(group[0]["raw_image"])
        gray = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2GRAY)
        nurses = []
        for pair in group:
            if pair["status"] != "verified":
                exclusions.append(dict(image_id=image_id, nurse=pair["nurse"], reason=pair["status"]))
                continue
            annotation = cv2.imread(pair["annotation_image"])
            changes = np.any(annotation != gray[:, :, None], axis=-1)
            components, _, _, _ = cv2.connectedComponentsWithStats(changes.astype(np.uint8), connectivity=8)
            if components != 2 or float(np.mean(~changes)) < .999:
                exclusions.append(dict(image_id=image_id, nurse=pair["nurse"], reason="annotation_not_one_verified_mark"))
                continue
            y, x = np.where(changes)
            original_x, original_y = float(x.mean()), float(y.mean())
            model_x = round((original_x - ROI_LEFT) * 512 / (ROI_RIGHT - ROI_LEFT))
            model_y = round(original_y * 512 / gray.shape[0])
            if not (ROI_LEFT <= original_x < ROI_RIGHT and 0 <= model_x < 512 and 0 <= model_y < 512):
                exclusions.append(dict(image_id=image_id, nurse=pair["nurse"], reason="chosen_point_outside_model_roi"))
                continue
            nurse = dict(name=pair["nurse"], center=(model_x, model_y))
            nurses.append(nurse)
            inventory.append(dict(image_id=image_id, nurse_sample=pair["nurse_sample"], nurse=pair["nurse"], original_x=original_x, original_y=original_y, model_x=model_x, model_y=model_y, annotation_pixels=int(changes.sum()), input_image=pair["input_image"], annotation_image=pair["annotation_image"]))
        if nurses:
            points[image_id] = nurses
    if not inventory:
        raise ValueError("No valid nurse points inside the model ROI.")
    write_csv(args.output / "fixed_nurse_points.csv", inventory)
    (args.output / "exclusions.json").write_text(json.dumps(exclusions, indent=2) + "\n", encoding="utf-8")
    if args.validate_only:
        validation = dict(matched_images=len(grouped), valid_images=len(points), valid_nurse_points=len(inventory), exclusions=exclusions, inference_run=False)
        (args.output / "preparation_validation.json").write_text(json.dumps(validation, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(validation, indent=2), flush=True)
        return
    settings = dict(image_ids=sorted(points, key=sample_sort_key), point_count=len(inventory), levels=sorted(args.levels), seeds=list(range(args.seed, args.seed + args.repeats)), median_size=args.median_size, roi=[0, 1080, ROI_LEFT, ROI_RIGHT], point_definition="One centroid per original all-color nurse marking; same scaled and rounded model coordinate in every condition. YES iff predicted class at that single pixel equals 2. No area score or tolerance radius.", noise="Salt-and-pepper applied only within model crop, before normalization/resize; denoised path filters the same noisy ROI, preserving all outside pixels.", script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), pairs_sha256=hashlib.sha256(args.pairs.read_bytes()).hexdigest())
    settings_path = args.output / "settings.json"
    if settings_path.is_file() and json.loads(settings_path.read_text()) != settings:
        raise ValueError("Output contains different settings; use a new --output directory.")
    settings_path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(points)} overlapping images and {len(inventory)} fixed nurse points. Excluded points: {len(exclusions)}.", flush=True)
    model = tf.saved_model.load(str(PROJECT_ROOT / "edgeai/models/unet_multi"))
    predict = model.signatures["serving_default"]
    results = []
    for index, image_id in enumerate(sorted(points, key=sample_sort_key), 1):
        image_folder = args.output / "images" / image_id
        image_folder.mkdir(parents=True, exist_ok=True)
        completed = image_folder / "complete.json"
        if completed.is_file():
            with (image_folder / "point_results.csv").open(newline="", encoding="utf-8") as stream:
                cached = list(csv.DictReader(stream))
            for row in cached:
                for field in ("noise_percent",):
                    row[field] = float(row[field])
                for field in ("model_x", "model_y", "predicted_class", "change_from_clean", "selected_noise_pixels", "changed_noise_pixels", "roi_pixels"):
                    row[field] = int(row[field])
            results.extend(cached)
            print(f"[{index}/{len(points)}] Reused completed image {image_id}", flush=True)
            continue
        source = Path(grouped[image_id][0]["input_image"])
        clean = tf.io.decode_png(tf.io.read_file(str(source)), channels=1).numpy()[:, :, 0]
        nurses = points[image_id]
        baseline = {}
        image_results = []

        def evaluate(condition, pixels, level=0.0, seed=None, selected=0, changed=0):
            if not np.array_equal(pixels[:, :ROI_LEFT], clean[:, :ROI_LEFT]) or not np.array_equal(pixels[:, ROI_RIGHT:], clean[:, ROI_RIGHT:]):
                raise ValueError(f"Pixels outside ROI changed: {image_id}/{condition}")
            labels, model_input = predict_mask(pixels, predict)
            folder = image_folder / (condition if seed is None else f"level_{100 * level:g}pct/seed_{seed}")
            folder.mkdir(parents=True, exist_ok=True)
            prediction_path = folder / f"{condition}_labels.png"
            save(prediction_path, labels)
            hits = {}
            for nurse in nurses:
                x, y = nurse["center"]
                hit = point_is_hit(labels, (x, y))
                hits[nurse["name"]] = hit
                if condition == "clean":
                    baseline[nurse["name"]] = hit
                image_results.append(dict(image_id=image_id, nurse_sample=grouped[image_id][0]["nurse_sample"], nurse=nurse["name"], condition=condition, noise_percent=100 * level, seed="" if seed is None else seed, model_x=x, model_y=y, predicted_class=int(labels[y, x]), identified="YES" if hit else "NO", clean_identified="YES" if baseline[nurse["name"]] else "NO", change_from_clean=int(hit) - int(baseline[nurse["name"]]), selected_noise_pixels=selected, changed_noise_pixels=changed, roi_pixels=clean[:, ROI_LEFT:ROI_RIGHT].size, prediction_file=str(prediction_path.resolve())))
            overlay = None
            if seed is None or seed == args.seed:
                overlay = annotate(model_input, labels, nurses)
                save(folder / f"{condition}_model_input.png", model_input)
                save(folder / f"{condition}_overlay.png", overlay)
            return model_input, overlay, hits

        clean_view = evaluate("clean", clean)
        evaluate("clean_median_control", denoise_roi(clean, args.median_size))
        for level in sorted(args.levels):
            for seed in range(args.seed, args.seed + args.repeats):
                noisy, selected = corrupt_roi(clean, level, seed)
                changed = int(np.count_nonzero(noisy != clean))
                noisy_view = evaluate("noisy", noisy, level, seed, selected, changed)
                denoised_view = evaluate("median_denoised", denoise_roi(noisy, args.median_size), level, seed, selected, changed)
                if seed == args.seed:
                    panels = []
                    for title, view in [("Clean", clean_view), (f"{100 * level:g}% ROI noise", noisy_view), (f"Noise + median {args.median_size}x{args.median_size}", denoised_view)]:
                        header = np.full((85, 512, 3), 245, np.uint8)
                        cv2.putText(header, f"Image {image_id}: {title}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .55, (20, 20, 20), 2, cv2.LINE_AA)
                        line = " | ".join(f"{n[0]}: {'YES' if h else 'NO'}" for n, h in view[2].items())
                        cv2.putText(header, line, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, .50, (20, 20, 20), 1, cv2.LINE_AA)
                        cv2.putText(header, "Fixed points | Yellow veins | Green YES | Red NO", (10, 73), cv2.FONT_HERSHEY_SIMPLEX, .43, (40, 40, 40), 1, cv2.LINE_AA)
                        panels.append(np.vstack((header, cv2.cvtColor(view[0], cv2.COLOR_GRAY2BGR), view[1])))
                    save(image_folder / f"comparison_{100 * level:g}pct.png", np.hstack(panels))
        expected = len(nurses) * (2 + 2 * 3 * args.repeats)
        if len(image_results) != expected:
            raise ValueError(f"Incomplete image results: {image_id}")
        write_csv(image_folder / "point_results.csv", image_results)
        completed.write_text(json.dumps(dict(image_id=image_id, point_checks=len(image_results))) + "\n", encoding="utf-8")
        results.extend(image_results)
        write_csv(args.output / "point_results.csv", results)
        print(f"[{index}/{len(points)}] Image {image_id} complete; clean {sum(baseline.values())}/{len(nurses)} points; total checks={len(results)}", flush=True)

    write_csv(args.output / "point_results.csv", results)
    summary, per_nurse, seed_summary = [], [], []
    conditions = [(0.0, "clean"), (0.0, "clean_median_control")] + [(level * 100, condition) for level in sorted(args.levels) for condition in ("noisy", "median_denoised")]
    for level, condition in conditions:
        group = [r for r in results if float(r["noise_percent"]) == level and r["condition"] == condition]
        hits = sum(r["identified"] == "YES" for r in group)
        seed_rates = []
        for seed in sorted({str(r["seed"]) for r in group}):
            seed_group = [r for r in group if str(r["seed"]) == seed]
            seed_hits = sum(r["identified"] == "YES" for r in seed_group)
            rate = seed_hits / len(seed_group)
            seed_rates.append(rate)
            seed_summary.append(dict(noise_percent=level, condition=condition, seed=seed, identified=seed_hits, checks=len(seed_group), hit_rate=rate))
        summary.append(dict(noise_percent=level, condition=condition, images=len(points), unique_nurse_points=len(inventory), identified_checks=hits, total_checks=len(group), hit_rate=hits / len(group), sd_across_noise_seeds=float(np.std(seed_rates, ddof=1)) if len(seed_rates) > 1 else 0.0, baseline_yes_lost=sum(r["clean_identified"] == "YES" and r["identified"] == "NO" for r in group), baseline_no_gained=sum(r["clean_identified"] == "NO" and r["identified"] == "YES" for r in group)))
        for name in ("Aleyda", "Danithsa", "Paula"):
            nurse_group = [r for r in group if r["nurse"] == name]
            if nurse_group:
                nurse_hits = sum(r["identified"] == "YES" for r in nurse_group)
                per_nurse.append(dict(noise_percent=level, condition=condition, nurse=name, identified_checks=nurse_hits, total_checks=len(nurse_group), hit_rate=nurse_hits / len(nurse_group)))
    write_csv(args.output / "summary.csv", summary)
    write_csv(args.output / "summary_by_nurse.csv", per_nurse)
    write_csv(args.output / "summary_by_seed.csv", seed_summary)
    report = dict(matched_images=len(grouped), tested_images=len(points), valid_nurse_points=len(inventory), excluded_points=exclusions, point_checks=len(results), inference_runs=len(points) * (2 + 2 * 3 * args.repeats), summary=summary, interpretation="Hit rate counts whether each fixed nurse centroid is predicted as vein. Rates across repeated seeds do not add new patients. This differs from the authors' marked-area coverage metric and their model.")
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    x = np.arange(3)
    for offset, condition, label, color in [(-.18, "noisy", "Noisy -> model", "#bd5035"), (.18, "median_denoised", "Same noise -> median -> model", "#087f8c")]:
        values = [r for r in summary if r["condition"] == condition]
        rates = [100 * r["hit_rate"] for r in values]
        bars = ax.bar(x + offset, rates, .34, color=color, label=label, yerr=[100 * r["sd_across_noise_seeds"] for r in values], capsize=4)
        ax.bar_label(bars, labels=[f"{rate:.1f}%" for rate in rates], padding=7)
    baseline_rate = 100 * summary[0]["hit_rate"]
    ax.axhline(baseline_rate, linestyle="--", color="#555555", label=f"Clean baseline: {baseline_rate:.1f}%")
    ax.set_xticks(x, [f"{level:.0%}" for level in sorted(args.levels)])
    ax.set(xlabel="Salt-and-pepper noise inside model input ROI", ylabel="Nurse points identified (%)", ylim=(0, 110), title=f"Verified evaluation overlap: {len(points)} images, {len(inventory)} nurse points")
    ax.grid(axis="y", alpha=.2)
    ax.legend(loc="upper right")
    fig.supxlabel(f"{args.repeats} noise patterns per image/level | exact fixed-point YES/NO | error bars: seed SD", fontsize=10)
    fig.savefig(args.output / "overlap_results.png", dpi=180)
    fig.savefig(args.output / "overlap_results.pdf")
    plt.close(fig)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
