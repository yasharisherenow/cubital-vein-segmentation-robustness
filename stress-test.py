import argparse
import csv
import hashlib
import runpy
from pathlib import Path

import numpy as np
import tensorflow as tf

from clean_nurse_baseline import IMAGE_SIZE, PROJECT_ROOT, VEIN_LABEL, hash_model, read_csv, score_point

from denoising import denoise_image, median_size

dead_pixel_noise = runpy.run_path(str(PROJECT_ROOT / "Dead-pixel-noise.py"))
hot_pixel_noise = runpy.run_path(str(PROJECT_ROOT / "Hot-pixel-noise.py"))
salt_and_pepper_noise = runpy.run_path(str(PROJECT_ROOT / "Salt-and-pepper noise.py"))

NOISE_FUNCTIONS = {
    "dead_pixel": dead_pixel_noise["add_dead_pixel_noise"],
    "hot_pixel": hot_pixel_noise["add_hot_pixel_noise"],
    "salt_and_pepper": salt_and_pepper_noise["add_impulse_noise"],
}
NOISE_LEVELS = dead_pixel_noise["intensities"]

def roi_bounds(image):
    return tuple(int(image[k]) for k in ("roi_y_start", "roi_y_stop_exclusive", "roi_x_start", "roi_x_stop_exclusive"))

def add_roi_noise(clean, bounds, degradation, fraction, seed):
    y0, y1, x0, x1 = bounds
    crop = clean[y0:y1, x0:x1]
    roi = np.ones(crop.shape, dtype=bool)
    noisy_crop = NOISE_FUNCTIONS[degradation](crop, fraction, roi, seed=seed)
    count = round(roi.size * fraction)
    result = clean.copy()
    result[y0:y1, x0:x1] = noisy_crop
    return result, count

def infer_many(images, bounds, predict):
    y0, y1, x0, x1 = bounds
    crops = np.stack([pixels[y0:y1, x0:x1, None] for pixels in images])
    tensor = tf.image.resize(tf.cast(crops, tf.float32) / 127.5 - 1.0, [IMAGE_SIZE, IMAGE_SIZE])
    output = predict(keras_tensor=tensor)["output_0"]
    return [(np.argmax(scores, axis=-1), scores) for scores in output.numpy()]

def transition(before, after):
    return "EXCLUDED" if before == "EXCLUDED" else f"{before}->{after}"

def point_prediction(point, labels, scores):
    if point["point_status"] != "valid_point":
        return dict(predicted_class="", identified="EXCLUDED", vein_score="")
    x, y = int(point["model_x"]), int(point["model_y"])
    predicted_class, identified = score_point(labels, x, y)
    return dict(predicted_class=predicted_class, identified=identified, vein_score=float(scores[y, x, VEIN_LABEL]))

def summarize(results, median_size, model_sha256):
    cohorts = [("overall", "all", results)]
    for key in ("nurse", "degradation", "intensity"):
        for value in sorted({row[key] for row in results}):
            rows = [row for row in results if row[key] == value]
            cohorts.append((key, value, rows))
    for noise in NOISE_FUNCTIONS:
        for level in NOISE_LEVELS:
            rows = [row for row in results if row["degradation"] == noise and row["intensity"] == level]
            cohorts.append(("combination", noise + "/" + level, rows))
    summary = []
    for scope, name, cohort in cohorts:
        valid = [r for r in cohort if r["point_status"] == "valid_point"]
        baseline_hits = sum(r["clean_identified"] == "YES" for r in valid)
        degradations = {r["degradation"] for r in cohort}
        intensities = {r["intensity"] for r in cohort}
        fractions = {r["noise_amount"] for r in cohort}
        for condition in ("clean", "noisy", "denoised"):
            hits = sum(r[f"{condition}_identified"] == "YES" for r in valid)
            summary.append(dict(
                scope=scope, group=name, condition=condition,
                degradation=next(iter(degradations)) if len(degradations) == 1 else "",
                intensity=next(iter(intensities)) if len(intensities) == 1 else "",
                noise_amount=next(iter(fractions)) if len(fractions) == 1 else "",
                images=len({r["image_id"] for r in cohort}),
                test_combinations=len({(r["degradation"], r["intensity"]) for r in cohort}),
                unique_valid_nurse_points=len({(r["image_id"], r["nurse"]) for r in valid}),
                valid_point_trials=len(valid), identified_yes=hits, identified_no=len(valid) - hits,
                excluded_point_trials=len(cohort) - len(valid),
                point_hit_rate_percent=100 * hits / len(valid) if valid else "",
                change_vs_clean_pp=100 * (hits - baseline_hits) / len(valid) if valid else "",
                clean_hits_lost=sum(r["clean_identified"] == "YES" and r[f"{condition}_identified"] == "NO" for r in valid),
                new_hits=sum(r["clean_identified"] == "NO" and r[f"{condition}_identified"] == "YES" for r in valid),
                restored_clean_hits=sum(r["clean_identified"] == "YES" and r["noisy_identified"] == "NO" and r["denoised_identified"] == "YES" for r in valid) if condition == "denoised" else "",
                median_size=median_size if condition == "denoised" else "", model_sha256=model_sha256, global_seed=42,
            ))
    return summary

def summarize_control(results, median_size, model_sha256):
    cohorts = [("overall", "all", results)]
    for nurse in ("Aleyda", "Danithsa", "Paula"):
        rows = [row for row in results if row["nurse"] == nurse]
        cohorts.append(("nurse", nurse, rows))
    summary = []
    for scope, name, cohort in cohorts:
        valid = [r for r in cohort if r["point_status"] == "valid_point"]
        clean_hits = sum(r["clean_identified"] == "YES" for r in valid)
        for condition in ("clean", "clean_denoised"):
            hits = sum(r[f"{condition}_identified"] == "YES" for r in valid)
            summary.append(dict(
                scope=scope, group=name, condition=condition,
                images=len({r["image_id"] for r in cohort}), valid_nurse_points=len(valid),
                identified_yes=hits, identified_no=len(valid) - hits, excluded=len(cohort) - len(valid),
                point_hit_rate_percent=100 * hits / len(valid) if valid else "",
                change_vs_clean_pp=100 * (hits - clean_hits) / len(valid) if valid else "",
                clean_hits_lost=sum(r["clean_identified"] == "YES" and r[f"{condition}_identified"] == "NO" for r in valid),
                new_hits=sum(r["clean_identified"] == "NO" and r[f"{condition}_identified"] == "YES" for r in valid),
                retained_clean_hits=sum(r["clean_identified"] == "YES" and r[f"{condition}_identified"] == "YES" for r in valid),
                added_noise_fraction=0, median_size=median_size if condition == "clean_denoised" else "", model_sha256=model_sha256,
            ))
    return summary

def run_clean_denoised_control(manifest, groups, predict, args, model_sha256):
    fields = [
        'image_id', 'nurse_sample', 'nurse', 'point_status',
        'original_x', 'original_y', 'model_x', 'model_y',
        'added_noise_fraction', 'median_size', 'changed_filter_pixels', 'clean_predicted_class',
        'clean_identified', 'clean_vein_score', 'clean_denoised_predicted_class', 'clean_denoised_identified',
        'clean_denoised_vein_score', 'filter_change', 'excluded_reason', 'input_image', 'image_sha256',
        'roi_y_start', 'roi_y_stop_exclusive', 'roi_x_start',
        'roi_x_stop_exclusive',
    ]
    args.results.parent.mkdir(parents=True, exist_ok=True)
    partial = args.results.with_suffix(".partial.csv")
    results = []
    print("Control: clean vs median-filtered clean inputs; no added noise; 384 images.", flush=True)
    with partial.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, image in enumerate(manifest, 1):
            encoded = (PROJECT_ROOT / image["input_image"]).read_bytes()
            image_sha256 = hashlib.sha256(encoded).hexdigest()
            clean = tf.io.decode_png(encoded, channels=1).numpy()[:, :, 0]
            bounds = roi_bounds(image)
            filtered = denoise_image(clean, bounds, args.median_size)
            changed = int(np.count_nonzero(filtered != clean))
            predictions = infer_many([clean, filtered], bounds, predict)
            for point in groups[image["image_id"]]:
                row = {key: point.get(key, image.get(key, "")) for key in fields}
                row.update(added_noise_fraction=0, median_size=args.median_size, changed_filter_pixels=changed,
                           input_image=image["input_image"], image_sha256=image_sha256,
                           excluded_reason="" if point["point_status"] == "valid_point" else point["point_status"])
                for condition, (labels, scores) in zip(("clean", "clean_denoised"), predictions):
                    measured = point_prediction(point, labels, scores)
                    row.update({f"{condition}_{key}": value for key, value in measured.items()})
                row["filter_change"] = transition(row["clean_identified"], row["clean_denoised_identified"])
                writer.writerow(row)
                results.append(row)
            stream.flush()
            if index % 20 == 0 or index == len(manifest):
                print(f"[{index}/{len(manifest)}] control images complete", flush=True)
    summary = summarize_control(results, args.median_size, model_sha256)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    partial_summary = args.summary.with_suffix(".partial.csv")
    with partial_summary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    partial.replace(args.results)
    partial_summary.replace(args.summary)
    for row in summary[:2]:
        print(f"{row['condition']}: {row['identified_yes']}/{row['valid_nurse_points']} = {row['point_hit_rate_percent']:.2f}%; change {row['change_vs_clean_pp']:+.2f} pp", flush=True)
    print(f"Results: {args.results.resolve()}\nSummary: {args.summary.resolve()}", flush=True)

def main():
    parser = argparse.ArgumentParser(description="Test noisy and filtered images at the nurse points.")
    parser.add_argument("--median-size", type=int, default=median_size, help="Odd median-filter size, default: 5.")
    parser.add_argument("--require-gpu", action="store_true", help="Require GPU model inference; run in the WSL GPU environment.")
    parser.add_argument("--clean-denoised-only", action="store_true", help="Filter clean inputs without adding noise; save a separate control experiment.")
    parser.add_argument("--results", type=Path)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    prefix = ("clean_denoised_control" if args.clean_denoised_only else "stress_test_1_5_10") + f"_median{args.median_size}"
    args.results = args.results or PROJECT_ROOT / f"evaluation_images/{prefix}_results.csv"
    args.summary = args.summary or PROJECT_ROOT / f"evaluation_images/{prefix}_summary.csv"
    if args.median_size < 3 or args.median_size % 2 == 0:
        parser.error("Median kernel must be odd and at least 3.")
    gpus = tf.config.list_physical_devices("GPU")
    if args.require_gpu and not gpus:
        raise RuntimeError("No TensorFlow GPU detected. Use the WSL GPU environment; CPU fallback is disabled.")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    if gpus:
        tf.config.experimental.enable_tensor_float_32_execution(False)
    device = "/GPU:0" if gpus else "/CPU:0"
    print(f"Inference device: {device}; median kernel: {args.median_size}x{args.median_size}", flush=True)
    manifest_path = PROJECT_ROOT / "evaluation_set.csv"
    points_path = PROJECT_ROOT / "evaluation_images/nurse_evaluation_pairs.csv"
    manifest = read_csv(manifest_path)
    points = read_csv(points_path)
    groups = {}
    for point in points:
        image_id = point["image_id"]
        if image_id not in groups:
            groups[image_id] = []
        groups[image_id].append(point)

    saved_model = PROJECT_ROOT / "edgeai/models/unet_multi"
    model_sha256 = hash_model(saved_model)
    with tf.device(device):
        model = tf.saved_model.load(str(saved_model))
    signature = model.signatures["serving_default"]

    def predict(**kwargs):
        with tf.device(device):
            output = signature(**kwargs)
        if args.require_gpu and "GPU" not in output["output_0"].device.upper():
            raise RuntimeError("The model's segmentation output is not on the GPU.")
        return output

    if args.clean_denoised_only:
        run_clean_denoised_control(manifest, groups, predict, args, model_sha256)
        return
    conditions = []
    for noise in NOISE_FUNCTIONS:
        for level, amount in NOISE_LEVELS.items():
            conditions.append((noise, level, amount))
    total_combinations = len(manifest) * len(conditions)
    print(f"Running 384 clean inputs and {total_combinations} paired noisy/denoised combinations...", flush=True)
    fields = [
        'image_id', 'nurse_sample', 'nurse', 'degradation',
        'intensity', 'noise_amount', 'folder_degradation', 'folder_intensity',
        'seed', 'global_seed', 'selected_noise_pixels', 'changed_noise_pixels',
        'roi_pixels', 'median_size', 'point_status', 'original_x',
        'original_y', 'model_x', 'model_y', 'clean_predicted_class',
        'clean_identified', 'clean_vein_score', 'noisy_predicted_class', 'noisy_identified',
        'noisy_vein_score', 'denoised_predicted_class', 'denoised_identified', 'denoised_vein_score',
        'noise_change', 'denoising_change', 'excluded_reason', 'input_image', 'image_sha256',
        'roi_y_start', 'roi_y_stop_exclusive', 'roi_x_start',
        'roi_x_stop_exclusive',
    ]
    args.results.parent.mkdir(parents=True, exist_ok=True)
    partial = args.results.with_suffix(".partial.csv")
    results = []
    with partial.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, image in enumerate(manifest, 1):
            encoded = (PROJECT_ROOT / image["input_image"]).read_bytes()
            image_sha256 = hashlib.sha256(encoded).hexdigest()
            clean = tf.io.decode_png(encoded, channels=1).numpy()[:, :, 0]
            bounds = roi_bounds(image)
            y0, y1, x0, x1 = bounds
            labels, scores = infer_many([clean], bounds, predict)[0]
            clean_predictions = {}
            for point in groups[image["image_id"]]:
                measured = point_prediction(point, labels, scores)
                clean_predictions[point["nurse"]] = measured
            for degradation, intensity, fraction in conditions:
                seed = int(image[degradation + "_" + intensity + "_seed"])
                noisy, selected = add_roi_noise(clean, bounds, degradation, fraction, seed)
                denoised = denoise_image(noisy, bounds, args.median_size)
                changed = int(np.count_nonzero(noisy != clean))
                predictions = infer_many([noisy, denoised], bounds, predict)
                for point in groups[image["image_id"]]:
                    row = {key: point.get(key, image.get(key, "")) for key in fields}
                    row.update(
                        degradation=degradation,
                        intensity=intensity,
                        noise_amount=fraction,
                        folder_degradation=image['degradation'],
                        folder_intensity=image['intensity'],
                        seed=seed,
                        global_seed=42,
                        selected_noise_pixels=selected,
                        changed_noise_pixels=changed,
                        roi_pixels=(y1 - y0) * (x1 - x0),
                        median_size=args.median_size,
                        input_image=image['input_image'],
                        image_sha256=image_sha256,
                        excluded_reason='' if point['point_status'] == 'valid_point' else point['point_status'],
                    )
                    row.update({f"clean_{key}": value for key, value in clean_predictions[point["nurse"]].items()})
                    for condition, (labels, scores) in zip(("noisy", "denoised"), predictions):
                        row.update({f"{condition}_{key}": value for key, value in point_prediction(point, labels, scores).items()})
                    row["noise_change"] = transition(row["clean_identified"], row["noisy_identified"])
                    row["denoising_change"] = transition(row["noisy_identified"], row["denoised_identified"])
                    writer.writerow(row)
                    results.append(row)
            stream.flush()
            if index % 5 == 0 or index == 384:
                print(f"[{index}/384] completed {index * len(conditions)}/{total_combinations} combinations", flush=True)
    partial.replace(args.results)

    summary = summarize(results, args.median_size, model_sha256)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    partial_summary = args.summary.with_suffix(".partial.csv")
    with partial_summary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    partial_summary.replace(args.summary)
    for row in summary[:3]:
        print(f"{row['condition']}: {row['identified_yes']}/{row['valid_point_trials']} point trials = {row['point_hit_rate_percent']:.2f}%", flush=True)
    print(f"Results: {args.results.resolve()}\nSummary: {args.summary.resolve()}", flush=True)

if __name__ == "__main__":
    main()
