"""Compare clean, noisy, and median-denoised inputs against fixed nurse marks.

Single-image demonstration: dataset 1513.png matches nurse muestra_0.png.
Noise is added to the full preprocessed grayscale image before model cropping
and resizing. Coverage counts original mark pixels, never the display rings.
"""

import argparse
import csv
import json
import os
from pathlib import Path
from zipfile import ZipFile

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np
import tensorflow as tf

from baseline import IMAGE_SIZE, PROJECT_ROOT, VEIN_LABEL
from nurse_reference import save


def load_reference(downloads):
    """Load the verified clean image and fixed all-color nurse masks."""
    dataset = downloads / "final_dataset/final_dataset"
    clean = tf.io.decode_png(tf.io.read_file(str(dataset / "preprocessed_images/1513.png")), channels=1).numpy()[:, :, 0]
    raw_bgr = cv2.imread(str(dataset / "nir_images/1513.png"))
    if raw_bgr is None:
        raise FileNotFoundError(dataset / "nir_images/1513.png")
    base = cv2.cvtColor(cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    nurses = []
    for name, color in [("Aleyda", (0, 0, 255)), ("Danithsa", (255, 255, 0)), ("Paula", (0, 165, 255))]:
        with ZipFile(downloads / f"validation_{name.lower()}.zip") as archive:
            member = next(n for n in archive.namelist() if Path(n).name == "muestra_0.png")
            annotated = cv2.imdecode(np.frombuffer(archive.read(member), np.uint8), cv2.IMREAD_COLOR)
        if annotated is None or annotated.shape != base.shape:
            raise ValueError(f"Invalid nurse annotation: {name}")
        original_mark = np.any(annotated != base, axis=-1)
        if not 0 < original_mark.sum() < base.shape[0] * base.shape[1] * 0.001:
            raise ValueError(f"Nurse image does not match original image 1513: {name}")
        mark = tf.image.resize(original_mark[:, 540:1620, None].astype(np.uint8), [IMAGE_SIZE, IMAGE_SIZE], method="nearest").numpy()[:, :, 0].astype(bool)
        if not mark.any():
            raise ValueError(f"No nurse mark survives the model crop/resize: {name}")
        y, x = np.where(original_mark)
        center = (round((float(x.mean()) - 540) * IMAGE_SIZE / 1080), round(float(y.mean()) * IMAGE_SIZE / 1080))
        nurses.append(dict(name=name, color=color, mask=mark, center=center))
    return clean, nurses


def add_salt_pepper(clean, amount, seed):
    """Corrupt distinct full-resolution pixels; return a copy and selected count."""
    noisy = clean.copy()
    count = round(clean.size * amount)
    selected = np.random.default_rng(seed).choice(clean.size, size=count, replace=False)
    noisy.flat[selected[:count // 2]] = 0
    noisy.flat[selected[count // 2:]] = 255
    return noisy, count


def predict_mask(pixels, predict):
    tensor = tf.cast(pixels[:, :, None], tf.float32) / 127.5 - 1
    tensor = tf.image.resize(tensor[:, 540:1620], [IMAGE_SIZE, IMAGE_SIZE])
    probabilities = predict(keras_tensor=tf.expand_dims(tensor, 0))["output_0"]
    tf.debugging.assert_all_finite(probabilities, "Invalid model output")
    if tuple(probabilities.shape) != (1, IMAGE_SIZE, IMAGE_SIZE, 3):
        raise ValueError(f"Unexpected prediction shape: {probabilities.shape}")
    labels = np.argmax(probabilities.numpy()[0], axis=-1).astype(np.uint8)
    model_input = np.clip((tensor.numpy()[:, :, 0] + 1) * 127.5, 0, 255).astype(np.uint8)
    return labels, model_input


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noise-amount", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--median-size", type=int, default=3)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT.parent / "nurse_noise_demo")
    args = parser.parse_args()
    if not 0 <= args.noise_amount <= 1:
        parser.error("Noise amount must be between 0 and 1.")
    if args.median_size < 3 or args.median_size % 2 == 0:
        parser.error("Median size must be an odd integer of at least 3.")
    args.output.mkdir(parents=True, exist_ok=True)
    downloads = PROJECT_ROOT.parent
    clean, nurses = load_reference(downloads)
    for nurse in nurses:
        save(args.output / f"nurse_mask_{nurse['name'].lower()}.png", nurse["mask"].astype(np.uint8) * 255)

    noisy, count = add_salt_pepper(clean, args.noise_amount, args.seed)
    denoised = cv2.medianBlur(noisy, args.median_size)
    # Filtering the clean image separately checks whether smoothing alone
    # changes performance, independent of its ability to remove noise.
    clean_filtered = cv2.medianBlur(clean, args.median_size)
    conditions = {"clean": clean, "noisy": noisy, "noisy_median": denoised, "clean_median_control": clean_filtered}
    display_names = {"clean": "Clean baseline", "noisy": f"Salt-and-pepper noise ({args.noise_amount:.1%})", "noisy_median": f"Same noise + median {args.median_size}x{args.median_size}", "clean_median_control": "Clean + median control"}
    print("Running four clean/noisy/filter conditions on image 1513...", flush=True)
    model = tf.saved_model.load(str(PROJECT_ROOT / "edgeai/models/unet_multi"))
    predict = model.signatures["serving_default"]
    rows, coverage_by_condition, displays = [], {}, {}
    for condition, pixels in conditions.items():
        labels, model_input = predict_mask(pixels, predict)
        if condition == "clean":
            reference = downloads / "nurse_reference/predicted_labels_1513.png"
            if reference.is_file() and not np.array_equal(labels, cv2.imread(str(reference), cv2.IMREAD_GRAYSCALE)):
                raise ValueError("Clean prediction differs from the previously verified reference.")
        predicted = labels == VEIN_LABEL
        overlay = (cv2.cvtColor(model_input, cv2.COLOR_GRAY2BGR).astype(float) * .55).astype(np.uint8)
        overlay[predicted] = (0, 255, 255)
        coverage_by_condition[condition] = {}
        for index, nurse in enumerate(nurses, 1):
            denominator = int(nurse["mask"].sum())
            overlap = int((nurse["mask"] & predicted).sum())
            coverage = overlap / denominator
            coverage_by_condition[condition][nurse["name"]] = coverage
            baseline = coverage_by_condition["clean"][nurse["name"]]
            noisy_coverage = coverage_by_condition.get("noisy", {}).get(nurse["name"])
            rows.append(dict(condition=condition, nurse=nurse["name"], nurse_pixels=denominator, overlap_pixels=overlap, coverage=coverage, change_from_clean_pp=100 * (coverage - baseline), change_from_noisy_pp=100 * (coverage - noisy_coverage) if noisy_coverage is not None else ""))
            cv2.circle(overlay, nurse["center"], 10, nurse["color"], 2, cv2.LINE_AA)
            point = (nurse["center"][0] + 12, nurse["center"][1] - 8)
            cv2.putText(overlay, str(index), point, cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(overlay, str(index), point, cv2.FONT_HERSHEY_SIMPLEX, .5, nurse["color"], 1, cv2.LINE_AA)
        save(args.output / f"{condition}_full_input.png", pixels)
        save(args.output / f"{condition}_model_input.png", model_input)
        save(args.output / f"{condition}_predicted_labels.png", labels)
        save(args.output / f"{condition}_prediction_nurses.png", overlay)
        displays[condition] = (cv2.cvtColor(model_input, cv2.COLOR_GRAY2BGR), overlay)
        print(condition, {n: f"{c:.2%}" for n, c in coverage_by_condition[condition].items()}, flush=True)

    with (args.output / "scores.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summaries = []
    for condition, values in coverage_by_condition.items():
        summaries.append(dict(condition=condition, mean_nurse_coverage=float(np.mean(list(values.values())))))
    panels = []
    for condition in ("clean", "noisy", "noisy_median"):
        input_panel, overlay = displays[condition]
        header = np.full((90, IMAGE_SIZE, 3), 245, dtype=np.uint8)
        cv2.putText(header, display_names[condition], (10, 28), cv2.FONT_HERSHEY_SIMPLEX, .6, (20, 20, 20), 2, cv2.LINE_AA)
        percentages = coverage_by_condition[condition]
        line = " | ".join(f"{i}: {percentages[n['name']]:.1%}" for i, n in enumerate(nurses, 1))
        cv2.putText(header, line, (10, 53), cv2.FONT_HERSHEY_SIMPLEX, .48, (20, 20, 20), 1, cv2.LINE_AA)
        cv2.putText(header, "Top: input | Bottom: veins + fixed nurse locations", (10, 76), cv2.FONT_HERSHEY_SIMPLEX, .44, (40, 40, 40), 1, cv2.LINE_AA)
        panels.append(np.vstack((header, input_panel, overlay)))
    save(args.output / "comparison.png", np.hstack(panels))
    summary = dict(
        image_id="1513", nurse_sample="muestra_0.png", noise_type="salt_and_pepper", noise_amount=args.noise_amount,
        noise_seed=args.seed, selected_noise_pixels=count, actually_changed_pixels=int(np.count_nonzero(noisy != clean)),
        median_size=args.median_size, noise_stage="Full-resolution preprocessed grayscale image, before normalization, crop, and resize.",
        coverage="Per-nurse intersection / original nurse mark pixels; marks include all colors, detected against the verified original image. Mean is across three nurses for one image, not across the validation dataset.",
        display="Yellow: predicted veins. Rings enlarged for display only: 1 Aleyda red, 2 Danithsa cyan, 3 Paula orange.",
        conditions=summaries,
        limitations="Single-image demonstration using the current TensorFlow model, not a reproduction of the authors' 83% experiment. Denoising may improve or worsen coverage.",
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Output: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
