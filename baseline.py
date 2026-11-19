import argparse
import csv
from pathlib import Path
import numpy as np
import tensorflow as tf
PROJECT_ROOT = Path(__file__).resolve().parent
IMAGE_SIZE = 512
VEIN_LABEL = 2
def load_evaluation_set(manifest_path, dataset_root):
    """Read the assignments and check that every image and mask exists."""
    with manifest_path.open(newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        required = {"image_id", "mask", "degradation", "intensity"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Evaluation CSV needs these columns: {sorted(required)}")
        rows = list(reader)
    if not rows:
        raise ValueError("The evaluation CSV is empty.")
    if len({row["image_id"] for row in rows}) != len(rows):
        raise ValueError("The evaluation CSV contains duplicate image IDs.")
    samples = []
    for row in rows:
        image_path = (
            PROJECT_ROOT
            / "evaluation_images"
            / row["degradation"]
            / row["intensity"]
            / f"{row['image_id']}.png"
        )
        mask_path = dataset_root / row["mask"]
        for path in (image_path, mask_path):
            if not path.is_file():
                raise FileNotFoundError(f"Missing image or mask: {path}")
        samples.append((row, image_path, mask_path))
    return samples
def prepare_sample(image_path, mask_path):
    """Match inference.py preprocessing and align the ground-truth mask."""
    image = tf.io.decode_png(tf.io.read_file(str(image_path)), channels=1)
    mask = tf.io.decode_png(tf.io.read_file(str(mask_path)), channels=1)
    if image.shape != mask.shape or image.shape[1] < 1620:
        raise ValueError(f"Image and mask need matching full-size dimensions: {image_path}")
    if not np.isin(mask.numpy(), [0, 1, 2]).all():
        raise ValueError(f"Expected mask labels 0, 1 and 2: {mask_path}")
    # Normalize, crop, and resize in the same order as inference.py.
    image = tf.cast(image, tf.float32) / 127.5 - 1.0
    image = tf.image.resize(image[:, 540:1620], [IMAGE_SIZE, IMAGE_SIZE])
    # Nearest-neighbour resizing preserves the discrete class labels.
    mask = tf.image.resize(
        mask[:, 540:1620],
        [IMAGE_SIZE, IMAGE_SIZE],
        method="nearest",
    )
    actual_veins = mask.numpy()[:, :, 0] == VEIN_LABEL
    return image, actual_veins
def calculate_scores(actual_veins, predicted_veins):
    """Return vein Dice and IoU, using 1.0 when both vein masks are empty."""
    intersection = int(np.count_nonzero(actual_veins & predicted_veins))
    total = int(np.count_nonzero(actual_veins) + np.count_nonzero(predicted_veins))
    union = total - intersection
    if total == 0:
        return 1.0, 1.0
    return 2.0 * intersection / total, intersection / union
def run_baseline(samples, predict):
    results = []
    for index, (row, image_path, mask_path) in enumerate(samples, start=1):
        image, actual_veins = prepare_sample(image_path, mask_path)
        outputs = predict(keras_tensor=tf.expand_dims(image, axis=0))
        probabilities = outputs["output_0"]
        tf.debugging.assert_all_finite(probabilities, "Model produced invalid values.")
        if tuple(probabilities.shape) != (1, IMAGE_SIZE, IMAGE_SIZE, 3):
            raise ValueError(f"Unexpected segmentation output shape: {probabilities.shape}")
        predicted_labels = np.argmax(probabilities.numpy()[0], axis=-1)
        dice, iou = calculate_scores(actual_veins, predicted_labels == VEIN_LABEL)
        results.append(
            {
                "image_id": row["image_id"],
                "degradation": row["degradation"],
                "intensity": row["intensity"],
                "dice": dice,
                "iou": iou,
            }
        )
        print(
            f"[{index}/{len(samples)}] Image {row['image_id']} "
            f"Dice={dice:.4f} IoU={iou:.4f}",
            flush=True,
        )
    return results
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=PROJECT_ROOT.parent / "final_dataset" / "final_dataset",
        help="Folder containing the original dataset's masks directory.",
    )
    parser.add_argument(
        "--manifest", type=Path, default=PROJECT_ROOT / "evaluation_set.csv"
    )
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "baseline_results.csv"
    )
    args = parser.parse_args()
    if args.output.resolve() == args.manifest.resolve():
        parser.error("The output CSV must have a different path from the evaluation CSV.")
    samples = load_evaluation_set(args.manifest, args.dataset_root)
    print(f"Loaded {len(samples)} evaluation images. Loading the model...", flush=True)
    model = tf.saved_model.load(str(PROJECT_ROOT / "edgeai" / "models" / "unet_multi"))
    results = run_baseline(samples, model.signatures["serving_default"])
    # Write the results after every selected image has been evaluated.
    with args.output.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file, fieldnames=["image_id", "degradation", "intensity", "dice", "iou"]
        )
        writer.writeheader()
        writer.writerows(results)
    print(f"\nMean vein Dice: {np.mean([row['dice'] for row in results]):.4f}")
    print(f"Mean vein IoU:  {np.mean([row['iou'] for row in results]):.4f}")
    print(f"Saved {len(results)} results to {args.output.resolve()}")
if __name__ == "__main__":
    main()
