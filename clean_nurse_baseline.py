import csv
import hashlib
from pathlib import Path

import numpy as np
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parent
IMAGE_SIZE = 512
VEIN_LABEL = 2

manifest_path = PROJECT_ROOT / "evaluation_set.csv"
nurse_path = PROJECT_ROOT / "evaluation_images/nurse_evaluation_pairs.csv"
results_path = PROJECT_ROOT / "evaluation_images/clean_baseline_results.csv"
summary_path = PROJECT_ROOT / "evaluation_images/clean_baseline_summary.csv"

def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))

def score_point(labels, model_x, model_y):
    predicted_class = int(labels[model_y, model_x])
    if predicted_class == VEIN_LABEL:
        identified = "YES"
    else:
        identified = "NO"
    return predicted_class, identified

def hash_model(saved_model):
    digest = hashlib.sha256()
    paths = [
        saved_model / "saved_model.pb",
        *sorted((saved_model / "variables").glob("*")),
    ]
    for path in paths:
        digest.update(path.relative_to(saved_model).as_posix().encode("utf-8"))
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()

def main():
    images = read_csv(manifest_path)
    nurses = read_csv(nurse_path)

    grouped = {}
    for row in nurses:
        image_id = row["image_id"]
        if image_id not in grouped:
            grouped[image_id] = []
        grouped[image_id].append(row)

    saved_model = PROJECT_ROOT / "edgeai/models/unet_multi"
    model_sha256 = hash_model(saved_model)
    print("Loading model once; starting clean inference...", flush=True)
    model = tf.saved_model.load(str(saved_model))
    predict = model.signatures["serving_default"]
    fields = [
        'image_id', 'nurse_sample', 'nurse', 'condition',
        'degradation', 'intensity', 'assigned_noise_amount', 'noise_applied',
        'point_status', 'original_x', 'original_y', 'model_x',
        'model_y', 'predicted_class', 'identified', 'vein_score',
        'excluded_reason', 'input_image', 'image_sha256',
    ]
    results_path.parent.mkdir(parents=True, exist_ok=True)
    partial = results_path.with_suffix(".partial.csv")
    results = []
    with partial.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, image in enumerate(images, 1):
            path = PROJECT_ROOT / image["input_image"]
            encoded = path.read_bytes()
            img = tf.io.decode_png(encoded, channels=1)
            y0, y1 = int(image["roi_y_start"]), int(image["roi_y_stop_exclusive"])
            x0, x1 = int(image["roi_x_start"]), int(image["roi_x_stop_exclusive"])
            tensor = tf.cast(img, tf.float32) / 127.5 - 1.0
            tensor = tf.image.resize(tensor[y0:y1, x0:x1], [IMAGE_SIZE, IMAGE_SIZE])
            output = predict(keras_tensor=tf.expand_dims(tensor, 0))["output_0"]
            scores = output.numpy()[0]
            labels = np.argmax(scores, axis=-1)
            for nurse in grouped[image["image_id"]]:
                result = {field: nurse.get(field, "") for field in fields}
                result.update(
                    condition="clean",
                    noise_applied="false",
                    input_image=image["input_image"],
                    image_sha256=hashlib.sha256(encoded).hexdigest(),
                )
                if nurse["point_status"] == "valid_point":
                    x, y = int(nurse["model_x"]), int(nurse["model_y"])
                    predicted_class, identified = score_point(labels, x, y)
                    result.update(predicted_class=predicted_class, identified=identified, vein_score=float(scores[y, x, VEIN_LABEL]))
                else:
                    result.update(identified="EXCLUDED", excluded_reason=nurse["point_status"])
                results.append(result)
                writer.writerow(result)
            stream.flush()
            if index % 10 == 0 or index == len(images):
                hits = sum(r["identified"] == "YES" for r in results)
                scored = sum(r["identified"] in ("YES", "NO") for r in results)
                print(f"[{index}/384] {hits}/{scored} nurse points identified so far", flush=True)
    partial.replace(results_path)
    groups = [("overall", "all", results)]
    for name in ("Aleyda", "Danithsa", "Paula"):
        rows = [row for row in results if row["nurse"] == name]
        groups.append(("nurse", name, rows))
    for noise in ("dead_pixel", "hot_pixel", "salt_and_pepper"):
        for level in ("low", "medium", "high"):
            rows = [row for row in results if row["degradation"] == noise and row["intensity"] == level]
            groups.append(("assigned_folder", noise + "/" + level, rows))
    summary = []
    for scope, group_name, rows in groups:
        hits = sum(r["identified"] == "YES" for r in rows)
        misses = sum(r["identified"] == "NO" for r in rows)
        excluded = sum(r["identified"] == "EXCLUDED" for r in rows)
        summary.append({
            'scope': scope,
            'group': group_name,
            'condition': 'clean',
            'images': len({r['image_id'] for r in rows}),
            'valid_nurse_points': hits + misses,
            'identified_yes': hits,
            'identified_no': misses,
            'excluded': excluded,
            'point_hit_rate_percent': 100 * hits / (hits + misses) if hits + misses else '',
            'model_sha256': model_sha256,
            'roi': 'rows 0:1080; columns 540:1620; resize 512x512',
            'scoring': 'YES iff predicted class is 2 at the fixed nurse point; no tolerance radius',
        })
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_summary = summary_path.with_suffix(".partial.csv")
    with temporary_summary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    temporary_summary.replace(summary_path)
    overall = summary[0]
    print(f"Clean baseline: {overall['identified_yes']}/{overall['valid_nurse_points']} = {overall['point_hit_rate_percent']:.2f}%; excluded={overall['excluded']}", flush=True)
    print(f"Results: {results_path.resolve()}\nSummary: {summary_path.resolve()}", flush=True)

if __name__ == "__main__":
    main()
