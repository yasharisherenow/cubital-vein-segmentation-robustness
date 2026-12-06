"""Show one clean inference next to the three nurses' actual selected locations.

This is a visual reference using the current TensorFlow model, not a
reproduction of the authors' PyTorch validation experiment.
"""

import json
import os
from pathlib import Path
from zipfile import ZipFile

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np
import tensorflow as tf

from baseline import PROJECT_ROOT, IMAGE_SIZE, VEIN_LABEL


def save(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not save {path}")


def main():
    downloads = PROJECT_ROOT.parent
    dataset = downloads / "final_dataset/final_dataset"
    output = downloads / "nurse_reference"
    output.mkdir(exist_ok=True)
    raw_path = dataset / "nir_images/1513.png"
    input_path = dataset / "preprocessed_images/1513.png"
    raw_bgr = cv2.imread(str(raw_path), cv2.IMREAD_COLOR)
    if raw_bgr is None:
        raise FileNotFoundError(raw_path)
    # Match the grayscale conversion used for the nurse images. Decoding
    # directly as grayscale can differ by one intensity value at other pixels.
    raw_gray = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2GRAY)
    base = cv2.cvtColor(raw_gray, cv2.COLOR_GRAY2BGR)
    nurses = []
    for nurse, color in [("Aleyda", (0, 0, 255)), ("Danithsa", (255, 255, 0)), ("Paula", (0, 165, 255))]:
        with ZipFile(downloads / f"validation_{nurse.lower()}.zip") as archive:
            entry = next(n for n in archive.namelist() if Path(n).name == "muestra_0.png")
            data = archive.read(entry)
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape != base.shape:
            raise ValueError(f"Invalid annotation dimensions for {nurse}")
        changes = np.any(image != base, axis=-1)
        unchanged = float(np.mean(~changes))
        if unchanged < 0.999:
            raise ValueError(f"Annotation does not match clean image 1513: {nurse}")
        y, x = np.where(changes)
        if len(x) == 0:
            raise ValueError(f"No annotation pixels found for {nurse}")
        # A nurse's colored dot may include antialiasing. Comparing against the
        # verified clean grayscale original locates all changed pixels, including
        # Danithsa's blue dot, which a red-only threshold would miss.
        nurses.append(dict(name=nurse, color=color, mask=changes, center=(float(x.mean()), float(y.mean())), unchanged=unchanged))
        save(output / f"muestra_0_{nurse.lower()}.png", image)

    image = tf.io.decode_png(tf.io.read_file(str(input_path)), channels=1)
    image = tf.cast(image, tf.float32) / 127.5 - 1
    image = tf.image.resize(image[:, 540:1620], [IMAGE_SIZE, IMAGE_SIZE])
    print("Loading current TensorFlow model; clean input is preprocessed_images/1513.png", flush=True)
    model = tf.saved_model.load(str(PROJECT_ROOT / "edgeai/models/unet_multi"))
    probabilities = model.signatures["serving_default"](keras_tensor=tf.expand_dims(image, 0))["output_0"]
    tf.debugging.assert_all_finite(probabilities, "Invalid model output")
    if tuple(probabilities.shape) != (1, IMAGE_SIZE, IMAGE_SIZE, 3):
        raise ValueError(f"Unexpected prediction dimensions: {probabilities.shape}")
    labels = np.argmax(probabilities.numpy()[0], axis=-1).astype(np.uint8)
    model_input = np.clip((image.numpy()[:, :, 0] + 1) * 127.5, 0, 255).astype(np.uint8)
    input_bgr = cv2.cvtColor(model_input, cv2.COLOR_GRAY2BGR)
    save(output / "clean_1513_grayscale.png", raw_gray)
    save(output / "model_input_1513.png", model_input)
    save(output / "predicted_labels_1513.png", labels)
    palette = np.array([[0, 0, 0], [90, 45, 20], [0, 255, 255]], dtype=np.uint8)
    save(output / "predicted_colored_1513.png", palette[labels])

    def draw_nurses(panel, zoom_origin=None):
        panel = panel.copy()
        for number, nurse in enumerate(nurses, 1):
            x, y = nurse["center"]
            if zoom_origin is None:
                point = (round((x - 540) * IMAGE_SIZE / 1080), round(y * IMAGE_SIZE / 1080))
            else:
                point = (round((x - zoom_origin[0]) * 2), round((y - zoom_origin[1]) * 2))
            cv2.circle(panel, point, 10, nurse["color"], 2, cv2.LINE_AA)
            cv2.putText(panel, str(number), (point[0] + 12, point[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(panel, str(number), (point[0] + 12, point[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, .5, nurse["color"], 1, cv2.LINE_AA)
        return panel

    overlay = (input_bgr.astype(float) * .55).astype(np.uint8)
    overlay[labels == VEIN_LABEL] = (0, 255, 255)
    locations = draw_nurses(input_bgr)
    overlay = draw_nurses(overlay)
    panels = []
    for title, subtitle, panel in [
        ("Clean image into the model", "1513.png | grayscale + CLAHE | model crop", input_bgr),
        ("Nurses' selected locations", "1 Aleyda (red) | 2 Danithsa (cyan) | 3 Paula (orange)", locations),
        ("Model prediction + nurse locations", "Yellow: predicted vein | rings: nurse locations", overlay),
    ]:
        header = np.full((84, IMAGE_SIZE, 3), 245, dtype=np.uint8)
        cv2.putText(header, title, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, .60, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.putText(header, subtitle, (10, 53), cv2.FONT_HERSHEY_SIMPLEX, .43, (20, 20, 20), 1, cv2.LINE_AA)
        cv2.putText(header, "Location rings enlarged for visibility only", (10, 74), cv2.FONT_HERSHEY_SIMPLEX, .40, (60, 60, 60), 1, cv2.LINE_AA)
        panels.append(np.vstack((header, panel)))
    save(output / "clean_input_nurses_prediction.png", np.hstack(panels))

    # A shared close-up lets the reader inspect tiny dots without altering the
    # actual model prediction or inflating any annotations for metric scoring.
    cx = round(np.mean([n["center"][0] for n in nurses]))
    cy = round(np.mean([n["center"][1] for n in nurses]))
    x0, y0 = min(max(cx - 128, 0), raw_gray.shape[1] - 256), min(max(cy - 128, 0), raw_gray.shape[0] - 256)
    predicted_full = cv2.resize(labels, (1080, 1080), interpolation=cv2.INTER_NEAREST)
    clean_zoom = cv2.resize(base[y0:y0 + 256, x0:x0 + 256], (512, 512))
    predicted_zoom = cv2.resize(predicted_full[y0:y0 + 256, x0 - 540:x0 - 540 + 256], (512, 512), interpolation=cv2.INTER_NEAREST)
    overlay_zoom = (clean_zoom.astype(float) * .55).astype(np.uint8)
    overlay_zoom[predicted_zoom == VEIN_LABEL] = (0, 255, 255)
    save(output / "nurse_locations_closeup.png", np.hstack((draw_nurses(clean_zoom, (x0, y0)), draw_nurses(overlay_zoom, (x0, y0)))))
    details = dict(
        sample="muestra_0.png", dataset_image_id="1513", raw_image=str(raw_path), clean_model_input=str(input_path),
        model=str(PROJECT_ROOT / "edgeai/models/unet_multi"),
        note="Visual reference only, using the current TensorFlow model. Rings are enlarged for visibility. No noise or annotation pixels were fed to the model. This does not reproduce the reported 83% PyTorch validation.",
        nurses=[dict(name=n["name"], location_xy=n["center"], changed_annotation_pixels=int(n["mask"].sum()), unchanged_fraction=n["unchanged"]) for n in nurses],
    )
    (output / "reference.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(details, indent=2), flush=True)
    print(f"Reference image: {output / 'clean_input_nurses_prediction.png'}", flush=True)


if __name__ == "__main__":
    main()
