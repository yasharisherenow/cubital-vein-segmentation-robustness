"""HISTORICAL: prepare and activate the earlier nurse-based evaluation layout.

This script can replace the current manifest with an incompatible older schema.
See HISTORICAL.md. Execution requires --allow-historical-overwrite; the reported
experiment uses the prepared inputs with clean_nurse_baseline.py and stress-test.py.
"""

import argparse
import csv
import hashlib
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parent


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def preserve(path, preferred_name):
    """Retain the previous file, without overwriting an existing backup."""
    if not path.is_file():
        return None
    content = path.read_bytes()
    target = path.with_name(preferred_name)
    if target.is_file() and target.read_bytes() != content:
        digest = hashlib.sha256(content).hexdigest()[:10]
        target = path.with_name(f"{Path(preferred_name).stem}_{digest}{path.suffix}")
    if not target.is_file():
        target.write_bytes(content)
    return str(target)


def recover_unmatched(sample, data_root):
    """Recover each clean grayscale pixel from two agreeing unmarked copies.

    No interpolation, inpainting, or estimated pixels are allowed. All pixels
    must have two identical grayscale donors from the independent annotations.
    """
    images, annotation_paths = {}, {}
    for nurse in ("Aleyda", "Danithsa", "Paula"):
        with ZipFile(PROJECT.parent / f"validation_{nurse.lower()}.zip") as archive:
            member = next(m for m in archive.namelist() if Path(m).name == sample)
            content = archive.read(member)
        annotation_path = data_root / "annotations" / nurse.lower() / sample
        annotation_path.parent.mkdir(parents=True, exist_ok=True)
        annotation_path.write_bytes(content)
        images[nurse] = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
        annotation_paths[nurse] = annotation_path
    shapes = {image.shape for image in images.values()}
    if len(shapes) != 1:
        raise ValueError(f"Cannot recover differently sized annotation images: {sample}")
    names = list(images)
    recovered = np.zeros(next(iter(images.values())).shape[:2], np.uint8)
    covered = np.zeros(recovered.shape, bool)
    for i, j in ((0, 1), (0, 2), (1, 2)):
        first, second = images[names[i]], images[names[j]]
        gray_first = np.all(first == first[:, :, :1], axis=-1)
        gray_second = np.all(second == second[:, :, :1], axis=-1)
        disagreement = gray_first & gray_second & np.any(first != second, axis=-1)
        if disagreement.any():
            raise ValueError(f"Unmarked grayscale backgrounds disagree: {sample}")
        agreed = gray_first & gray_second & np.all(first == second, axis=-1)
        recovered[agreed] = first[:, :, 0][agreed]
        covered |= agreed
    if not covered.all():
        raise ValueError(f"Cannot recover {int((~covered).sum())} pixels without estimation: {sample}")
    raw_path = data_root / "recovered_clean_grayscale" / sample
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(raw_path), recovered):
        raise OSError(raw_path)
    rows = []
    for nurse, image in images.items():
        changed = np.any(image != recovered[:, :, None], axis=-1)
        if np.mean(~changed) < .999:
            raise ValueError(f"Recovered background is not a valid match: {nurse}/{sample}")
        rows.append(dict(image_id=Path(sample).stem, original_image_id="", nurse_sample=sample, nurse=nurse, input_image="", raw_image=str(raw_path.resolve()), annotation_image=str(annotation_paths[nurse].resolve()), status="verified" if changed.any() else "no_marking", unchanged_fraction=float(np.mean(~changed)), original_id_aliases="[]", clean_source="two_agreeing_unmarked_annotation_copies_per_pixel"))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PROJECT.parent / "nurse_evaluation_384")
    parser.add_argument("--dataset", type=Path, default=PROJECT.parent / "final_dataset/final_dataset")
    parser.add_argument("--skip-matching", action="store_true")
    parser.add_argument("--allow-historical-overwrite", action="store_true",
                        help="Opt into the historical workflow, which replaces the active manifest with an older layout; see HISTORICAL.md.")
    args = parser.parse_args()
    if not args.allow_historical_overwrite:
        parser.error("Historical workflow disabled: this script can replace evaluation_set.csv with an incompatible layout. See HISTORICAL.md. Explicit archival execution requires --allow-historical-overwrite.")
    if not args.skip_matching:
        subprocess.run([sys.executable, str(PROJECT / "match_nurse_evaluation.py"), "--all-originals", "--dataset", str(args.dataset), "--output", str(args.data)], check=True)
    matching = json.loads((args.data / "matching_summary.json").read_text(encoding="utf-8"))
    pairs = read_csv(args.data / "matched_pairs.csv")
    report = read_csv(args.data / "matching_report.csv")
    if matching["nurse_samples_searched"] != 384 or len(report) != 384:
        raise ValueError("Expected the complete 384-sample matching report.")
    recovered_samples = []
    for row in report:
        if row["status"] != "matched":
            pairs.extend(recover_unmatched(row["nurse_sample"], args.data))
            recovered_samples.append(row["nurse_sample"])
    if len(pairs) != 384 * 3:
        raise ValueError("Expected all three nurse annotation files for all 384 images.")
    if any(p["status"] not in ("verified", "no_marking") for p in pairs):
        raise ValueError("Nurse annotations contain an unresolved matching issue.")
    metadata = {r[""]: r for r in read_csv(args.dataset / "dataset.csv")}
    groups = {}
    for pair in pairs:
        groups.setdefault(pair["nurse_sample"], {})[pair["nurse"]] = pair
    if len(groups) != 384 or any(set(group) != {"Aleyda", "Danithsa", "Paula"} for group in groups.values()):
        raise ValueError("Image/nurse pairs are missing or duplicated.")

    active_rows, active_pairs = [], []
    input_folder = PROJECT / "evaluation_images/nurse_reference/clean"
    input_folder.mkdir(parents=True, exist_ok=True)
    input_hashes = set()
    prepared_folder = args.data / "preprocessed_images"
    prepared_folder.mkdir(parents=True, exist_ok=True)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    for index, (sample, group) in enumerate(sorted(groups.items(), key=lambda item: int(Path(item[0]).stem.split("_")[-1])), 1):
        image_id = Path(sample).stem
        original_id = group["Aleyda"].get("original_image_id", group["Aleyda"]["image_id"])
        raw_bgr = cv2.imread(group["Aleyda"]["raw_image"])
        gray = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2GRAY)
        source = prepared_folder / sample
        if not cv2.imwrite(str(source), clahe.apply(gray)):
            raise OSError(source)
        target = input_folder / f"{image_id}.png"
        if not target.is_file() or target.read_bytes() != source.read_bytes():
            shutil.copyfile(source, target)
        if target.read_bytes() != source.read_bytes():
            raise ValueError(f"Clean model input copy differs: {image_id}")
        for nurse, pair in group.items():
            if not Path(pair["annotation_image"]).is_file():
                raise FileNotFoundError(pair["annotation_image"])
            active_pairs.append({**pair, "image_id": image_id, "original_image_id": original_id, "input_image": str(target.resolve()), "clean_source": "two_agreeing_unmarked_annotation_copies_per_pixel" if sample in recovered_samples else "matched_dataset_original", "input_preprocessing": "grayscale_then_CLAHE_clip3_grid8"})
        person = metadata[original_id]["person_id"] if original_id else ""
        input_hashes.add(hashlib.sha256(target.read_bytes()).hexdigest())
        active_rows.append(dict(
            image_id=image_id, preprocessed_image=str(source.resolve()), mask=f"masks/{original_id}.png" if original_id else "",
            degradation="nurse_reference", intensity="clean", nurse_sample=group["Aleyda"]["nurse_sample"], person_id=person,
            original_image_id=original_id, original_id_aliases=group["Aleyda"].get("original_id_aliases", json.dumps([original_id])),
            input_image=str(target.resolve()), raw_image=group["Aleyda"]["raw_image"],
            nurse_aleyda=group["Aleyda"]["annotation_image"], nurse_danithsa=group["Danithsa"]["annotation_image"], nurse_paula=group["Paula"]["annotation_image"],
            primary_reference="nurse_selected_puncture_points", training_membership="unverified",
            clean_source="two_agreeing_unmarked_annotation_copies_per_pixel" if sample in recovered_samples else "matched_dataset_original", input_preprocessing="grayscale_then_CLAHE_clip3_grid8",
        ))
        if index % 100 == 0 or index == 384:
            print(f"Prepared {index}/384 clean evaluation inputs", flush=True)

    manifest_data = csv_bytes(active_rows)
    pairs_data = csv_bytes(active_pairs)
    # Stage everything before switching the active files.
    manifest_staged = PROJECT / "evaluation_set_nurse_384.csv"
    pairs_staged = PROJECT / "nurse_evaluation_pairs.csv"
    manifest_staged.write_bytes(manifest_data)
    if pairs_staged.exists() and pairs_staged.read_bytes() != pairs_data:
        preserve(pairs_staged, "nurse_evaluation_pairs_previous.csv")
    pairs_staged.write_bytes(pairs_data)
    active = PROJECT / "evaluation_set.csv"
    prior_backup = str(PROJECT / "evaluation_set_202.csv") if (PROJECT / "evaluation_set_202.csv").is_file() else None
    if active.is_file() and active.read_bytes() != manifest_data:
        previous_count = len(read_csv(active))
        if previous_count:
            prior_backup = preserve(active, f"evaluation_set_{previous_count}.csv")
    baseline_backup = None
    baseline = PROJECT / "baseline_results.csv"
    if baseline.is_file() and len(read_csv(baseline)) == 202:
        baseline_backup = preserve(baseline, "baseline_results_202.csv")
    active.write_bytes(manifest_data)
    (args.data / "evaluation_set.csv").write_bytes(manifest_data)
    (args.data / "nurse_evaluation_pairs.csv").write_bytes(pairs_data)
    summary = dict(
        evaluation_images=len(active_rows), nurse_annotation_files=len(active_pairs), unique_canonical_person_ids=len({r["person_id"] for r in active_rows if r["person_id"]}), unique_clean_input_files_by_content=len(input_hashes),
        active_manifest=str(active), nurse_pairs=str(pairs_staged), clean_inputs=str(input_folder),
        previous_evaluation_manifest=prior_backup, previous_baseline_results=baseline_backup,
        primary_reference="Nurse-selected puncture locations; exact fixed-point YES/NO checks.",
        source_image_matching=f"{matching['matched_images']} samples matched to dataset originals; {len(recovered_samples)} clean grayscale images recovered with exact two-source unmarked pixel agreement at every pixel.",
        recovered_samples=recovered_samples,
        preprocessing="Identical for all 384: OpenCV BGR-to-grayscale, then CLAHE clipLimit=3.0, tileGridSize=(8,8), matching the public nurse-validation notebook. Fresh baseline required; old preprocessed-image results are not reused.",
        training_membership="Unverified. Evaluation membership does not establish that the checkpoint never saw these images during training.",
        inference_status="Prepared and activated; 384-image inference has not been run.",
    )
    (args.data / "preparation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
