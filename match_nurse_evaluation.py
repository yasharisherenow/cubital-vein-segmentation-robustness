"""Find nurse samples whose underlying image belongs to evaluation_set.csv.

Filenames differ between datasets, so use image fingerprints for candidates,
then verify pixel agreement with the clean grayscale NIR original. Export only
verified pairs; retain a report for every nurse sample searched.
"""

import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parent


def write_csv(path, rows, fields=None):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fingerprint(image):
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.resize(image, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=PROJECT / "evaluation_set.csv")
    parser.add_argument("--dataset", type=Path, default=PROJECT.parent / "final_dataset/final_dataset")
    parser.add_argument("--output", type=Path, default=PROJECT.parent / "nurse_evaluation_overlap")
    parser.add_argument("--all-originals", action="store_true", help="Match against every clean original in the dataset, rather than only the current evaluation manifest.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.all_originals:
        evaluation = [dict(image_id=p.stem, preprocessed_image=f"preprocessed_images/{p.name}", mask=f"masks/{p.name}") for p in sorted((args.dataset / "nir_images").glob("*.png"), key=lambda p: int(p.stem))]
    else:
        with args.manifest.open(newline="", encoding="utf-8-sig") as stream:
            evaluation = list(csv.DictReader(stream))
    if not evaluation or len({r["image_id"] for r in evaluation}) != len(evaluation):
        raise ValueError("Evaluation manifest must contain unique image IDs.")

    @lru_cache(maxsize=32)
    def original_gray(image_id):
        path = args.dataset / "nir_images" / f"{image_id}.png"
        raw = cv2.imread(str(path))
        if raw is None:
            raise FileNotFoundError(path)
        return cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)

    print(f"Indexing {len(evaluation)} {'dataset originals' if args.all_originals else 'evaluation images'}...", flush=True)
    image_ids = np.array([row["image_id"] for row in evaluation])
    source_stats = np.array([(p.stat().st_size, p.stat().st_mtime_ns) for p in [args.dataset / "nir_images" / f"{row['image_id']}.png" for row in evaluation]], dtype=np.int64)
    cache_path = args.output / "original_fingerprints.npz"
    fingerprints = None
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as cached:
            if np.array_equal(cached["image_ids"], image_ids) and np.array_equal(cached["source_stats"], source_stats):
                fingerprints = cached["fingerprints"]
    if fingerprints is None:
        fingerprint_rows = []
        for index, row in enumerate(evaluation, 1):
            fingerprint_rows.append(fingerprint(original_gray(row["image_id"])))
            if index % 500 == 0:
                print(f"Indexed {index}/{len(evaluation)} clean originals", flush=True)
        fingerprints = np.stack(fingerprint_rows)
        np.savez_compressed(cache_path, image_ids=image_ids, source_stats=source_stats, fingerprints=fingerprints)
    archives = {name: ZipFile(PROJECT.parent / f"validation_{name.lower()}.zip") for name in ("Aleyda", "Danithsa", "Paula")}
    try:
        members = {name: {Path(m).name: m for m in archive.namelist() if m.lower().endswith(".png") and not m.startswith("__MACOSX/")} for name, archive in archives.items()}
        sample_names = sorted(members["Aleyda"], key=lambda n: int(Path(n).stem.split("_")[-1]))
        reports, matched, aliases_by_sample = [], [], {}
        for index, sample in enumerate(sample_names, 1):
            annotated = cv2.imdecode(np.frombuffer(archives["Aleyda"].read(members["Aleyda"][sample]), np.uint8), cv2.IMREAD_COLOR)
            distances = np.mean(np.abs(fingerprints - fingerprint(annotated)), axis=1)
            candidates = np.unique(np.concatenate((np.argsort(distances)[:3], np.flatnonzero(distances <= float(distances.min()) + 1e-6))))
            candidates = sorted(candidates, key=lambda i: float(distances[int(i)]))
            verified = []
            best_fraction = 0.0
            background = np.all(annotated == annotated[:, :, :1], axis=-1)
            for candidate in candidates:
                row = evaluation[int(candidate)]
                gray = original_gray(row["image_id"])
                if annotated.shape[:2] != gray.shape:
                    continue
                equal = np.all(annotated == gray[:, :, None], axis=-1)
                fraction = float(equal.mean())
                best_fraction = max(best_fraction, fraction)
                # Tight agreement is an identity check: only a small marking
                # can differ, never a merely similar photograph of the arm.
                # Unmarked pixels must be exact, not just visually similar.
                background_mismatches = int(np.count_nonzero((~equal) & background))
                if fraction >= .999 and background_mismatches == 0:
                    verified.append((row, fraction))
            if len(verified) > 1:
                first_row = verified[0][0]
                first_raw = (args.dataset / "nir_images" / f"{first_row['image_id']}.png").read_bytes()
                first_input = (args.dataset / first_row["preprocessed_image"]).read_bytes()
                identical_inputs = all((args.dataset / "nir_images" / f"{r['image_id']}.png").read_bytes() == first_raw and (args.dataset / r["preprocessed_image"]).read_bytes() == first_input for r, _ in verified)
                if not identical_inputs:
                    raise ValueError(f"Ambiguous nonidentical clean image match: {sample}: {[(r['image_id'], f) for r, f in verified]}")
                verified.sort(key=lambda item: int(item[0]["image_id"]))
            aliases_by_sample[sample] = [r["image_id"] for r, _ in verified]
            report = dict(nurse_sample=sample, status="matched" if verified else "not_matched_to_evaluation_set", evaluation_image_id=verified[0][0]["image_id"] if verified else "", original_id_aliases=json.dumps(aliases_by_sample[sample]), best_exact_pixel_fraction=best_fraction, closest_fingerprint_image=evaluation[int(candidates[0])]["image_id"], closest_fingerprint_distance=float(distances[int(candidates[0])]))
            reports.append(report)
            if verified:
                row, fraction = verified[0]
                matched.append((sample, row))
                print(f"MATCH {sample} -> evaluation image {row['image_id']} ({fraction:.6%} identical pixels)", flush=True)
            if index % 50 == 0 or index == len(sample_names):
                print(f"Searched {index}/{len(sample_names)} nurse samples; matches={len(matched)}", flush=True)

        if not args.all_originals and len({row["image_id"] for _, row in matched}) != len(matched):
            raise ValueError("Multiple nurse samples map to one evaluation image; inspect before scoring.")
        write_csv(args.output / "matching_report.csv", reports)
        pairs = []
        annotations = []
        for match_index, (sample, row) in enumerate(matched, 1):
            image_id = row["image_id"]
            gray = original_gray(image_id)
            original_input = args.dataset / row["preprocessed_image"]
            input_path = original_input if args.all_originals else PROJECT / "evaluation_images" / row["degradation"] / row["intensity"] / f"{image_id}.png"
            if input_path.read_bytes() != original_input.read_bytes():
                raise ValueError(f"Evaluation input is not a clean copy of the original: {input_path}")
            for name, archive in archives.items():
                if sample not in members[name]:
                    annotations.append(dict(nurse_sample=sample, image_id=image_id, nurse=name, status="missing_annotation", changed_pixels="", components="", largest_components=""))
                    continue
                data = archive.read(members[name][sample])
                image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if image is None or image.shape[:2] != gray.shape:
                    raise ValueError(f"Annotation dimensions differ: {name}/{sample}")
                changed = np.any(image != gray[:, :, None], axis=-1)
                if float(np.mean(~changed)) < .999:
                    annotations.append(dict(nurse_sample=sample, image_id=image_id, nurse=name, status="annotation_does_not_match_original", changed_pixels=int(changed.sum()), components="", largest_components=""))
                    continue
                count, _, stats, _ = cv2.connectedComponentsWithStats(changed.astype(np.uint8), connectivity=8)
                sizes = sorted(stats[1:, cv2.CC_STAT_AREA].tolist(), reverse=True)
                annotation_path = args.output / "annotations" / name.lower() / sample
                annotation_path.parent.mkdir(parents=True, exist_ok=True)
                annotation_path.write_bytes(data)
                status = "verified" if changed.any() else "no_marking"
                annotations.append(dict(nurse_sample=sample, image_id=image_id, nurse=name, status=status, changed_pixels=int(changed.sum()), components=count - 1, largest_components=json.dumps(sizes[:8])))
                pairs.append(dict(image_id=image_id, nurse_sample=sample, nurse=name, input_image=str(input_path.resolve()), raw_image=str((args.dataset / "nir_images" / f"{image_id}.png").resolve()), annotation_image=str(annotation_path.resolve()), status=status, unchanged_fraction=float(np.mean(~changed)), original_id_aliases=json.dumps(aliases_by_sample[sample])))
            if match_index % 50 == 0 or match_index == len(matched):
                print(f"Verified and saved annotations for {match_index}/{len(matched)} matched images", flush=True)
        pair_fields = ["image_id", "nurse_sample", "nurse", "input_image", "raw_image", "annotation_image", "status", "unchanged_fraction", "original_id_aliases"]
        write_csv(args.output / "matched_pairs.csv", pairs, pair_fields)
        audit_fields = ["nurse_sample", "image_id", "nurse", "status", "changed_pixels", "components", "largest_components"]
        write_csv(args.output / "annotation_audit.csv", annotations, audit_fields)
        result = dict(evaluation_images=len(evaluation), nurse_samples_searched=len(sample_names), matched_images=len(matched), matched_image_ids=sorted([int(row["image_id"]) for _, row in matched]), verified_nurse_image_pairs=sum(p["status"] == "verified" for p in pairs), unmarked_pairs=sum(p["status"] == "no_marking" for p in pairs), other_annotation_issues=[r for r in annotations if r["status"] not in ("verified", "no_marking")], verification="At least 99.9% of full-resolution pixels exactly match the grayscale clean NIR original, including all three channels. Evaluation inputs are byte-identical to original clean preprocessed inputs.")
        result["duplicate_original_id_aliases"] = {s: ids for s, ids in aliases_by_sample.items() if len(ids) > 1}
        result["unique_canonical_original_ids"] = len({row["image_id"] for _, row in matched})
        (args.output / "matching_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2), flush=True)
    finally:
        for archive in archives.values():
            archive.close()


if __name__ == "__main__":
    main()
