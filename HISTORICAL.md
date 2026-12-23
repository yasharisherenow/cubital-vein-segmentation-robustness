# Historical preparation and exploratory scripts

These files preserve the earlier workflow. They are retained for reference and are not entrypoints for the reported 1%, 5%, and 10% noise experiment with 5 × 5 median filtering.

| File | Historical role and limitations |
|---|---|
| `match_nurse_evaluation.py` | Matches nurse images to source originals. Requires the original dataset and annotation ZIP files at the original relative locations. |
| `prepare_nurse_evaluation.py` | Performs source preparation and writes an older manifest layout. It can replace `evaluation_set.csv` and writes nurse pairs to the project root, rather than the current canonical coordinate path. Execution now requires `--allow-historical-overwrite`. |
| `overlap_nurse_point_test.py` | Earlier point experiment with 20%, 40%, and 60% noise, five seeds, and a default 3 × 3 filter. Its helper imports depend on the historical chain below. |
| `roi_nurse_point_test.py` | Earlier single-image ROI experiment with the same exploratory defaults. Requires the historical reference data and helper modules. |
| `nurse_noise_reduction.py` | Earlier annotation-area coverage demonstration. Imports `baseline.py`, which is not included in this repository. Its metric and full-image noise placement differ from the reported fixed-point experiment. |
| `nurse_reference.py` | Earlier reference-image visualization. Also imports the unavailable `baseline.py` and expects source images and annotation ZIP files outside the repository. |

Changing those imports alone would not reproduce the reported experiment: these scripts also retain different paths, output schemas, and experiment settings.

`prepare_nurse_evaluation.py` exits before creating or replacing files unless explicitly opted into the historical workflow. Its opt-in flag does not make the old layout compatible with the current runner. Any archival execution should use a separate checkout with the original source material available.

For the reported experiment, use the prepared inputs and canonical coordinates already included in the repository:

- `evaluation_set.csv`
- `evaluation_images/nurse_evaluation_pairs.csv`
- `clean_nurse_baseline.py`
- `stress-test.py`
- `denoising.py`

Follow the [README quick start](README.md#quick-start). The active model, noise settings, scoring method, and saved results are unchanged.
