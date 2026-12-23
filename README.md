# CUBITAL Vein Segmentation Robustness

**Paper:** [How Robust Is CUBITAL to Pixel Noise?](CUBITAL_Paper.pdf) (PDF)

This repository evaluates the robustness of the pretrained vein-segmentation model released by [CUBITAL](https://github.com/EdwinTSalcedo/CUBITAL) under controlled pixel noise and median filtering.

The study addresses the following research question:

**How does pixel noise affect vein predictions at nurse-selected venipuncture locations, and to what extent does median filtering recover agreement at those locations?**

## Research objective

The experiment assesses input robustness using the released model without retraining.

Predictions are compared under four conditions:

1. Clean input.
2. Input with controlled noise.
3. The same noisy input after noise reduction.
4. Clean input after the same median filter, without adding noise.

Model weights and nurse reference coordinates remain fixed across conditions.

## Evaluation dataset

The evaluation collection contains **384 images annotated by three nurses**, yielding 1,152 image–nurse records.

Each usable annotation is represented by a fixed point derived from the nurse’s marking. Four records are excluded: three have multiple disconnected markings, and one has no marking. This leaves **1,148 usable nurse points**.

Of the 384 prepared images, 382 were matched to original dataset images. Two samples, muestra_210 and muestra_383, were reconstructed from agreeing unmarked pixel values in the nurse annotation copies, as recorded in the evaluation manifest. Their original dataset image IDs remain unmatched. Both samples are included in the reported results, and this difference in source preparation is a limitation of the evaluation collection.

Each reconstructed pixel required at least two annotation copies with identical grayscale values and no coloured marking at that position. Reconstruction stopped if any pixel lacked that agreement or if unmarked grayscale copies disagreed. No interpolation or estimated pixel values were used.

The annotation sources are available in CUBITAL’s [validation folder](https://drive.google.com/drive/folders/1itPFfEvblAsP4ZEBzYGGOGrxNw2REc06).

The prepared images are distributed across nine folders:

```text
evaluation_images/
├── dead_pixel/
│   ├── low/
│   ├── medium/
│   └── high/
├── hot_pixel/
│   ├── low/
│   ├── medium/
│   └── high/
└── salt_and_pepper/
    ├── low/
    ├── medium/
    └── high/
```

**Each image is stored once, for 384 images total.** The original folder assignments are retained for organization. The stress-test runner tests every image with all nine degradation/intensity combinations.

The stored images remain clean, meaning no artificial noise has been applied. They already include grayscale conversion and CLAHE preprocessing.

## Model and experimental protocol

Inference uses the released TensorFlow SavedModel at:

```text
edgeai/models/unet_multi/
```

Both the noisy-image experiment and the clean-filter control use a **5 × 5 median filter** by default. The filter is defined in `denoising.py` and imported by `stress-test.py` for both experimental modes. Completed outputs are stored in separate `_median5` files.

The model’s input region is the central square of the original image:

- Rows: `0:1080`.
- Columns: `540:1620`.
- Resized model input: `512 × 512`.

For each image, clean inference is run once before evaluating all three noise types at all three intensities:

1. **Clean:** inference on the prepared clean image.
2. **Noisy:** apply each degradation/intensity combination inside the input region, then run inference.
3. **Denoised:** apply a **5 × 5 median filter** to that same noisy region, then run inference.

Noise and filtering happen before resizing to the model’s input dimensions. Pixels outside the input region remain unchanged.

The noise functions are defined in `Dead-pixel-noise.py`, `Hot-pixel-noise.py`, and `Salt-and-pepper noise.py`. The stress-test script imports those functions and reads their intensity settings. Running a noise file directly opens a preview using the prepared `muestra_0` image and applies noise across the entire model-input square. Importing it does not read images or open windows.

| Degradation | Operation |
|---|---|
| Dead-pixel noise | Set selected pixels to black |
| Hot-pixel noise | Set selected pixels to white |
| Salt-and-pepper noise | Set selected pixels to black or white |

| Intensity | Fraction of model-input image pixels selected |
|---|---:|
| Low | 1% |
| Medium | 5% |
| High | 10% |

Pixels are selected without replacement across the entire model-input square, including its background. The percentage describes pixels selected for replacement; fewer pixels may actually change if some already have the replacement value. Salt-and-pepper noise divides the selected pixels approximately equally between black and white. Each variant starts from the clean image.

The completed runs use 5 × 5 median filtering at these noise levels.

The experiment used global seed `42` to derive a fixed seed for each image and test combination. These seeds are stored in the nine `*_seed` columns in `evaluation_set.csv` and read directly by the runner. Noisy and denoised images are generated in memory; the stored clean images are preserved.

This produces **3,456 noisy variants** (384 images × 3 noise types × 3 intensities), each paired with its denoised version. Every combination is evaluated against the same **1,148 usable nurse points**. The detailed CSV repeats each nurse record once per combination; pooled summaries count these repeated point trials separately from unique nurse points.

## Evaluation metric

Each reference point is the centroid of the nurse's marking: the average x and y coordinates of its pixels. Missing markings and markings with multiple disconnected components are excluded. For the 1080 × 1080 input region, the original coordinates are converted to the 512 × 512 model coordinates as follows:

```text
model_x = round((original_x - 540) * 512 / 1080)
model_y = round(original_y * 512 / 1080)
```

Each usable nurse point is scored using the model’s predicted class at its corresponding location:

- **YES:** the model predicts vein.
- **NO:** the model predicts another class.

There is no tolerance radius around the point.

```text
Nurse-point hit rate (%) =
    points identified as vein / usable nurse points × 100
```

Clean, noisy and denoised predictions use the same reference points and denominator within each comparison. Changes are reported in **percentage points relative to the clean baseline**.

This measures whether nurses’ selected locations remain identified. It does not measure the correctness of the entire predicted vein mask, so it is not IoU or Dice.

## Results: 5 × 5 median filtering

Both experimental modes were completed on an RTX 4060 using the same 384 clean source images, model weights, nurse points and saved noise seeds. Denoising applies a **5 × 5 median filter** across the original-resolution model-input square before resizing.

| Condition | Identified / usable point trials | Nurse-point hit rate |
|---|---:|---:|
| Clean baseline | 496 / 1,148 | **43.21%** |
| Noisy, pooled across nine combinations | 658 / 10,332 | **6.37%** |
| Noisy + 5 × 5 median, pooled across nine combinations | 4,936 / 10,332 | **47.77%** |
| Clean + 5 × 5 median | 548 / 1,148 | **47.74%** |

Each clean/control rate uses 1,148 unique usable nurse points. Pooled noisy rates repeat those same points over all nine combinations (10,332 scored trials). The grid contains 10,368 records including 36 excluded trials; the clean-filter control contains 1,152 records including four exclusions.

| Noise type | Level | Noisy hit rate | After 5 × 5 median |
|---|---:|---:|---:|
| Dead pixels | 1% | 13.85% | 48.08% |
| Dead pixels | 5% | 0.78% | 47.56% |
| Dead pixels | 10% | 0.26% | 47.56% |
| Hot pixels | 1% | 21.69% | 47.91% |
| Hot pixels | 5% | 2.87% | 47.30% |
| Hot pixels | 10% | 0.35% | 47.82% |
| Salt-and-pepper | 1% | 16.11% | 47.91% |
| Salt-and-pepper | 5% | 1.22% | 48.34% |
| Salt-and-pepper | 10% | 0.17% | 47.47% |

Filtering clean inputs identified 548 points versus 496 on the original clean baseline, a **4.53-percentage-point increase**. It gained 125 hits and lost 73, for a net gain of 52.

The pooled noisy-plus-filtered rate is 0.04 percentage points above the filtered-clean control. These are descriptive point-hit results on this collection; full vein-mask correctness is not scored.

All clean predictions matched the saved baseline.

## Figures for the 5 × 5 analysis

- **Dead-pixel noise:** [JPG](evaluation_images/plots/dead_pixel_bars_median5.jpg)
- **Hot-pixel noise:** [JPG](evaluation_images/plots/hot_pixel_bars_median5.jpg)
- **Salt-and-pepper noise:** [JPG](evaluation_images/plots/salt_and_pepper_bars_median5.jpg)
- **All nine noise conditions:** combined grouped bars with both clean reference rates. [JPG](evaluation_images/plots/noise_conditions_bars_median5.jpg)
- **Before/after filtering:** two lines compare clean inputs and the pooled noisy inputs before and after 5 × 5 median filtering. [JPG](evaluation_images/plots/filtering_comparison_median5.jpg)

The final figures are saved as JPGs, using a common 0–60% range and zero-based bar axes. The noisy average pools nine combinations, while the clean control is evaluated once per image. The before/after lines connect the measured unfiltered and filtered conditions.

Regenerate the figures directly from the saved 5 × 5 summary CSVs, without inference:

```powershell
.\.venv\Scripts\python.exe -B plot_stress_test_results.py
```

### Image example

The saved `muestra_0` example uses GPU inference, its saved 5% salt-and-pepper seed, and a 5 × 5 median filter. Input images, binary vein masks, nurse-point scores, original nurse annotations, and [four-row](evaluation_images/examples/muestra_0_salt_and_pepper_5pct_median5/four_rows.jpg) and [wide](evaluation_images/examples/muestra_0_salt_and_pepper_5pct_median5/four_columns.jpg) comparison JPGs are retained under `evaluation_images/examples/muestra_0_salt_and_pepper_5pct_median5/`.

For this image, the clean, noisy, denoised, and filtered-clean hit counts are **2/3, 0/3, 2/3, and 2/3**. White mask pixels and green overlays show class-2 predictions. Coloured rings show the fixed nurse points and are added only for display. All four conditions match the saved predicted classes. These are individual-image results, not the aggregate hit rates.

Rebuild both comparison layouts from the retained input PNGs, binary masks and point scores:

```powershell
.\.venv\Scripts\python.exe -B generate_example_figure.py
```

The generator checks the prepared clean crop, the saved noise seed, the 5 × 5 filter transformations and all 12 mask/point outcomes. It writes `four_columns.jpg` and `four_rows.jpg` to a separate `rebuilt/` subfolder within the example directory. It uses the retained predictions without model inference or changes to the saved result CSVs.

Use `--output-dir` to select another destination, or validate the retained example without writing figures:

```powershell
.\.venv\Scripts\python.exe -B generate_example_figure.py --check-only
```

## Relationship to CUBITAL’s reported 83%

CUBITAL reports approximately **83% agreement** with nurse annotations. Its [validation notebook](https://github.com/EdwinTSalcedo/CUBITAL/blob/master/notebooks/Validation_with_Nurse%27s_annotations_PyTorch_version.ipynb) calculates the fraction of nurse-marked pixels covered by predicted vein pixels.

This evaluation uses a fixed-point hit rate and the publicly released deployment model. **The reported nurse-point hit rates are not directly comparable with CUBITAL’s reported 83%.**

The original validation experiment could not be reproduced because its required `modelo_final.pth` checkpoint and original validation-image archive were not available in the public repository or shared Drive materials used for this study. The notebook’s red-only annotation filter also fails to extract Danithsa’s downloaded markings.

Training-set membership of the 384 underlying images has not been verified. The results therefore characterize robustness on this evaluation collection without establishing performance on an independently held-out dataset.

## Files used by the experiment

| File | Purpose |
|---|---|
| `evaluation_set.csv` | Image assignments, preprocessing metadata, and input paths |
| `evaluation_images/nurse_evaluation_pairs.csv` | Image–nurse matches, coordinates, and exclusion status |
| `clean_nurse_baseline.py` | Run clean inference and score nurse points |
| `Dead-pixel-noise.py` | Shared dead-pixel noise function and standalone preview |
| `Hot-pixel-noise.py` | Shared hot-pixel noise function and standalone preview |
| `Salt-and-pepper noise.py` | Shared salt-and-pepper noise function and standalone preview |
| `stress-test.py` | Run inference, score nurse points, and save the full noise grid or clean-filter control |
| `denoising.py` | Apply the shared 5 × 5 median filter to noisy or clean model-input images |
| `plot_stress_test_results.py` | Generate the five final JPG charts from saved 5 × 5 summary CSVs |
| `generate_example_figure.py` | Validate and redraw the four-condition muestra_0 comparison from retained inputs, masks and point scores |
| `evaluation_images/examples/` | Saved example inputs, vein masks, nurse markings, comparison JPGs, and point scores |
| `evaluation_images/clean_baseline_results.csv` | Detailed clean results |
| `evaluation_images/clean_baseline_summary.csv` | Grouped clean results |
| `evaluation_images/stress_test_1_5_10_median5_results.csv` | Completed 5 × 5 full-grid results |
| `evaluation_images/stress_test_1_5_10_median5_summary.csv` | Completed 5 × 5 full-grid summary |
| `evaluation_images/clean_denoised_control_median5_results.csv` | Completed 5 × 5 clean-filter control |
| `evaluation_images/clean_denoised_control_median5_summary.csv` | Completed 5 × 5 clean-filter control |

Relative paths inside the CSVs are resolved from the project root. The canonical nurse coordinate file is `evaluation_images/nurse_evaluation_pairs.csv`.

Paths are near the top of `clean_nurse_baseline.py`, and `median_size` is near the top of `denoising.py`. The nine seed columns in `evaluation_set.csv` preserve the noise patterns used for the saved results.

Source annotation archives and original-dataset paths in the CSVs record provenance. They are not needed to rerun inference on the prepared images. The clean baseline CSV retains the folder noise amounts from its original run; `noise_applied=false` confirms those inputs were clean. The experimental noise settings are 1%, 5%, and 10%.

Detailed results record `image_sha256`, calculated from the input image's file bytes. Summary results record `model_sha256`, calculated from the SavedModel graph and variable files. These hashes identify the inputs and model associated with the results.

## Historical data-preparation scripts

The following scripts preserve the earlier source-matching and annotation-preparation workflow. They are **historical reference files**, not entrypoints for the reported experiment. See [HISTORICAL.md](HISTORICAL.md) for their dependencies and incompatible output assumptions.

| File | Purpose |
|---|---|
| `match_nurse_evaluation.py` | Match nurse-annotated images to clean dataset originals |
| `prepare_nurse_evaluation.py` | Prepare the 384 inputs, apply grayscale and CLAHE, and reconstruct the two unmatched frames |
| `overlap_nurse_point_test.py` | Extract and validate nurse-mark centroids, convert coordinates, and run the earlier point-based experiment |
| `roi_nurse_point_test.py` | Support the earlier ROI noise and point-scoring experiment |
| `nurse_noise_reduction.py` | Provide inference and image-output helpers for the earlier experiment |
| `nurse_reference.py` | Support the initial nurse-reference comparison |

These files retain original folder assumptions and earlier experiment settings. `nurse_noise_reduction.py` and `nurse_reference.py` import the unavailable `baseline.py`. The older ROI experiments default to different noise levels and a 3 × 3 filter.

`prepare_nurse_evaluation.py` can replace the current manifest with an older layout. It now exits before making changes unless explicitly opted into the historical workflow with `--allow-historical-overwrite`. That flag is for archival use in a separate checkout, not the quick start below.

The Quick start below describes the reported 5 × 5 median-filter experiment.

## Quick start

Install **Python 3.10**, **Git**, and **Git LFS**.

### 1. Clone the repository

```powershell
git clone https://github.com/yasharisherenow/cubital-vein-segmentation-robustness.git
cd cubital-vein-segmentation-robustness
```

### 2. Download the model weights

```powershell
git lfs install
git lfs pull
```

### 3. Install the Windows CPU environment

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 4. Optional: install the WSL2 GPU environment

The recorded GPU runs used TensorFlow inside WSL2 with an NVIDIA GPU and compatible drivers. Follow the [TensorFlow WSL2 requirements](https://www.tensorflow.org/install/pip#windows-wsl2) before creating the GPU environment. The Windows CPU environment remains separate.

Inside WSL2, install `uv` using its [official installation instructions](https://docs.astral.sh/uv/getting-started/installation/):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env"
```

Create the environment with the versions used for the recorded runs:

```bash
uv venv --python 3.10 ~/.venvs/cubital-tf215-gpu
uv pip install --python ~/.venvs/cubital-tf215-gpu/bin/python 'tensorflow[and-cuda]==2.15.0.post1' 'numpy==1.23.5' 'opencv-python-headless==4.8.0.76' 'matplotlib==3.7.1'
```

Confirm that TensorFlow detects the GPU:

```bash
~/.venvs/cubital-tf215-gpu/bin/python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

The GPU commands below use this environment. Run them inside WSL2 from the repository directory.

### 5. Check the evaluation inputs

The following must be available locally before running the nurse evaluation:

- The prepared 384 clean images in the nine folders.
- `evaluation_set.csv`.
- `evaluation_images/nurse_evaluation_pairs.csv`.
- The model in `edgeai/models/unet_multi/`.

The 384 prepared images and nurse coordinates are included in this repository. The original annotation archives are linked above for reference and are not required for these runs.

### 6. Run the clean baseline

Windows CPU:

```powershell
.\.venv\Scripts\python.exe -B clean_nurse_baseline.py
```

WSL2 GPU environment:

```bash
~/.venvs/cubital-tf215-gpu/bin/python -B clean_nurse_baseline.py
```

This runs the released model on all 384 prepared clean images and checks its predictions at the nurse-selected points. Four annotations are excluded, leaving 1,148 usable points. Detailed results are saved to `evaluation_images/clean_baseline_results.csv`, and summaries to `evaluation_images/clean_baseline_summary.csv`. The recorded baseline identified 496 points, giving a hit rate of 43.21%.

### 7. Run the full noise grid

Windows CPU:

```powershell
.\.venv\Scripts\python.exe -B stress-test.py --median-size 5
```

WSL2 GPU:

```bash
~/.venvs/cubital-tf215-gpu/bin/python -B stress-test.py --require-gpu --median-size 5
```

The script runs clean inference alongside the noisy inputs. It uses 5 × 5 median filtering and writes `stress_test_1_5_10_median5_results.csv` and `stress_test_1_5_10_median5_summary.csv`.

### 8. Run the clean-filter control

Windows CPU:

```powershell
.\.venv\Scripts\python.exe -B stress-test.py --median-size 5 --clean-denoised-only
```

WSL2 GPU:

```bash
~/.venvs/cubital-tf215-gpu/bin/python -B stress-test.py --require-gpu --median-size 5 --clean-denoised-only
```

This adds no noise. It applies the same 5 × 5 median filter directly to clean inputs and writes `clean_denoised_control_median5_results.csv` and `clean_denoised_control_median5_summary.csv`.

The full-grid and clean-control modes write separate output files. `--median-size` can select another odd kernel size; default output filenames include the selected size.

Both modes also accept `--results` and `--summary` paths to write a rerun separately from the retained experiment records. The default paths replace the corresponding saved output files.

`--require-gpu` stops if TensorFlow cannot use a GPU, preventing silent CPU fallback. Model inference uses the GPU; OpenCV filtering runs on the CPU. GPU memory growth is enabled and float32 precision is used with TF32 disabled.
