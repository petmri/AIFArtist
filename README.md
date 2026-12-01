# AIFArtist

AIFArtist is a napari desktop app for manual arterial input function annotation on 4D MRI NIfTI data. It is designed for high-volume review sessions where multiple raters need to draw a 3D ROI, inspect the mean signal-intensity curve over time, save a BIDS-style derivative, and move directly to the next image.

![AIFArtist screenshot](screenshot.png)

## Features

- Load one or more BIDS-compliant 4D `desc-hmc_DCE.nii` or `desc-hmc_DCE.nii.gz` files, a directory tree, or a manifest file.
- Draw and edit a 3D ROI in napari using an editable labels layer, with up to five candidate AIF labels (1–5) and an optional tumor label (6).
- Preview the live mean intensity curve across timepoints for the selected ROI, with separate curves for each painted label so label 1 and label 2 can be compared directly, plus optional graphs normalized to the first or second timepoint.
- Save outputs into a BIDS-style derivatives layout with the rater identifier embedded in the filenames, while preserving source entities such as `task`, `acq`, and `run` to avoid filename collisions.
- Resume work efficiently by auto-jumping to the first unreviewed image for the current rater, prefetching the next image so Save and Next can usually switch immediately, and letting raters flag poor AIFs or missing baselines to remove them from the queue.

## Install

Requires Python 3.10 or newer. Use the existing virtual environment or create a new one, then install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, activate it with:

```powershell
.venv\Scripts\Activate.ps1
```

```bash
pip install -r requirements.txt
```

## Run

Launch against one or more files or folders:

```bash
python aif_artist.py /path/to/bids_dataset --rater AB
```
This assumes you have a BIDS-compliant 4D `desc-hmc_DCE.nii` or `desc-hmc_DCE.nii.gz` file, or a BIDS directory tree containing such files. The `--rater` argument identifies the current rater (you are prompted for it if omitted), and it is embedded in the output filenames. If using DCEPrep, use `.../derivatives/DCEPrep` as the input path to load the preprocessed images.

If your data is not BIDS-compliant, you can use a manifest:

```bash
python aif_artist.py --manifest image_list.tsv --rater AB
```

The manifest may be a plain text file with one path per line, or a CSV/TSV with one of these columns: `path`, `image`, `image_path`, or `nifti`.

By default, the queue skips images that already have a saved ROI for the current rater, and it always skips images that the current rater has flagged. Use `--include-completed` to reopen completed cases:

```bash
python aif_artist.py /path/to/bids_dataset --rater AB --include-completed
```

By default, outputs are written to `./derivatives/AIFArtist`. Use `--output-root` to override that location, or `--write-sidecars` if you also want the ROI timeseries TSV.

## Outputs

By default, outputs are written under `./derivatives/AIFArtist`. For each annotated image, the tool writes:

- `*_desc-raterXX_label-AIF_mask.nii.gz`: saved 3D ROI mask (binary union of the AIF label(s) chosen at save time).
- `*_desc-raterXX_label-AIF_mask.json`: metadata including rater, source image, shape, voxel count, selected AIF labels, and the steady-state end timepoint (`SteadyStateEndTimeIndex`, 1-based to match ROCKETSHIP).
- `*_desc-raterXX_label-Tumor_mask.nii.gz`: tumor mask, only when label 6 was painted.
- `desc-raterXX_flags.csv`: per-rater flag log with `img` and `reason` columns for flagged images.

If `--write-sidecars` is provided, the tool also writes:

- `*_desc-raterXX_label-AIF_mask.tsv`: mean signal over time within the saved ROI (`time_index` is 1-based).

The derivative root also gets a `dataset_description.json` file.

## Workflow Notes

- The app skips images that already have a saved ROI for the current rater unless `--include-completed` is provided, and it always skips images that rater has flagged.
- The app opens at the first remaining queue item unless `--include-completed` is provided, in which case `--start-index` applies directly to the full queue.
- If a saved ROI already exists for that rater and image, it is loaded automatically for editing, along with any saved tumor mask (as label 6). The saved AIF mask is binary, so it reopens as label 1.
- When saving with more than one AIF label painted, a dialog asks which label(s) form the final AIF; the label with the highest AIFitness score is preselected.
- Click on any curve plot to mark the steady-state end timepoint; it is stored in the JSON metadata. Timepoints are numbered from 1 throughout the UI and outputs.
- Use the `Flag + Skip` button to mark the current image as `Poor AIF`, `Missing baseline`, or `Bad data`, append that decision to the per-rater flags CSV, and move straight to the next queue item. Flags are matched by subject, session, and BIDS entities, so they still apply if the dataset is mounted at a different path.
- Changing the rater in the Session panel changes where outputs are saved, but the queue still reflects the completed and flagged images of the rater given at launch. Restart to re-filter the queue for a different rater.
- The queue discovery step filters down to 4D `desc-hmc_DCE.nii` and `desc-hmc_DCE.nii.gz` images anywhere under the provided inputs, including derivative datasets.

## Controls Reference

### Viewer Controls

- Use `Ctrl+Y` (or button in bottom left corner) to toggle between slice view and volume view. The first 2D entry defaults to a coronal slice view, and the default 3D camera is coronal as well.
- In 2D view, plain `scroll` steps through slices.
- In 2D or 3D view, `Ctrl+scroll` steps through time frames. Wheel up moves forward in time, and wheel down moves backward.
- In 3D view, `Shift+scroll` adjusts the upper window limit.
- In 3D view, `Alt+scroll` adjusts the lower window limit.
- In 3D view, `Ctrl+Shift+scroll` zooms.
- In 2D view, `right-click drag` on the active ROI labels layer temporarily switches to erase so you can remove voxels without changing the current paint mode (except in polygon mode, see below).
- In 2D view, the napari **polygon tool** (layer controls, or press `3` with the ROI layer selected) draws a filled polygon on the current slice: left-click to add vertices, right-click to remove the last vertex, double-click to close and fill, `Esc` to cancel. The chosen drawing tool (paint, polygon, fill, erase) is remembered across images and 2D/3D switches.
- ROI painting, fill, and label-number selection otherwise use the standard napari labels-layer controls. Use the label dropdown in the `Display Frame` panel to switch between AIF labels 1–5 and tumor label 6.

### Dock Controls

- `Display Frame` slider and spinbox change the displayed time frame directly.
- `Window / Level` low and high spinboxes and sliders adjust image contrast numerically or by dragging.
- `Auto` under `Window / Level` resets the contrast limits from the currently displayed frame.
- Each AIF label's curve is plotted separately, with an AIFitness quality score in the legend. Tumor label 6 is not plotted.
- `Show first-point normalized graph` toggles the extra curve plot normalized to the first timepoint.
- `Show second-point normalized graph` toggles the extra curve plot normalized to the second timepoint.
- `Previous` loads the previous image in the queue.
- `Clear ROI` removes the current ROI labels from the image.
- `Skip` advances to the next image without saving.
- `Flag + Skip` records a `Poor AIF`, `Missing baseline`, or `Bad data` flag for the current image and advances.
- `Save ROI + Next` saves the ROI and advances. The keyboard shortcut is `Ctrl+Enter`.