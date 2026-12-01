from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.orientations import apply_orientation, io_orientation, ornt_transform


SOURCE_IMAGE_SUFFIXES = ("desc-hmc_DCE.nii", "desc-hmc_DCE.nii.gz")
MASK_LABEL_VARIANTS = ("AIF", "aif")
FLAG_REASON_OPTIONS = ("Poor AIF", "Missing baseline", "Bad data")
DEFAULT_2D_ORDER = (1, 2, 0)
DEFAULT_OUTPUT_ROOT = Path("./derivatives/AIFArtist")
DEFAULT_LABEL_NAME = "AIF"
TUMOR_LABEL_NAME = "Tumor"
AIF_LABEL_VALUES = (1, 2, 3, 4, 5)
DEFAULT_FINAL_AIF_LABELS = (1,)
TUMOR_LABEL_VALUE = 6
STEADY_STATE_JSON_KEY = "SteadyStateEndTimeIndex"


@dataclass(slots=True)
class ImageRecord:
    image_path: Path
    subject: str
    session: str | None
    stem: str
    entity_stem: str


@dataclass(slots=True)
class SaveRequest:
    record_stem: str
    image_path: str
    rater_name: str
    image_shape: tuple[int, ...]
    mask: np.ndarray
    affine: np.ndarray
    header: nib.Nifti1Header
    curve: np.ndarray
    mask_path: Path
    tumor_mask: np.ndarray | None
    tumor_mask_path: Path | None
    selected_aif_labels: tuple[int, ...]
    tsv_path: Path
    json_path: Path
    steady_state_end_index: int | None
    write_sidecars: bool = False


@dataclass(slots=True)
class LoadedRecord:
    record: ImageRecord
    source_image: nib.Nifti1Image
    data: np.ndarray
    spacing: tuple[float, float, float]
    intensity_bounds: tuple[float, float]
    source_to_display: np.ndarray
    display_to_source: np.ndarray
    default_frame: int
    existing_mask: np.ndarray | None
    existing_steady_state_end_index: int | None


def normalize_2d_order(order: Sequence[int]) -> tuple[int, int, int]:
    normalized = tuple(int(axis) for axis in order)
    return normalized if len(normalized) == 3 and sorted(normalized) == [0, 1, 2] else DEFAULT_2D_ORDER


def prepare_record_for_display(
    record: ImageRecord,
    output_root: Path,
    rater_name: str,
) -> LoadedRecord:
    source_nifti = nib.load(str(record.image_path))
    display_nifti = nib.as_closest_canonical(source_nifti)
    data = normalize_dynamic_image_data(
        np.asarray(display_nifti.get_fdata(dtype=np.float32), dtype=np.float32),
        record.image_path.name,
    )
    source_to_display = ornt_transform(
        io_orientation(source_nifti.affine),
        io_orientation(display_nifti.affine),
    )
    display_to_source = ornt_transform(
        io_orientation(display_nifti.affine),
        io_orientation(source_nifti.affine),
    )

    existing_mask = None
    existing_steady_state_end_index = None
    mask_path = existing_mask_path_for_record(output_root, record, rater_name)
    if mask_path.exists():
        mask = reorient_spatial_array(load_existing_roi_mask(mask_path), source_to_display)
        if mask.shape != data.shape[:3]:
            raise ValueError(
                f"Existing ROI shape {mask.shape} does not match image shape {data.shape[:3]}."
            )
        existing_mask = np.asarray(mask, dtype=np.uint8)
        existing_steady_state_end_index = load_steady_state_index_from_mask_path(mask_path)
        existing_mask = merge_existing_tumor_mask(
            existing_mask,
            tumor_mask_path_for_record(output_root, record, rater_name),
            source_to_display,
        )

    return LoadedRecord(
        record=record,
        source_image=source_nifti,
        data=data,
        spacing=extract_spatial_scale(display_nifti),
        intensity_bounds=compute_intensity_bounds(data),
        source_to_display=source_to_display,
        display_to_source=display_to_source,
        default_frame=infer_max_increase_frame(data),
        existing_mask=existing_mask,
        existing_steady_state_end_index=existing_steady_state_end_index,
    )


def sanitize_label(value: str) -> str:
    cleaned = "".join(char for char in value.strip() if char.isalnum())
    return cleaned or "anon"


def rater_stem_fragment(rater_name: str) -> str:
    cleaned = sanitize_label(rater_name) if rater_name.strip() else ""
    return f"desc-rater{cleaned}" if cleaned and cleaned != "anon" else ""


def infer_max_increase_frame(data: np.ndarray) -> int:
    global_curve = data.reshape(-1, data.shape[-1]).mean(axis=0)
    return 0 if global_curve.size <= 1 else int(np.argmax(np.diff(global_curve)) + 1)


def compute_intensity_bounds(data: np.ndarray) -> tuple[float, float]:
    finite_values = np.asarray(data[np.isfinite(data)], dtype=np.float32)
    if finite_values.size == 0:
        return (0.0, 1.0)
    lower_bound, upper_bound = float(finite_values.min()), float(finite_values.max())
    return (lower_bound - 0.5, upper_bound + 0.5) if lower_bound == upper_bound else (lower_bound, upper_bound)


def compute_auto_contrast_limits(
    frame_data: np.ndarray,
    fallback_bounds: tuple[float, float],
) -> tuple[float, float]:
    finite_values = np.asarray(frame_data[np.isfinite(frame_data)], dtype=np.float32)
    if finite_values.size == 0:
        return fallback_bounds
    low_value, high_value = (float(value) for value in np.percentile(finite_values, (1.0, 99.5)))
    return fallback_bounds if low_value >= high_value else (low_value, high_value)


def compute_window_control_range(bounds: tuple[float, float]) -> tuple[float, float]:
    lower_bound, upper_bound = bounds
    if not np.isfinite(lower_bound) or not np.isfinite(upper_bound) or lower_bound == upper_bound:
        return (0.0, 1.0)
    padding = max((upper_bound - lower_bound) * 0.25, abs(upper_bound) * 0.1, 1.0)
    return (lower_bound - padding, upper_bound + padding)


def normalize_curves_to_point(
    curves: dict[int, np.ndarray],
    point_index: int,
) -> dict[int, np.ndarray]:
    normalized_curves: dict[int, np.ndarray] = {}
    for label_value, curve in curves.items():
        if curve.size <= point_index:
            continue
        baseline_value = float(curve[point_index])
        if np.isfinite(baseline_value) and baseline_value != 0.0:
            normalized_curves[label_value] = np.asarray(curve / baseline_value, dtype=np.float32)
    return normalized_curves


def load_existing_roi_mask(mask_path: Path) -> np.ndarray:
    mask = normalize_spatial_mask_data(
        np.asarray(nib.load(str(mask_path)).get_fdata(), dtype=np.uint8),
        mask_path.name,
    )
    return np.where(mask > 1, 1, mask).astype(np.uint8, copy=False) if "label-aif" in mask_path.name.casefold() else mask


def merge_existing_tumor_mask(
    display_labels: np.ndarray,
    tumor_mask_path: Path,
    source_to_display: np.ndarray,
) -> np.ndarray:
    """Overlay a previously saved tumor mask onto display labels as TUMOR_LABEL_VALUE.

    AIF voxels take precedence where the two masks overlap.
    """
    if not tumor_mask_path.exists():
        return display_labels
    tumor_mask = reorient_spatial_array(
        normalize_spatial_mask_data(
            np.asarray(nib.load(str(tumor_mask_path)).get_fdata(), dtype=np.uint8),
            tumor_mask_path.name,
        ),
        source_to_display,
    )
    if tumor_mask.shape != display_labels.shape:
        raise ValueError(
            f"Existing tumor ROI shape {tumor_mask.shape} does not match image shape {display_labels.shape}."
        )
    merged = np.array(display_labels, dtype=np.uint8, copy=True)
    merged[(tumor_mask > 0) & (merged == 0)] = TUMOR_LABEL_VALUE
    return merged


def normalize_dynamic_image_data(data: np.ndarray, image_name: str) -> np.ndarray:
    squeezed = np.squeeze(data)
    if squeezed.ndim == 3:
        return np.asarray(squeezed[..., np.newaxis], dtype=np.float32)
    if squeezed.ndim == 4:
        return np.asarray(squeezed, dtype=np.float32)
    raise ValueError(
        f"Expected 3D/4D image for {image_name} after squeezing singleton dims, got shape {squeezed.shape}."
    )


def normalize_spatial_mask_data(mask: np.ndarray, mask_name: str) -> np.ndarray:
    squeezed = np.squeeze(mask)
    if squeezed.ndim != 3:
        raise ValueError(
            f"Expected 3D mask for {mask_name} after squeezing singleton dims, got shape {squeezed.shape}."
        )
    return np.asarray(squeezed, dtype=np.uint8)


def load_steady_state_index_from_mask_path(mask_path: Path) -> int | None:
    metadata_path = mask_path.with_name(mask_path.name.replace("_mask.nii.gz", "_mask.json"))
    if not metadata_path.exists():
        return None
    try:
        value = json.loads(metadata_path.read_text()).get(STEADY_STATE_JSON_KEY)
        # Stored 1-based (as in ROCKETSHIP); convert to a 0-based array index.
        return None if value is None else int(value) - 1
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None


def write_aif_outputs(request: SaveRequest) -> None:
    request.mask_path.parent.mkdir(parents=True, exist_ok=True)
    write_mask(request.mask, request.affine, request.header, request.mask_path)

    tumor_mask = request.tumor_mask
    tumor_mask_path = request.tumor_mask_path
    if tumor_mask is not None and tumor_mask_path is not None:
        if int(tumor_mask.sum()) > 0:
            write_mask(tumor_mask, request.affine, request.header, tumor_mask_path)
        elif tumor_mask_path.exists():
            # The tumor label was erased on a reopened case; drop the stale file so it
            # does not contradict TumorROIVoxelCount in the metadata.
            tumor_mask_path.unlink()

    metadata = {
        "InputImage": request.image_path,
        "ManualRater": request.rater_name,
        "ROIVoxelCount": int(request.mask.sum()),
        "SelectedAIFLabels": [int(value) for value in request.selected_aif_labels],
        "ImageShape": list(request.image_shape),
        "MaskFile": request.mask_path.name,
        "Created": datetime.now(timezone.utc).isoformat(),
        "SoftwareName": "AIFArtist",
        "SoftwareVersion": "0.1.0",
        # Stored 1-based (as in ROCKETSHIP); the in-memory index is 0-based.
        STEADY_STATE_JSON_KEY: (
            None if request.steady_state_end_index is None else request.steady_state_end_index + 1
        ),
    }
    if tumor_mask is not None and tumor_mask_path is not None:
        metadata["TumorROIVoxelCount"] = int(tumor_mask.sum())
        if int(tumor_mask.sum()) > 0:
            metadata["TumorMaskFile"] = tumor_mask_path.name

    if request.write_sidecars:
        pd.DataFrame({"time_index": np.arange(1, request.curve.size + 1), "mean_signal": request.curve}).to_csv(
            request.tsv_path, sep="\t", index=False
        )
        metadata["CurveFile"] = request.tsv_path.name
    request.json_path.write_text(json.dumps(metadata, indent=2) + "\n")


def write_mask(mask: np.ndarray, affine: np.ndarray, header: nib.Nifti1Header, path: Path) -> None:
    mask_header = header.copy()
    mask_header.set_data_dtype(np.uint8)
    mask_header.set_data_shape(mask.shape)
    nib.save(nib.Nifti1Image(mask, affine=affine, header=mask_header), str(path))


def extract_spatial_scale(image: nib.Nifti1Image) -> tuple[float, float, float]:
    zooms = image.header.get_zooms()[:3]
    if len(zooms) != 3:
        return (1.0, 1.0, 1.0)
    return tuple(float(zoom) if float(zoom) > 0 else 1.0 for zoom in zooms)


def reorient_spatial_array(data: np.ndarray, orientation_transform: np.ndarray) -> np.ndarray:
    return np.asarray(apply_orientation(data, orientation_transform), dtype=data.dtype)


def parse_bids_record(path: Path) -> ImageRecord:
    name = path.name
    stem = name[:-7] if name.endswith(".nii.gz") else path.stem
    subject, session = "unknown", None
    for part in (*path.parts, *stem.split("_")):
        if part.startswith("sub-"):
            subject = part.removeprefix("sub-")
        elif part.startswith("ses-"):
            session = part.removeprefix("ses-")
    return ImageRecord(path, subject, session, stem, extract_entity_stem(stem))


def extract_entity_stem(stem: str) -> str:
    entity_tokens = [token for token in stem.split("_") if "-" in token]
    return "_".join(entity_tokens) if entity_tokens else stem


def output_entity_stem(entity_stem: str) -> str:
    filtered_tokens = [
        token for token in entity_stem.split("_") if token and token.casefold() != "desc-hmc"
    ]
    return "_".join(filtered_tokens) if filtered_tokens else entity_stem


def output_directory_for(output_root: Path, record: ImageRecord) -> Path:
    path = output_root / f"sub-{record.subject}"
    return (path / f"ses-{record.session}" if record.session else path) / "dce"


def output_stem_for_label(record: ImageRecord, rater_name: str, label_name: str) -> str:
    parts = [output_entity_stem(record.entity_stem)]
    if rater_fragment := rater_stem_fragment(rater_name):
        parts.append(rater_fragment)
    return "_".join((*parts, f"label-{label_name}"))


def output_stem_for(record: ImageRecord, rater_name: str) -> str:
    return output_stem_for_label(record, rater_name, DEFAULT_LABEL_NAME)


def mask_path_for_record(output_root: Path, record: ImageRecord, rater_name: str) -> Path:
    return output_directory_for(output_root, record) / f"{output_stem_for(record, rater_name)}_mask.nii.gz"


def tumor_mask_path_for_record(output_root: Path, record: ImageRecord, rater_name: str) -> Path:
    return (
        output_directory_for(output_root, record)
        / f"{output_stem_for_label(record, rater_name, TUMOR_LABEL_NAME)}_mask.nii.gz"
    )


def record_identity(record: ImageRecord) -> tuple[str, str | None, str]:
    """Location-independent key for an image: subject, session, and output entity stem."""
    return (record.subject, record.session, output_entity_stem(record.entity_stem))


def flagged_csv_path_for(output_root: Path, rater_name: str) -> Path:
    rater_fragment = rater_stem_fragment(rater_name)
    return output_root / (f"{rater_fragment}_flags.csv" if rater_fragment else "flags.csv")


def load_flagged_image_paths(output_root: Path, rater_name: str) -> set[str]:
    csv_path = flagged_csv_path_for(output_root, rater_name)
    if not csv_path.exists():
        return set()
    with csv_path.open(newline="", encoding="utf-8") as csv_file:
        return {row["img"].strip() for row in csv.DictReader(csv_file) if (row.get("img") or "").strip()}


def load_flagged_identities(output_root: Path, rater_name: str) -> set[tuple[str, str | None, str]]:
    """Flagged images keyed by BIDS identity, so flags still match when the dataset
    is mounted at a different absolute path on another machine."""
    return {
        record_identity(parse_bids_record(Path(image_path.replace("\\", "/"))))
        for image_path in load_flagged_image_paths(output_root, rater_name)
    }


def append_flagged_record(output_root: Path, record: ImageRecord, rater_name: str, reason: str) -> None:
    csv_path = flagged_csv_path_for(output_root, rater_name)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("a", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=("img", "reason"))
        if csv_file.tell() == 0:
            writer.writeheader()
        writer.writerow({"img": str(record.image_path), "reason": reason})


def mask_path_variants_for_record(
    output_root: Path,
    record: ImageRecord,
    rater_name: str,
) -> tuple[Path, ...]:
    output_directory = output_directory_for(output_root, record)
    rater_parts = [rater_fragment] if (rater_fragment := rater_stem_fragment(rater_name)) else []
    entity_stems = tuple(dict.fromkeys((output_entity_stem(record.entity_stem), record.entity_stem)))
    return tuple(
        output_directory / f"{'_'.join((entity_stem, *rater_parts, f'label-{label_variant}'))}_mask.nii.gz"
        for entity_stem in entity_stems
        for label_variant in MASK_LABEL_VARIANTS
    )


def existing_mask_path_for_record(output_root: Path, record: ImageRecord, rater_name: str) -> Path:
    return next(
        (path for path in mask_path_variants_for_record(output_root, record, rater_name) if path.exists()),
        mask_path_for_record(output_root, record, rater_name),
    )


def filter_completed_records(
    records: Sequence[ImageRecord],
    output_root: Path,
    rater_name: str,
    include_completed: bool,
) -> list[ImageRecord]:
    flagged_paths = load_flagged_image_paths(output_root, rater_name)
    flagged_identities = load_flagged_identities(output_root, rater_name)
    return [
        record
        for record in records
        if str(record.image_path) not in flagged_paths
        and record_identity(record) not in flagged_identities
        and (include_completed or not existing_mask_path_for_record(output_root, record, rater_name).exists())
    ]


def discover_nifti_files(inputs: Sequence[str], manifest: str | None) -> list[ImageRecord]:
    discovered: list[Path] = []
    if manifest:
        manifest_path = Path(manifest).expanduser().resolve()
        if not manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")
        if manifest_path.suffix.lower() in {".csv", ".tsv"}:
            table = pd.read_csv(manifest_path, sep="\t" if manifest_path.suffix.lower() == ".tsv" else ",")
            for column in ("path", "image", "image_path", "nifti"):
                if column in table.columns:
                    discovered.extend(resolve_manifest_entry(value, manifest_path.parent) for value in table[column])
                    break
            else:
                raise ValueError("Manifest must contain one of these columns: path, image, image_path, nifti.")
        else:
            discovered.extend(
                resolve_manifest_entry(line.strip(), manifest_path.parent)
                for line in manifest_path.read_text().splitlines()
                if line.strip()
            )

    for raw_input in inputs:
        path = Path(raw_input).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Input path not found: {path}")
        discovered.extend(find_nifti_files(path) if path.is_dir() else [path] if is_motion_corrected_source_path(path) else [])

    unique_paths = list(dict.fromkeys(discovered))
    return sorted(
        (parse_bids_record(path) for path in unique_paths if is_valid_source_image(path)),
        key=lambda record: str(record.image_path),
    )


def resolve_manifest_entry(value: str, manifest_parent: Path) -> Path:
    candidate = Path(value).expanduser()
    return (manifest_parent / candidate if not candidate.is_absolute() else candidate).resolve()


def find_nifti_files(root: Path) -> list[Path]:
    return [path for suffix in SOURCE_IMAGE_SUFFIXES for path in sorted(root.rglob(f"*{suffix}"))]


def is_motion_corrected_source_path(path: Path) -> bool:
    return path.name.endswith(SOURCE_IMAGE_SUFFIXES)


def is_valid_source_image(path: Path) -> bool:
    if not is_motion_corrected_source_path(path):
        return False
    try:
        return len(nib.load(str(path)).shape) == 4
    except Exception:
        return False


def infer_output_root(records: Sequence[ImageRecord], requested_output_root: str | None) -> Path:
    return Path(requested_output_root).expanduser().resolve() if requested_output_root else DEFAULT_OUTPUT_ROOT
