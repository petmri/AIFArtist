from __future__ import annotations

import argparse
import os
import sys
from typing import Sequence

os.environ.setdefault("QT_OPENGL", "software")
os.environ.setdefault("QT_QUICK_BACKEND", "software")
os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
os.environ.setdefault("MESA_LOADER_DRIVER_OVERRIDE", "llvmpipe")

from qtpy.QtCore import Qt

from aif_core import discover_nifti_files, filter_completed_records, infer_output_root
from aif_gui import QApplication, ask_for_rater_name, run_artist


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Interactive napari desktop tool for manual AIF ROI definition on 4D NIfTI MRI data."
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        help="One or more BIDS-compliant desc-hmc_DCE.nii[.gz] files or directories to scan recursively.",
    )
    parser.add_argument(
        "--manifest",
        help="Optional text/CSV/TSV manifest listing BIDS-compliant desc-hmc_DCE.nii[.gz] images to annotate.",
    )
    parser.add_argument(
        "--output-root",
        help="Directory for BIDS-style derivative outputs. Defaults to ./derivatives/AIFArtist (relative to the current directory).",
    )
    parser.add_argument(
        "--rater",
        help="Rater name or initials. If omitted, the GUI prompts for it.",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="Queue index to open first. By default, the app jumps to the first unsaved image.",
    )
    parser.add_argument(
        "--include-completed",
        action="store_true",
        help="Include images that already have an AIF ROI saved by the current rater.",
    )
    parser.add_argument(
        "--write-sidecars",
        action="store_true",
        help="Also write the ROI timeseries TSV and metadata JSON alongside the mask.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.inputs and not args.manifest:
        parser.error("Provide at least one input path or a manifest.")

    records = discover_nifti_files(args.inputs, args.manifest)
    if not records:
        parser.error("No 4D desc-hmc_DCE.nii[.gz] files found in the provided inputs.")

    QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseSoftwareOpenGL)
    app = QApplication.instance() or QApplication(sys.argv)
    rater_name = args.rater.strip() if args.rater else ask_for_rater_name(args.rater)
    output_root = infer_output_root(records, args.output_root)
    records = filter_completed_records(records, output_root, rater_name, args.include_completed)
    if not records:
        if args.include_completed:
            parser.error(
                "No remaining 4D desc-hmc_DCE.nii[.gz] files for this rater after excluding flagged images."
            )
        parser.error(
            "No remaining 4D desc-hmc_DCE.nii[.gz] files for this rater after excluding completed and flagged images. "
            "Use --include-completed to reopen completed AIFs; flagged images remain excluded."
        )

    run_artist(
        records,
        output_root,
        rater_name,
        args.start_index,
        args.include_completed,
        args.write_sidecars,
    )
    _ = app
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
