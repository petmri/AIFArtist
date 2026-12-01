from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Sequence

os.environ.setdefault("QT_OPENGL", "software")
os.environ.setdefault("QT_QUICK_BACKEND", "software")

import napari
import nibabel as nib
import numpy as np
import json
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from napari.layers import Image, Labels
from qtpy.QtGui import QOpenGLContext, QOffscreenSurface, QSurfaceFormat
from qtpy.QtCore import QObject, QRunnable, QThreadPool, Qt, QTimer, Signal
from qtpy.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QDialog,
    QDialogButtonBox, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout,
    QInputDialog, QLabel, QLineEdit, QMessageBox, QPushButton, QSizePolicy,
    QSlider, QSplitter, QSpinBox, QVBoxLayout, QWidget,
)

from aif_core import (
    AIF_LABEL_VALUES, DEFAULT_2D_ORDER, DEFAULT_FINAL_AIF_LABELS,
    DEFAULT_LABEL_NAME, FLAG_REASON_OPTIONS, ImageRecord, LoadedRecord,
    SaveRequest, TUMOR_LABEL_NAME, TUMOR_LABEL_VALUE, append_flagged_record,
    compute_auto_contrast_limits, compute_window_control_range,
    existing_mask_path_for_record, load_existing_roi_mask,
    load_steady_state_index_from_mask_path, merge_existing_tumor_mask, normalize_2d_order,
    normalize_curves_to_point, output_directory_for, output_stem_for,
    prepare_record_for_display, reorient_spatial_array,
    sanitize_label, tumor_mask_path_for_record, write_aif_outputs,
)

# Labels-layer modes a rater can pick for drawing in 2D; remembered across image loads
# and 2D/3D switches so e.g. the polygon tool stays selected.
DRAWING_MODES_2D = ("paint", "polygon", "fill", "erase")
from utils import quality_ultimate


def event_modifier_flags(event) -> set[str]:
    flags: set[str] = set()
    for modifier in getattr(event, "modifiers", ()) or ():
        for candidate in (modifier, getattr(modifier, "name", None)):
            if candidate is None:
                continue
            text = str(candidate).casefold()
            if "control" in text or "ctrl" in text:
                flags.add("control")
            if "shift" in text:
                flags.add("shift")
            if "alt" in text or "option" in text:
                flags.add("alt")
            if "meta" in text or "super" in text or "command" in text or text == "cmd":
                flags.add("meta")
    return flags


def ensure_qt_opengl_context() -> None:
    context = QOpenGLContext()
    context.setFormat(QSurfaceFormat())
    if context.create():
        return
    raise RuntimeError(
        "Qt could not create an OpenGL context in this environment. "
        "AIFArtist requires a desktop session with working OpenGL or software OpenGL support."
    )

class SaveTaskSignals(QObject):
    finished = Signal(str)
    failed = Signal(str, str)


class SaveTask(QRunnable):
    def __init__(self, request: SaveRequest) -> None:
        super().__init__()
        self.request = request
        self.signals = SaveTaskSignals()

    def run(self) -> None:
        try:
            write_aif_outputs(self.request)
        except Exception as exc:  # pragma: no cover - exercised through runtime worker path
            self.signals.failed.emit(self.request.record_stem, str(exc))
            return
        self.signals.finished.emit(self.request.record_stem)


class LoadTaskSignals(QObject):
    finished = Signal(int, int, object)
    failed = Signal(int, int, str, str)


class LoadTask(QRunnable):
    def __init__(
        self,
        request_id: int,
        index: int,
        record: ImageRecord,
        output_root: Path,
        rater_name: str,
    ) -> None:
        super().__init__()
        self.request_id = request_id
        self.index = index
        self.record = record
        self.output_root = output_root
        self.rater_name = rater_name
        self.signals = LoadTaskSignals()

    def run(self) -> None:
        try:
            loaded_record = prepare_record_for_display(
                self.record,
                self.output_root,
                self.rater_name,
            )
        except Exception as exc:  # pragma: no cover - exercised through runtime worker path
            self.signals.failed.emit(
                self.request_id,
                self.index,
                self.record.image_path.name,
                str(exc),
            )
            return
        self.signals.finished.emit(self.request_id, self.index, loaded_record)


class CurveCanvas(FigureCanvasQTAgg):
    def __init__(self, title: str = "ROI Signal Intensity", y_label: str = "Mean intensity") -> None:
        figure = Figure(figsize=(5, 3), tight_layout=True)
        self.axes = figure.add_subplot(111)
        super().__init__(figure)
        self.title = title
        self.y_label = y_label
        self.axes.set_title(self.title)
        self.axes.set_xlabel("Timepoint")
        self.axes.set_ylabel(self.y_label)
        self.axes.grid(True, alpha=0.3)
        self.setMinimumWidth(0)
        self.setMinimumHeight(120)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        self.updateGeometry()
        self._click_callback = None
        self.mpl_connect("button_press_event", self._on_click)

    def set_click_callback(self, callback) -> None:
        self._click_callback = callback

    def _on_click(self, event) -> None:
        if self._click_callback is not None:
            self._click_callback(event)

    def update_curve(
        self,
        curves: dict[int, np.ndarray] | None,
        curve_colors: dict[int, tuple[float, float, float, float]] | None = None,
        curve_labels: dict[int, str] | None = None,
        steady_state_end_index: int | None = None,
        empty_message: str = "Paint an AIF ROI to preview the mean time curve.",
    ) -> None:
        self.axes.clear()
        self.axes.set_title(self.title)
        self.axes.set_xlabel("Timepoint")
        self.axes.set_ylabel(self.y_label)
        self.axes.grid(True, alpha=0.3)
        if not curves:
            self.axes.text(
                0.5,
                0.5,
                empty_message,
                ha="center",
                va="center",
                transform=self.axes.transAxes,
            )
        else:
            max_timepoint = 0
            for label_value, curve in sorted(curves.items()):
                color = None if curve_colors is None else curve_colors.get(label_value)
                label_text = (
                    f"Label {label_value}"
                    if curve_labels is None
                    else curve_labels.get(label_value, f"Label {label_value}")
                )
                # Timepoints are displayed 1-based to match the saved metadata.
                timepoints = np.arange(1, curve.size + 1)
                max_timepoint = max(max_timepoint, int(curve.size))
                self.axes.plot(
                    timepoints,
                    curve,
                    linewidth=2,
                    color=color,
                    label=label_text,
                )
                self.axes.scatter(timepoints, curve, s=18, color=color)
            if steady_state_end_index is not None:
                steady_state_timepoint = int(np.clip(steady_state_end_index + 1, 1, max_timepoint))
                self.axes.axvline(
                    x=steady_state_timepoint,
                    color="black",
                    linestyle="--",
                    linewidth=1.5,
                    alpha=0.8,
                    label=f"Steady state end ({steady_state_timepoint})",
                )
            self.axes.legend(loc="best")
        self.draw_idle()


def aifartist_mouse_wheel(viewer: napari.Viewer, event) -> None:
    signed_delta = float(event.delta[1]) if event.native.inverted() else -float(event.delta[1])
    widget = getattr(viewer, "_aifartist_widget", None)
    modifier_flags = event_modifier_flags(event)

    if viewer.dims.ndisplay == 2 and "control" not in modifier_flags:
        hidden_axes = viewer.dims.not_displayed
        if not hidden_axes:
            return

        hidden_axis = hidden_axes[0]
        viewer.dims._scroll_progress += signed_delta
        while abs(viewer.dims._scroll_progress) >= 1:
            step_offset = -1 if viewer.dims._scroll_progress < 0 else 1
            viewer.dims.set_current_step(
                hidden_axis,
                viewer.dims.current_step[hidden_axis] + step_offset,
            )
            viewer.dims._scroll_progress -= step_offset
        event.handled = True
        return

    if viewer.dims.ndisplay == 3 and "shift" in modifier_flags and "control" not in modifier_flags and "alt" not in modifier_flags:
        if widget is not None:
            widget.adjust_window_limit_from_scroll("high", signed_delta)
            event.handled = True
        return

    if viewer.dims.ndisplay == 3 and "alt" in modifier_flags and "control" not in modifier_flags and "shift" not in modifier_flags:
        if widget is not None:
            widget.adjust_window_limit_from_scroll("low", signed_delta)
            event.handled = True
        return

    if viewer.dims.ndisplay in (2, 3) and "control" in modifier_flags and "shift" not in modifier_flags and "alt" not in modifier_flags:
        if widget is not None:
            widget.step_frame_from_scroll(signed_delta)
            event.handled = True
        return

    if "control" in modifier_flags and "shift" in modifier_flags:
        viewer.camera.zoom *= 1.1 ** signed_delta
        event.handled = True


def aifartist_right_click_erase(viewer: napari.Viewer, event):
    widget = getattr(viewer, "_aifartist_widget", None)
    if widget is None or widget.labels_layer is None:
        return
    if viewer.dims.ndisplay != 2 or event.button != 2 or event.modifiers:
        return
    if viewer.layers.selection.active is not widget.labels_layer:
        return
    if widget.labels_layer.mode == "polygon":
        # In polygon mode napari uses right-click to remove the last vertex.
        return

    previous_mode = widget.labels_layer.mode
    widget._set_labels_mode("erase")
    event.handled = True
    yield

    while event.type == "mouse_move":
        event.handled = True
        yield

    if widget.labels_layer is not None:
        if viewer.dims.ndisplay == 2:
            widget._set_labels_mode(previous_mode)
        else:
            widget._sync_roi_interaction_mode()


class AIFArtistWidget(QWidget):
    def __init__(
        self,
        viewer: napari.Viewer,
        records: Sequence[ImageRecord],
        output_root: Path,
        rater_name: str,
        start_index: int = 0,
        include_completed: bool = False,
        write_sidecars: bool = False,
    ) -> None:
        super().__init__()
        self.viewer = viewer
        self.records = list(records)
        self.output_root = output_root
        self.rater_name = sanitize_label(rater_name)
        self.include_completed = include_completed
        self.write_sidecars = write_sidecars
        self.current_index = min(max(start_index, 0), max(len(self.records) - 1, 0))
        self.current_record: ImageRecord | None = None
        self.current_image: nib.Nifti1Image | None = None
        self.current_data: np.ndarray | None = None
        self.current_curve: np.ndarray | None = None
        self.current_spacing: tuple[float, float, float] = (1.0, 1.0, 1.0)
        self.current_window_control_range: tuple[float, float] = (0.0, 1.0)
        self.current_ornt_source_to_display: np.ndarray = np.array([[0.0, 1.0], [1.0, 1.0], [2.0, 1.0]])
        self.current_ornt_display_to_source: np.ndarray = np.array([[0.0, 1.0], [1.0, 1.0], [2.0, 1.0]])
        self.current_2d_order: tuple[int, int, int] = DEFAULT_2D_ORDER
        self.current_2d_slice_indices: dict[int, int] = {0: 0, 1: 0, 2: 0}
        self.has_entered_2d_view = False
        self._frame_scroll_progress = 0.0
        self.current_intensity_bounds: tuple[float, float] = (0.0, 1.0)
        self.image_layer: Image | None = None
        self.labels_layer: Labels | None = None
        self._updating_window_controls = False
        self._record_load_request_id = 0
        self._record_load_in_progress = False
        self._prefetch_request_id = 0
        self._prefetched_index: int | None = None
        self._prefetched_record: LoadedRecord | None = None
        # Deliberately unparented: a child pool would be deleted with this dock widget when the
        # napari window closes, before run_artist() can wait on it for pending saves.
        self.save_thread_pool = QThreadPool()
        self.pending_save_count = 0
        self.final_aif_labels: set[int] = set(DEFAULT_FINAL_AIF_LABELS)
        self.steady_state_end_index: int | None = None
        self.preferred_2d_mode = "paint"
        self._setting_labels_mode = False
        self.setMinimumWidth(0)

        self._curve_timer = QTimer(self)
        self._curve_timer.setInterval(150)
        self._curve_timer.setSingleShot(True)
        self._curve_timer.timeout.connect(self._refresh_curve)
        self.viewer._aifartist_widget = self
        if aifartist_right_click_erase not in self.viewer.mouse_drag_callbacks:
            self.viewer.mouse_drag_callbacks.insert(0, aifartist_right_click_erase)
        self.viewer.mouse_wheel_callbacks.clear()
        self.viewer.mouse_wheel_callbacks.append(aifartist_mouse_wheel)
        self.viewer.dims.events.ndisplay.connect(self._on_ndisplay_changed)
        self.viewer.dims.events.order.connect(self._on_dims_order_changed)
        self.viewer.dims.events.current_step.connect(self._on_current_step_changed)

        self._build_ui()
        self._ensure_derivative_description()
        if not self.include_completed:
            self._jump_to_first_unsaved(start_index)
        self._set_status("Loading image...")

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout()
        root_layout.setContentsMargins(10, 10, 10, 10)
        root_layout.setSpacing(8)

        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        info_group = QGroupBox("Session")
        info_layout = QFormLayout()
        info_layout.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        self.rater_edit = QLineEdit(self.rater_name)
        self.rater_edit.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.rater_edit.editingFinished.connect(self._on_rater_changed)
        self.queue_spinbox = QSpinBox()
        self.queue_spinbox.setMinimum(1)
        self.queue_spinbox.setMaximum(1)
        self.queue_spinbox.setValue(1)
        self.queue_spinbox.setKeyboardTracking(False)
        self.queue_spinbox.editingFinished.connect(self._on_queue_number_edited)
        self.queue_total_label = QLabel("/ 0")
        queue_row = QHBoxLayout()
        queue_row.setContentsMargins(0, 0, 0, 0)
        queue_row.addWidget(self.queue_spinbox)
        queue_row.addWidget(self.queue_total_label)
        queue_row.addStretch(1)
        queue_widget = QWidget()
        queue_widget.setLayout(queue_row)
        self.file_label = QLabel("-")
        self.file_label.setWordWrap(True)
        self.file_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.status_label = QLabel("Ready")
        self.status_label.setWordWrap(True)
        self.status_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.roi_summary_label = QLabel("0 voxels")
        info_layout.addRow("Rater", self.rater_edit)
        info_layout.addRow("Queue", queue_widget)
        info_layout.addRow("Image", self.file_label)
        info_layout.addRow("Status", self.status_label)
        info_layout.addRow("ROI", self.roi_summary_label)
        info_group.setLayout(info_layout)
        self.info_group = info_group
        self.info_toggle_button = QPushButton("Hide Session")
        self.info_toggle_button.setCheckable(True)
        self.info_toggle_button.setChecked(True)
        self.info_toggle_button.toggled.connect(
            lambda checked: self._toggle_section(self.info_group, self.info_toggle_button, "Session", checked)
        )
        layout.addWidget(self.info_toggle_button)
        layout.addWidget(self.info_group)

        frame_group = QGroupBox("Display Frame")
        frame_layout = QVBoxLayout()
        slider_row = QHBoxLayout()
        self.frame_slider = QSlider(Qt.Horizontal)
        self.frame_slider.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.frame_slider.setMinimum(0)
        self.frame_slider.valueChanged.connect(self._on_frame_changed)
        self.frame_spinbox = QSpinBox()
        # The slider holds the 0-based frame index; the spinbox shows it 1-based.
        self.frame_spinbox.setMinimum(1)
        self.frame_spinbox.valueChanged.connect(lambda value: self.frame_slider.setValue(value - 1))
        self.frame_slider.valueChanged.connect(lambda value: self.frame_spinbox.setValue(value + 1))
        slider_row.addWidget(self.frame_slider)
        slider_row.addWidget(self.frame_spinbox)
        frame_layout.addLayout(slider_row)
        self.label_type_combo = QComboBox()
        for label_value in AIF_LABEL_VALUES:
            self.label_type_combo.addItem(f"{DEFAULT_LABEL_NAME} {label_value}", label_value)
        self.label_type_combo.addItem(f"{TUMOR_LABEL_NAME} {TUMOR_LABEL_VALUE}", TUMOR_LABEL_VALUE)
        self.label_type_combo.currentIndexChanged.connect(self._on_label_type_changed)
        frame_layout.addWidget(self.label_type_combo)
        frame_group.setLayout(frame_layout)
        self.frame_group = frame_group
        self.frame_toggle_button = QPushButton("Hide Display Frame")
        self.frame_toggle_button.setCheckable(True)
        self.frame_toggle_button.setChecked(True)
        self.frame_toggle_button.toggled.connect(
            lambda checked: self._toggle_section(self.frame_group, self.frame_toggle_button, "Display Frame", checked)
        )
        layout.addWidget(self.frame_toggle_button)
        layout.addWidget(self.frame_group)

        window_group = QGroupBox("Window / Level")
        window_layout = QFormLayout()
        self.window_low_spinbox = QDoubleSpinBox()
        self.window_low_spinbox.setDecimals(3)
        self.window_low_spinbox.setKeyboardTracking(False)
        self.window_low_spinbox.valueChanged.connect(self._on_window_limits_changed)
        self.window_low_slider = QSlider(Qt.Horizontal)
        self.window_low_slider.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.window_low_slider.setRange(0, 1000)
        self.window_low_slider.valueChanged.connect(self._on_window_slider_changed)
        self.window_high_spinbox = QDoubleSpinBox()
        self.window_high_spinbox.setDecimals(3)
        self.window_high_spinbox.setKeyboardTracking(False)
        self.window_high_spinbox.valueChanged.connect(self._on_window_limits_changed)
        self.window_high_slider = QSlider(Qt.Horizontal)
        self.window_high_slider.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.window_high_slider.setRange(0, 1000)
        self.window_high_slider.valueChanged.connect(self._on_window_slider_changed)
        self.window_auto_button = QPushButton("Auto")
        self.window_auto_button.clicked.connect(self._auto_window_current_frame)
        self.window_auto_button.setToolTip("Auto-set contrast from the currently displayed frame")

        low_row = QHBoxLayout()
        low_row.addWidget(self.window_low_spinbox)
        low_row.addWidget(self.window_low_slider)
        high_row = QHBoxLayout()
        high_row.addWidget(self.window_high_spinbox)
        high_row.addWidget(self.window_high_slider)
        window_layout.addRow("Low", low_row)
        window_layout.addRow("High", high_row)
        window_layout.addRow("Auto", self.window_auto_button)
        window_group.setLayout(window_layout)
        self.window_group = window_group
        self.window_toggle_button = QPushButton("Hide Window / Level")
        self.window_toggle_button.setCheckable(True)
        self.window_toggle_button.setChecked(True)
        self.window_toggle_button.toggled.connect(
            lambda checked: self._toggle_section(self.window_group, self.window_toggle_button, "Window / Level", checked)
        )
        layout.addWidget(self.window_toggle_button)
        layout.addWidget(self.window_group)

        self.curve_canvas = CurveCanvas()
        self.curve_canvas.set_click_callback(self._on_curve_clicked)
        layout.addWidget(self.curve_canvas)
        self.show_first_normalized_checkbox = QCheckBox("Show first-point normalized graph")
        self.show_first_normalized_checkbox.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.show_first_normalized_checkbox.setToolTip("Toggle the graph normalized to the first timepoint")
        self.show_first_normalized_checkbox.toggled.connect(self._update_curve_visibility)
        layout.addWidget(self.show_first_normalized_checkbox)
        self.first_normalized_curve_canvas = CurveCanvas(
            title="ROI Signal Intensity (Normalized to First Point)",
            y_label="Relative intensity",
        )
        self.first_normalized_curve_canvas.setVisible(False)
        layout.addWidget(self.first_normalized_curve_canvas)
        self.show_second_normalized_checkbox = QCheckBox("Show second-point normalized graph")
        self.show_second_normalized_checkbox.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.show_second_normalized_checkbox.setToolTip("Toggle the graph normalized to the second timepoint")
        self.show_second_normalized_checkbox.toggled.connect(self._update_curve_visibility)
        layout.addWidget(self.show_second_normalized_checkbox)
        self.second_normalized_curve_canvas = CurveCanvas(
            title="ROI Signal Intensity (Normalized to Second Point)",
            y_label="Relative intensity",
        )
        self.first_normalized_curve_canvas.set_click_callback(self._on_curve_clicked)
        self.second_normalized_curve_canvas.set_click_callback(self._on_curve_clicked)
        self.second_normalized_curve_canvas.setVisible(False)
        layout.addWidget(self.second_normalized_curve_canvas)

        button_row = QGridLayout()
        button_row.setContentsMargins(0, 0, 0, 0)
        button_row.setHorizontalSpacing(6)
        button_row.setVerticalSpacing(6)
        self.prev_button = QPushButton("Previous")
        self.prev_button.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.prev_button.clicked.connect(self.load_previous)
        self.clear_button = QPushButton("Clear ROI")
        self.clear_button.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.clear_button.clicked.connect(self.clear_roi)
        self.skip_button = QPushButton("Skip")
        self.skip_button.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.skip_button.clicked.connect(self.load_next)
        self.flag_button = QPushButton("Flag + Skip")
        self.flag_button.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.flag_button.clicked.connect(self.flag_current_and_advance)
        self.flag_button.setToolTip("Flag the current image and move to the next one")
        button_row.addWidget(self.prev_button, 0, 0)
        button_row.addWidget(self.clear_button, 0, 1)
        button_row.addWidget(self.skip_button, 1, 0)
        button_row.addWidget(self.flag_button, 1, 1)
        layout.addLayout(button_row)

        self.save_button = QPushButton("Save ROI + Next")
        self.save_button.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.save_button.clicked.connect(self.save_current_and_advance)
        self.save_button.setShortcut("Ctrl+Return")
        self.save_button.setToolTip(
            "Save the current ROI and advance to the next image (Ctrl+Enter)"
        )
        layout.addWidget(self.save_button)

        layout.addStretch(1)
        root_layout.addLayout(layout)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setLayout(root_layout)

    def _toggle_section(
        self,
        group_box: QGroupBox,
        button: QPushButton,
        title: str,
        checked: bool,
    ) -> None:
        group_box.setVisible(checked)
        button.setText(f"Hide {title}" if checked else f"Show {title}")

    def _on_label_type_changed(self, index: int) -> None:
        if self.labels_layer is None:
            return
        label_value = self.label_type_combo.itemData(index)
        if label_value is None:
            return
        self.labels_layer.selected_label = int(label_value)

    def _best_aif_label_by_quality(self, available_labels: Sequence[int]) -> int | None:
        if self.current_data is None or self.labels_layer is None:
            return None

        label_data = np.asarray(self.labels_layer.data)
        best_label: int | None = None
        best_quality = float("-inf")
        for label_value in available_labels:
            label_mask = label_data == int(label_value)
            if not np.any(label_mask):
                continue
            curve = self.current_data[label_mask].mean(axis=0)
            label_quality = float(quality_ultimate(curve))
            if not np.isfinite(label_quality):
                continue
            if (
                best_label is None
                or label_quality > best_quality
                or (label_quality == best_quality and int(label_value) < best_label)
            ):
                best_label = int(label_value)
                best_quality = label_quality
        return best_label

    def _prompt_final_aif_labels_for_save(self, available_labels: Sequence[int]) -> tuple[int, ...] | None:
        normalized_labels = tuple(sorted({int(value) for value in available_labels if int(value) in AIF_LABEL_VALUES}))
        if not normalized_labels:
            return None
        if len(normalized_labels) == 1:
            selected_labels = (normalized_labels[0],)
            self.final_aif_labels = set(selected_labels)
            return selected_labels

        dialog = QDialog(self)
        dialog.setWindowTitle("Select final AIF label(s)")
        dialog.setModal(True)

        layout = QVBoxLayout(dialog)
        prompt_label = QLabel("Choose one or more AIF ROI labels to save as the final AIF mask.")
        prompt_label.setWordWrap(True)
        layout.addWidget(prompt_label)

        checkbox_map: dict[int, QCheckBox] = {}
        default_label = self._best_aif_label_by_quality(normalized_labels)
        if default_label is None:
            default_label = normalized_labels[0]

        for label_value in normalized_labels:
            checkbox = QCheckBox(f"{DEFAULT_LABEL_NAME} {label_value}")
            checkbox.setChecked(label_value == default_label)
            checkbox_map[label_value] = checkbox
            layout.addWidget(checkbox)

        button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        button_box.accepted.connect(dialog.accept)
        button_box.rejected.connect(dialog.reject)
        layout.addWidget(button_box)

        while True:
            if dialog.exec() != QDialog.Accepted:
                return None
            selected_labels = tuple(
                label_value for label_value, checkbox in checkbox_map.items() if checkbox.isChecked()
            )
            if selected_labels:
                self.final_aif_labels = set(selected_labels)
                return tuple(sorted(selected_labels))
            QMessageBox.warning(self, "AIFArtist", "Select at least one AIF label to save.")

    def _on_curve_clicked(self, event) -> None:
        if self.current_data is None:
            return
        if event.inaxes is None or event.xdata is None:
            return
        frame_count = int(self.current_data.shape[-1])
        if frame_count <= 0:
            return
        # The plot's x-axis is 1-based; convert back to a 0-based array index.
        clicked_index = int(np.clip(np.rint(event.xdata) - 1, 0, frame_count - 1))
        self.steady_state_end_index = clicked_index
        self._set_status(f"Steady state end set to timepoint {clicked_index + 1}.")
        self._refresh_curve()

    def _jump_to_first_unsaved(self, requested_index: int) -> None:
        if not self.records:
            self.current_index = 0
            return
        for index in range(max(requested_index, 0), len(self.records)):
            if not existing_mask_path_for_record(
                self.output_root,
                self.records[index],
                self.rater_name,
            ).exists():
                self.current_index = index
                return
        self.current_index = min(max(requested_index, 0), len(self.records) - 1)

    def _ensure_derivative_description(self) -> None:
        self.output_root.mkdir(parents=True, exist_ok=True)
        dataset_description = self.output_root / "dataset_description.json"
        if dataset_description.exists():
            return
        dataset_description.write_text(
            json.dumps(
                {
                    "Name": "AIFArtist manual AIF derivatives",
                    "BIDSVersion": "1.10.0",
                    "DatasetType": "derivative",
                    "GeneratedBy": [
                        {
                            "Name": "AIFArtist",
                            "Version": "0.1.0",
                            "Description": "Manual arterial input function ROI annotation with napari",
                        }
                    ],
                },
                indent=2,
            )
            + "\n"
        )

    def _on_rater_changed(self) -> None:
        new_name = sanitize_label(self.rater_edit.text())
        if not new_name:
            self.rater_edit.setText(self.rater_name)
            return
        if new_name == self.rater_name:
            return
        self.rater_name = new_name
        self.rater_edit.setText(new_name)
        # The prefetched image carries the previous rater's saved mask; discard it.
        self._clear_prefetch_state()
        if self.current_record is not None:
            if not self._load_existing_mask() and self.labels_layer is not None:
                # Don't leave the previous rater's ROI on screen for the new rater.
                self.labels_layer.data = np.zeros_like(self.labels_layer.data, dtype=np.uint8)
                self.steady_state_end_index = None
                self._refresh_curve()
            self._request_prefetch(self.current_index + 1)
        self._set_status(
            f"Rater changed to {new_name}. Outputs now save under this rater; the queue still "
            "reflects the completed/flagged images of the rater set at launch."
        )

    def _bind_label_events(self) -> None:
        assert self.labels_layer is not None
        for event_name in ("paint", "set_data", "labels_update", "data"):
            getattr(self.labels_layer.events, event_name).connect(self._queue_curve_refresh)
        self.labels_layer.events.mode.connect(self._on_labels_mode_changed)

    def _set_labels_mode(self, mode: str) -> None:
        """Change the labels mode without treating it as the rater's own tool choice."""
        if self.labels_layer is None:
            return
        self._setting_labels_mode = True
        try:
            self.labels_layer.mode = mode
        finally:
            self._setting_labels_mode = False

    def _on_labels_mode_changed(self, event=None) -> None:
        if self._setting_labels_mode or self.labels_layer is None or self.viewer.dims.ndisplay != 2:
            return
        mode = str(self.labels_layer.mode)
        if mode in DRAWING_MODES_2D:
            self.preferred_2d_mode = mode

    def _queue_curve_refresh(self, event=None) -> None:
        self._curve_timer.start()

    def _set_status(self, message: str) -> None:
        self.status_label.setText(message)

    def _clear_prefetch_state(self) -> None:
        self._prefetch_request_id += 1
        self._prefetched_index = None
        self._prefetched_record = None

    def _set_record_loading_state(self, is_loading: bool) -> None:
        self._record_load_in_progress = is_loading
        for widget in (
            self.prev_button,
            self.clear_button,
            self.skip_button,
            self.flag_button,
            self.save_button,
            self.frame_slider,
            self.frame_spinbox,
            self.queue_spinbox,
        ):
            widget.setEnabled(not is_loading)
        if self.labels_layer is not None:
            self.labels_layer.editable = not is_loading
            if is_loading:
                self._set_labels_mode("pan_zoom")
            else:
                self._sync_roi_interaction_mode()

    def _update_curve_visibility(self) -> None:
        self.first_normalized_curve_canvas.setVisible(self.show_first_normalized_checkbox.isChecked())
        self.second_normalized_curve_canvas.setVisible(self.show_second_normalized_checkbox.isChecked())

    def _clear_curve_canvases(self) -> None:
        self.curve_canvas.update_curve(None)
        self.first_normalized_curve_canvas.update_curve(None)
        self.second_normalized_curve_canvas.update_curve(None)

    def _clear_loaded_record_state(self, message: str) -> None:
        self._set_record_loading_state(False)
        self._clear_prefetch_state()
        self.current_index = 0
        self.current_record = None
        self.current_image = None
        self.current_data = None
        self.current_curve = None
        self.queue_spinbox.blockSignals(True)
        self.queue_spinbox.setMaximum(1)
        self.queue_spinbox.setValue(1)
        self.queue_spinbox.blockSignals(False)
        self.queue_total_label.setText("/ 0")
        self.file_label.setText("-")
        self.roi_summary_label.setText("0 voxels")
        self._clear_curve_canvases()
        self.frame_slider.blockSignals(True)
        self.frame_spinbox.blockSignals(True)
        self.frame_slider.setMaximum(0)
        self.frame_spinbox.setMaximum(1)
        self.frame_slider.setValue(0)
        self.frame_spinbox.setValue(1)
        self.frame_slider.blockSignals(False)
        self.frame_spinbox.blockSignals(False)
        if self.image_layer is not None:
            self.image_layer.visible = False
        if self.labels_layer is not None:
            self.labels_layer.data = np.zeros_like(self.labels_layer.data, dtype=np.uint8)
            self.labels_layer.visible = False
        self._set_status(message)

    def _apply_loaded_record(self, index: int, loaded_record: LoadedRecord) -> None:
        self._clear_prefetch_state()
        self.current_index = min(max(index, 0), len(self.records) - 1)
        record = loaded_record.record
        data = loaded_record.data
        self.current_record = record
        self.current_image = loaded_record.source_image
        self.current_data = data
        self.current_curve = None
        self.current_2d_order = DEFAULT_2D_ORDER
        self.current_2d_slice_indices = {axis: data.shape[axis] // 2 for axis in range(3)}
        self.has_entered_2d_view = False
        self.current_spacing = loaded_record.spacing
        self.current_intensity_bounds = loaded_record.intensity_bounds
        self.current_ornt_source_to_display = loaded_record.source_to_display
        self.current_ornt_display_to_source = loaded_record.display_to_source
        self.steady_state_end_index = loaded_record.existing_steady_state_end_index
        if self.steady_state_end_index is not None:
            self.steady_state_end_index = int(
                np.clip(self.steady_state_end_index, 0, data.shape[-1] - 1)
            )

        frame_count = data.shape[-1]
        default_frame = loaded_record.default_frame
        auto_limits = compute_auto_contrast_limits(
            data[..., default_frame],
            self.current_intensity_bounds,
        )
        preserved_limits = auto_limits
        if self.image_layer is not None:
            current_limits = tuple(float(value) for value in self.image_layer.contrast_limits)
            if len(current_limits) == 2 and np.all(np.isfinite(current_limits)) and current_limits[0] < current_limits[1]:
                preserved_limits = current_limits
        self.frame_slider.blockSignals(True)
        self.frame_spinbox.blockSignals(True)
        self.frame_slider.setMaximum(frame_count - 1)
        self.frame_spinbox.setMaximum(frame_count)
        self.frame_slider.setValue(default_frame)
        self.frame_spinbox.setValue(default_frame + 1)
        self.frame_slider.blockSignals(False)
        self.frame_spinbox.blockSignals(False)

        if self.image_layer is None:
            self.image_layer = self.viewer.add_image(
                data[..., default_frame],
                name="Dynamic 3D volume",
                colormap="gray",
                rendering="mip",
                depiction="volume",
                scale=self.current_spacing,
                contrast_limits=preserved_limits,
            )
        else:
            self.image_layer.data = data[..., default_frame]
            self.image_layer.scale = self.current_spacing
            self.image_layer.contrast_limits = preserved_limits
        self.image_layer.visible = True

        control_bounds = (
            min(self.current_intensity_bounds[0], preserved_limits[0]),
            max(self.current_intensity_bounds[1], preserved_limits[1]),
        )
        self._configure_window_level_controls(control_bounds)
        self._set_window_level_controls(*preserved_limits)

        if self.labels_layer is None:
            self.labels_layer = self.viewer.add_labels(
                np.zeros(data.shape[:3], dtype=np.uint8),
                name="AIF ROI",
                scale=self.current_spacing,
            )
            self.labels_layer.opacity = 0.55
            self.labels_layer.brush_size = 3
            self.labels_layer.n_edit_dimensions = 2
            self.labels_layer.selected_label = 1
            self._bind_label_events()
        else:
            self.labels_layer.data = np.zeros(data.shape[:3], dtype=np.uint8)
            self.labels_layer.scale = self.current_spacing
            self.labels_layer.brush_size = 3
            self.labels_layer.n_edit_dimensions = 2
            self.labels_layer.selected_label = 1
        if loaded_record.existing_mask is not None:
            self.labels_layer.data = np.asarray(loaded_record.existing_mask, dtype=np.uint8)
        self.labels_layer.visible = True
        self._on_label_type_changed(self.label_type_combo.currentIndex())

        self.viewer.dims.ndisplay = 3
        self._apply_default_view(reset_camera=True)
        self.queue_spinbox.blockSignals(True)
        self.queue_spinbox.setMaximum(max(len(self.records), 1))
        self.queue_spinbox.setValue(self.current_index + 1)
        self.queue_spinbox.blockSignals(False)
        self.queue_total_label.setText(f"/ {len(self.records)}")
        self.file_label.setText(str(record.image_path))
        self._set_status(
            f"Loaded frame {default_frame + 1} with the largest increase in average signal intensity, "
            "coronal view, and voxel spacing "
            f"{self.current_spacing[0]:.2f} x {self.current_spacing[1]:.2f} x {self.current_spacing[2]:.2f} mm."
        )
        self._refresh_curve()
        self._request_prefetch(self.current_index + 1)

    def _request_prefetch(self, index: int) -> None:
        if not self.records or index < 0 or index >= len(self.records):
            self._clear_prefetch_state()
            return
        if self._prefetched_index == index and self._prefetched_record is not None:
            return

        self._prefetch_request_id += 1
        request_id = self._prefetch_request_id
        self._prefetched_index = None
        self._prefetched_record = None

        task = LoadTask(
            request_id,
            index,
            self.records[index],
            self.output_root,
            self.rater_name,
        )
        task.signals.finished.connect(self._on_prefetch_loaded)
        task.signals.failed.connect(self._on_prefetch_failed)
        self.save_thread_pool.start(task)

    def _on_prefetch_loaded(
        self,
        request_id: int,
        index: int,
        loaded_record: LoadedRecord,
    ) -> None:
        if request_id != self._prefetch_request_id:
            return
        self._prefetched_index = index
        self._prefetched_record = loaded_record

    def _on_prefetch_failed(
        self,
        request_id: int,
        index: int,
        record_name: str,
        error_message: str,
    ) -> None:
        if request_id != self._prefetch_request_id:
            return
        self._prefetched_index = None
        self._prefetched_record = None

    def _request_background_record_load(self, index: int, status_message: str) -> None:
        if not self.records:
            self._clear_loaded_record_state("No input images found.")
            return

        target_index = min(max(index, 0), len(self.records) - 1)
        if self._prefetched_index == target_index and self._prefetched_record is not None:
            self._apply_loaded_record(target_index, self._prefetched_record)
            self._set_record_loading_state(False)
            self._set_status(status_message)
            return

        self._record_load_request_id += 1
        request_id = self._record_load_request_id
        self._set_record_loading_state(True)
        self._set_status(status_message)

        task = LoadTask(
            request_id,
            target_index,
            self.records[target_index],
            self.output_root,
            self.rater_name,
        )
        task.signals.finished.connect(self._on_background_record_loaded)
        task.signals.failed.connect(self._on_background_record_failed)
        self.save_thread_pool.start(task)

    def _on_background_record_loaded(
        self,
        request_id: int,
        index: int,
        loaded_record: LoadedRecord,
    ) -> None:
        if request_id != self._record_load_request_id:
            return
        self._apply_loaded_record(index, loaded_record)
        self._set_record_loading_state(False)

    def _on_background_record_failed(
        self,
        request_id: int,
        index: int,
        record_name: str,
        error_message: str,
    ) -> None:
        if request_id != self._record_load_request_id:
            return
        self._set_record_loading_state(False)
        self._show_error(f"Failed to load {record_name}: {error_message}")

    def step_frame_from_scroll(self, signed_delta: float) -> None:
        if self.current_data is None:
            return

        self._frame_scroll_progress -= signed_delta
        while abs(self._frame_scroll_progress) >= 1:
            step_offset = -1 if self._frame_scroll_progress < 0 else 1
            next_frame = int(np.clip(self.frame_slider.value() + step_offset, 0, self.current_data.shape[-1] - 1))
            if next_frame == self.frame_slider.value():
                self._frame_scroll_progress = 0.0
                return
            self.frame_slider.setValue(next_frame)
            self._frame_scroll_progress -= step_offset

    def _on_frame_changed(self, frame_index: int) -> None:
        if self.current_data is None or self.image_layer is None:
            return
        clamped_index = int(np.clip(frame_index, 0, self.current_data.shape[-1] - 1))
        if clamped_index != frame_index:
            self.frame_slider.setValue(clamped_index)
            return
        self.image_layer.data = self.current_data[..., clamped_index]

    def adjust_window_limit_from_scroll(self, bound: str, signed_delta: float) -> None:
        if self.image_layer is None:
            return

        low_value, high_value = (float(value) for value in self.image_layer.contrast_limits)
        control_lower, control_upper = self.current_window_control_range
        step_size = max(self.window_high_spinbox.singleStep(), 0.001)
        minimum_gap = step_size
        delta_step = -signed_delta * step_size

        if bound == "high":
            high_value = float(np.clip(high_value + delta_step, low_value + minimum_gap, control_upper))
        elif bound == "low":
            low_value = float(np.clip(low_value + delta_step, control_lower, high_value - minimum_gap))
        else:
            raise ValueError(f"Unsupported window bound: {bound}")

        self.image_layer.contrast_limits = (low_value, high_value)
        self._set_window_level_controls(low_value, high_value)

    def _configure_window_level_controls(self, bounds: tuple[float, float]) -> None:
        lower_bound, upper_bound = bounds
        if not np.isfinite(lower_bound) or not np.isfinite(upper_bound) or lower_bound == upper_bound:
            lower_bound, upper_bound = 0.0, 1.0

        control_lower, control_upper = compute_window_control_range((lower_bound, upper_bound))
        self.current_window_control_range = (control_lower, control_upper)

        step = max((control_upper - control_lower) / 500.0, 0.001)
        self.window_low_spinbox.blockSignals(True)
        self.window_high_spinbox.blockSignals(True)
        self.window_low_spinbox.setRange(control_lower, control_upper)
        self.window_high_spinbox.setRange(control_lower, control_upper)
        self.window_low_spinbox.setSingleStep(step)
        self.window_high_spinbox.setSingleStep(step)
        self.window_low_spinbox.blockSignals(False)
        self.window_high_spinbox.blockSignals(False)

    def _set_window_level_controls(self, low_value: float, high_value: float) -> None:
        self._updating_window_controls = True
        self.window_low_spinbox.setValue(low_value)
        self.window_high_spinbox.setValue(high_value)
        self.window_low_slider.setValue(self._window_value_to_slider_position(low_value))
        self.window_high_slider.setValue(self._window_value_to_slider_position(high_value))
        self._updating_window_controls = False

    def _window_value_to_slider_position(self, value: float) -> int:
        lower_bound, upper_bound = self.current_window_control_range
        if upper_bound <= lower_bound:
            return 0
        fraction = (value - lower_bound) / (upper_bound - lower_bound)
        clamped_fraction = float(np.clip(fraction, 0.0, 1.0))
        return int(round(clamped_fraction * self.window_low_slider.maximum()))

    def _slider_position_to_window_value(self, position: int) -> float:
        lower_bound, upper_bound = self.current_window_control_range
        maximum = max(self.window_low_slider.maximum(), 1)
        fraction = position / maximum
        return lower_bound + fraction * (upper_bound - lower_bound)

    def _on_window_limits_changed(self, value: float) -> None:
        if self._updating_window_controls or self.image_layer is None:
            return

        low_value = self.window_low_spinbox.value()
        high_value = self.window_high_spinbox.value()
        if low_value >= high_value:
            if self.sender() is self.window_low_spinbox:
                low_value = min(low_value, high_value - self.window_low_spinbox.singleStep())
            else:
                high_value = max(high_value, low_value + self.window_high_spinbox.singleStep())
            self._set_window_level_controls(low_value, high_value)

        self.image_layer.contrast_limits = (low_value, high_value)

    def _on_window_slider_changed(self, position: int) -> None:
        if self._updating_window_controls:
            return

        low_value = self._slider_position_to_window_value(self.window_low_slider.value())
        high_value = self._slider_position_to_window_value(self.window_high_slider.value())
        minimum_gap = max(self.window_low_spinbox.singleStep(), 0.001)
        if low_value >= high_value:
            if self.sender() is self.window_low_slider:
                low_value = min(low_value, high_value - minimum_gap)
            else:
                high_value = max(high_value, low_value + minimum_gap)
        self._set_window_level_controls(low_value, high_value)
        if self.image_layer is not None:
            self.image_layer.contrast_limits = (low_value, high_value)

    def _auto_window_current_frame(self) -> None:
        if self.current_data is None or self.image_layer is None:
            return
        frame_index = int(self.frame_slider.value())
        auto_limits = compute_auto_contrast_limits(
            self.current_data[..., frame_index],
            self.current_intensity_bounds,
        )
        self.image_layer.contrast_limits = auto_limits
        self._set_window_level_controls(*auto_limits)

    def _on_ndisplay_changed(self, event=None) -> None:
        self._apply_default_view(reset_camera=False)

    def _on_dims_order_changed(self, event=None) -> None:
        self._store_current_2d_view_state()

    def _on_current_step_changed(self, event=None) -> None:
        self._store_current_2d_view_state()

    def _store_current_2d_view_state(self) -> None:
        if self.current_data is None or self.viewer.dims.ndisplay != 2:
            return

        self.current_2d_order = normalize_2d_order(self.viewer.dims.order)
        hidden_axis = self.current_2d_order[0]
        self.current_2d_slice_indices[hidden_axis] = int(self.viewer.dims.current_step[hidden_axis])

    def _apply_default_view(self, reset_camera: bool) -> None:
        if self.current_data is None:
            return

        self.viewer.scale_bar.visible = True
        self.viewer.scale_bar.unit = "mm"

        if self.viewer.dims.ndisplay == 2:
            if not self.has_entered_2d_view:
                self.current_2d_order = self._suggest_initial_2d_order()
            self.current_2d_order = normalize_2d_order(self.current_2d_order)
            hidden_axis = self.current_2d_order[0]
            default_slice_index = self.current_data.shape[hidden_axis] // 2
            slice_index = self.current_2d_slice_indices.get(hidden_axis, default_slice_index)

            self.viewer.dims.order = self.current_2d_order
            self.viewer.dims.set_current_step(
                hidden_axis,
                int(np.clip(slice_index, 0, self.current_data.shape[hidden_axis] - 1)),
            )
            self.viewer.camera.mouse_zoom = False
            if reset_camera:
                self.viewer.reset_view()
            self.has_entered_2d_view = True
            self._sync_roi_interaction_mode()
            return

        self.viewer.camera.mouse_zoom = True
        if reset_camera:
            self.viewer.reset_view()
            self.viewer.camera.set_view_direction((0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        self._sync_roi_interaction_mode()

    def _suggest_initial_2d_order(self) -> tuple[int, int, int]:
        if self.current_data is None:
            return DEFAULT_2D_ORDER

        shape = self.current_data.shape[:3]
        spacing = self.current_spacing
        in_plane_resolution = {
            axis: float(spacing[(axis + 1) % 3] * spacing[(axis + 2) % 3])
            for axis in range(3)
        }
        best_hidden_axis = min(
            range(3),
            key=lambda axis: (in_plane_resolution[axis], int(shape[axis]), axis),
        )
        visible_axes = [axis for axis in range(3) if axis != best_hidden_axis]
        return (best_hidden_axis, visible_axes[0], visible_axes[1])

    def _sync_roi_interaction_mode(self) -> None:
        if self.labels_layer is None:
            return

        self.labels_layer.editable = True
        self.labels_layer.visible = True
        self.viewer.layers.selection.active = self.labels_layer
        if self.viewer.dims.ndisplay == 2:
            self._set_labels_mode(self.preferred_2d_mode)
        else:
            self._set_labels_mode("pan_zoom")

    def load_record(self, index: int) -> None:
        if not self.records:
            self._clear_loaded_record_state("No input images found.")
            return

        self._record_load_request_id += 1
        self._set_record_loading_state(False)
        target_index = min(max(index, 0), len(self.records) - 1)
        if self._prefetched_index == target_index and self._prefetched_record is not None:
            self._apply_loaded_record(target_index, self._prefetched_record)
            return

        record = self.records[target_index]
        try:
            loaded_record = prepare_record_for_display(record, self.output_root, self.rater_name)
        except Exception as exc:
            self._show_error(f"Failed to load {record.image_path.name}: {exc}")
            return
        self._apply_loaded_record(target_index, loaded_record)

    def _load_existing_mask(self) -> bool:
        """Load the current rater's saved ROI (and tumor ROI) for the current image.

        Returns True if a saved ROI was found and loaded.
        """
        if self.labels_layer is None or self.current_record is None:
            return False
        mask_path = existing_mask_path_for_record(
            self.output_root,
            self.current_record,
            self.rater_name,
        )
        if not mask_path.exists():
            self._set_status("Loaded image.")
            return False
        try:
            mask = load_existing_roi_mask(mask_path)
            mask = reorient_spatial_array(mask, self.current_ornt_source_to_display)
            if self.current_data is not None and mask.shape != self.current_data.shape[:3]:
                raise ValueError(
                    f"Existing ROI shape {mask.shape} does not match image shape {self.current_data.shape[:3]}."
                )
            mask = merge_existing_tumor_mask(
                np.asarray(mask, dtype=np.uint8),
                tumor_mask_path_for_record(self.output_root, self.current_record, self.rater_name),
                self.current_ornt_source_to_display,
            )
        except Exception as exc:
            self._show_error(f"Failed to load existing ROI: {exc}")
            return False
        self.labels_layer.data = np.asarray(mask, dtype=np.uint8)
        self.steady_state_end_index = load_steady_state_index_from_mask_path(mask_path)
        if self.current_data is not None and self.steady_state_end_index is not None:
            self.steady_state_end_index = int(
                np.clip(self.steady_state_end_index, 0, self.current_data.shape[-1] - 1)
            )
        self._refresh_curve()
        self._set_status("Loaded existing ROI for this rater.")
        return True

    def _refresh_curve(self) -> None:
        if self.current_data is None or self.labels_layer is None:
            self._clear_curve_canvases()
            self.roi_summary_label.setText("0 voxels")
            return

        label_data = np.asarray(self.labels_layer.data)
        mask = np.asarray(label_data > 0)
        voxel_count = int(mask.sum())
        self.roi_summary_label.setText(f"{voxel_count} voxels")
        if voxel_count == 0:
            self.current_curve = None
            self._clear_curve_canvases()
            return

        selected_label_values = tuple(sorted(self.final_aif_labels))
        selected_mask = np.asarray(np.isin(label_data, selected_label_values), dtype=bool)
        if np.any(selected_mask):
            roi_matrix = self.current_data[selected_mask]
            self.current_curve = roi_matrix.mean(axis=0)
        else:
            self.current_curve = None

        label_curves: dict[int, np.ndarray] = {}
        label_curve_colors: dict[int, tuple[float, float, float, float]] = {}
        label_curve_labels: dict[int, str] = {}
        for label_value in sorted(int(value) for value in np.unique(label_data) if value in AIF_LABEL_VALUES):
            label_mask = label_data == label_value
            if not np.any(label_mask):
                continue
            label_curves[label_value] = self.current_data[label_mask].mean(axis=0)
            label_quality = float(quality_ultimate(label_curves[label_value]))
            selected_suffix = " [selected]" if label_value in self.final_aif_labels else ""
            label_curve_labels[label_value] = (
                f"{DEFAULT_LABEL_NAME} {label_value}{selected_suffix} (AIFitness {label_quality:.1f})"
            )
            label_color = self.labels_layer.get_color(label_value)
            if label_color is not None:
                label_curve_colors[label_value] = tuple(float(channel) for channel in label_color)
        if not label_curves:
            self.current_curve = None
        self.curve_canvas.update_curve(
            label_curves,
            label_curve_colors,
            label_curve_labels,
            steady_state_end_index=self.steady_state_end_index,
            empty_message=(
                "Paint AIF labels 1-5 to preview curves. "
                f"Tumor label {TUMOR_LABEL_VALUE} is excluded from graphing."
            ),
        )
        first_point_curves = normalize_curves_to_point(label_curves, 0)
        second_point_curves = normalize_curves_to_point(label_curves, 1)
        self.first_normalized_curve_canvas.update_curve(
            first_point_curves,
            label_curve_colors,
            label_curve_labels,
            steady_state_end_index=self.steady_state_end_index,
            empty_message="Normalization to the first point is unavailable for the current labels.",
        )
        self.second_normalized_curve_canvas.update_curve(
            second_point_curves,
            label_curve_colors,
            label_curve_labels,
            steady_state_end_index=self.steady_state_end_index,
            empty_message="Normalization to the second point is unavailable for the current labels.",
        )

    def clear_roi(self) -> None:
        if self.labels_layer is None:
            return
        self.labels_layer.data = np.zeros_like(self.labels_layer.data, dtype=np.uint8)
        self._set_status("Cleared ROI.")
        self._refresh_curve()

    def load_previous(self) -> None:
        if self.current_index <= 0:
            self._set_status("Already at the first image.")
            return
        self.load_record(self.current_index - 1)

    def load_next(self) -> None:
        if self.current_index >= len(self.records) - 1:
            self._set_status("Reached the last image.")
            return
        self.load_record(self.current_index + 1)

    def _on_queue_number_edited(self) -> None:
        if not self.records:
            self._set_status("No input images found.")
            return

        requested_queue_number = int(self.queue_spinbox.value())
        target_index = int(np.clip(requested_queue_number - 1, 0, len(self.records) - 1))
        if target_index == self.current_index:
            self._set_status(f"Already at image {requested_queue_number}.")
            return
        self.load_record(target_index)

    def flag_current_and_advance(self) -> None:
        if self.current_record is None:
            return

        reason, accepted = QInputDialog.getItem(
            self,
            "Flag image",
            "Reason for flagging:",
            list(FLAG_REASON_OPTIONS),
            0,
            False,
        )
        if not accepted or not reason:
            return

        try:
            append_flagged_record(self.output_root, self.current_record, self.rater_name, reason)
        except Exception as exc:
            self._show_error(f"Failed to record image flag: {exc}")
            return

        flagged_name = self.current_record.image_path.name
        self.records.pop(self.current_index)
        if not self.records:
            self._clear_loaded_record_state(
                f"Flagged {flagged_name} as '{reason}'. No remaining images in the queue."
            )
            return

        next_index = min(self.current_index, len(self.records) - 1)
        self.load_record(next_index)
        self._set_status(f"Flagged {flagged_name} as '{reason}' and skipped it.")

    def save_current_and_advance(self) -> None:
        if self.current_record is None or self.current_image is None or self.labels_layer is None:
            return

        label_data = np.asarray(self.labels_layer.data, dtype=np.uint8)
        available_aif_labels = tuple(
            sorted(int(value) for value in np.unique(label_data) if int(value) in AIF_LABEL_VALUES)
        )
        if not available_aif_labels:
            self._show_error("Draw at least one voxel in an AIF label (1-5) before saving.")
            return

        selected_label_values = self._prompt_final_aif_labels_for_save(available_aif_labels)
        if selected_label_values is None:
            self._set_status("Save cancelled.")
            return

        display_mask = np.asarray(np.isin(label_data, selected_label_values), dtype=np.uint8)
        display_tumor_mask = np.asarray(label_data == TUMOR_LABEL_VALUE, dtype=np.uint8)
        mask = reorient_spatial_array(display_mask, self.current_ornt_display_to_source)
        tumor_mask = reorient_spatial_array(display_tumor_mask, self.current_ornt_display_to_source)
        voxel_count = int(mask.sum())
        if voxel_count == 0:
            selected_label_text = ", ".join(str(value) for value in selected_label_values)
            self._show_error(
                f"Draw at least one voxel in the selected AIF labels ({selected_label_text}) before saving."
            )
            return

        # Compute the curve from the exact labels being saved. self.current_curve reflects the
        # selection from before the dialog (possibly from the previous image), so it can be stale.
        curve = self.current_data[display_mask.astype(bool)].mean(axis=0) if self.current_data is not None else None
        if curve is None or not np.all(np.isfinite(curve)):
            self._show_error("Could not compute the AIF curve for this ROI.")
            return
        self.current_curve = curve

        mask_path = self.mask_path_for(self.current_record)
        tumor_mask_path = self.tumor_mask_path_for(self.current_record)
        tsv_path = self.timeseries_path_for(self.current_record)
        json_path = self.metadata_path_for(self.current_record)
        save_request = SaveRequest(
            record_stem=self.current_record.stem,
            image_path=str(self.current_record.image_path),
            rater_name=self.rater_name,
            image_shape=tuple(self.current_image.shape),
            mask=np.asarray(mask, dtype=np.uint8).copy(),
            affine=np.asarray(self.current_image.affine, dtype=float).copy(),
            header=self.current_image.header.copy(),
            curve=np.asarray(curve, dtype=np.float32).copy(),
            mask_path=mask_path,
            tumor_mask=np.asarray(tumor_mask, dtype=np.uint8).copy(),
            tumor_mask_path=tumor_mask_path,
            selected_aif_labels=selected_label_values,
            tsv_path=tsv_path,
            json_path=json_path,
            steady_state_end_index=self.steady_state_end_index,
            write_sidecars=self.write_sidecars,
        )
        self._queue_background_save(save_request)

        if self.current_index < len(self.records) - 1:
            next_index = self.current_index + 1
            if self._prefetched_index == next_index and self._prefetched_record is not None:
                self._apply_loaded_record(next_index, self._prefetched_record)
                self._set_status(
                    f"Queued background save for {save_request.record_stem}. "
                    f"Showing next image immediately. Pending saves: {self.pending_save_count}."
                )
            else:
                self._request_background_record_load(
                    next_index,
                    f"Queued background save for {save_request.record_stem}. Loading next image... "
                    f"Pending saves: {self.pending_save_count}.",
                )
        else:
            self._set_status(
                f"Queued final ROI save in background. Pending saves: {self.pending_save_count}."
            )

    def _queue_background_save(self, request: SaveRequest) -> None:
        task = SaveTask(request)
        task.signals.finished.connect(self._on_background_save_finished)
        task.signals.failed.connect(self._on_background_save_failed)
        self.pending_save_count += 1
        self.save_thread_pool.start(task)

    def _on_background_save_finished(self, record_stem: str) -> None:
        self.pending_save_count = max(self.pending_save_count - 1, 0)
        if self.pending_save_count == 0 and not self._record_load_in_progress:
            self._set_status("Background ROI saves complete.")

    def _on_background_save_failed(self, record_stem: str, error_message: str) -> None:
        self.pending_save_count = max(self.pending_save_count - 1, 0)
        self._show_error(f"Background save failed for {record_stem}: {error_message}")

    def closeEvent(self, event) -> None:
        if self.pending_save_count > 0:
            self._set_status("Waiting for background ROI saves to finish...")
            self.save_thread_pool.waitForDone()
        super().closeEvent(event)

    def mask_path_for(self, record: ImageRecord) -> Path:
        return output_directory_for(self.output_root, record) / f"{output_stem_for(record, self.rater_name)}_mask.nii.gz"

    def tumor_mask_path_for(self, record: ImageRecord) -> Path:
        return tumor_mask_path_for_record(self.output_root, record, self.rater_name)

    def timeseries_path_for(self, record: ImageRecord) -> Path:
        return output_directory_for(self.output_root, record) / f"{output_stem_for(record, self.rater_name)}_mask.tsv"

    def metadata_path_for(self, record: ImageRecord) -> Path:
        return output_directory_for(self.output_root, record) / f"{output_stem_for(record, self.rater_name)}_mask.json"

    def _show_error(self, message: str) -> None:
        self._set_status(message)
        QMessageBox.critical(self, "AIFArtist", message)


def ask_for_rater_name(initial_value: str | None = None) -> str:
    dialog = QDialog()
    dialog.setWindowTitle("AIFArtist")
    dialog.setModal(True)

    layout = QVBoxLayout(dialog)
    prompt_label = QLabel("Enter the rater name or initials used in output files:")
    prompt_label.setWordWrap(True)
    layout.addWidget(prompt_label)

    rater_edit = QLineEdit(initial_value or "")
    layout.addWidget(rater_edit)

    button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    button_box.accepted.connect(dialog.accept)
    button_box.rejected.connect(dialog.reject)
    layout.addWidget(button_box)

    rater_edit.selectAll()
    rater_edit.setFocus()

    if dialog.exec() != QDialog.Accepted:
        raise SystemExit(1)
    return rater_edit.text().strip()


def run_artist(
    records: Sequence[ImageRecord],
    output_root: Path,
    rater_name: str,
    start_index: int,
    include_completed: bool,
    write_sidecars: bool,
) -> None:
    ensure_qt_opengl_context()
    viewer = napari.Viewer(title="AIFArtist")
    widget = AIFArtistWidget(
        viewer=viewer,
        records=records,
        output_root=output_root,
        rater_name=rater_name,
        start_index=start_index,
        include_completed=include_completed,
        write_sidecars=write_sidecars,
    )
    dock_widget = viewer.window.add_dock_widget(
        widget,
        area="right",
        name="AIF Session",
        menu=viewer.window.window_menu,
    )
    dock_widget.setMinimumWidth(0)
    root_widget = viewer.window._qt_window.centralWidget()
    if isinstance(root_widget, QSplitter):
        root_widget.setChildrenCollapsible(True)
        for index in range(root_widget.count()):
            child = root_widget.widget(index)
            if child is not None:
                child.setMinimumWidth(0)
        root_widget.setCollapsible(0, True)
        root_widget.setCollapsible(1, False)
        root_widget.setStretchFactor(0, 3)
        root_widget.setStretchFactor(1, 2)
        root_widget.setSizes([880, 560])
    QTimer.singleShot(0, lambda: widget.load_record(widget.current_index))
    napari.run()
    # The dock widget's closeEvent isn't guaranteed to fire when the napari window closes,
    # so make sure queued background saves finish before the process exits.
    widget.save_thread_pool.waitForDone()


