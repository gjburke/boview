"""Controls, layout, and interactions for the visualization."""

import cv2
import numpy as np
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..pipeline.setup import load_color_frame, load_depth_frame
from .canvas import Canvas
from .data import InspectionResult, get_statistics, inspect_frame
from .statistics import StatisticsPanel

STAGE_OPTIONS = {
    "start": {"bases": ("color", "depth"), "overlays": ()},
    "preprocess": {"bases": ("color", "height"), "overlays": ()},
    "segment": {
        "bases": ("color", "height"),
        "overlays": ("color_mask", "height_mask"),
    },
    "filter": {
        "bases": ("color", "height"),
        "overlays": ("color_mask", "height_mask"),
    },
    "postprocess": {
        "bases": ("color", "height"),
        "overlays": ("refined_mask",),
    },
    "keypoint": {
        "bases": ("color", "height"),
        "overlays": ("refined_mask", "keypoints"),
    },
    "align": {
        "bases": ("color", "height"),
        "overlays": ("refined_mask", "keypoints"),
    },
    "model": {
        "bases": ("color", "height"),
        "overlays": ("refined_mask", "keypoints"),
    },
}
# At start, depth is stored in height_frame. From postprocess onward,
# refined_mask refers to height_mask. Rendering will also need to check
# that the requested arrays exist in the selected snapshot.

OVERLAY_LABELS = {
    "color_mask": "Color mask",
    "height_mask": "Height mask",
    "refined_mask": "Refined mask",
    "keypoints": "Keypoints",
}


class ViewerWindow(QWidget):
    """Displays inspection stages and statistics for a color/depth pair."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("BoViEW frame inspection")
        self.selection: dict | None = None
        self.result: InspectionResult | None = None
        self.color_frame: np.ndarray | None = None
        self.depth_frame: np.ndarray | None = None

        self.color_path = QLineEdit()
        self.depth_path = QLineEdit()
        self.camera_height = QLineEdit()
        self.camera_height.setPlaceholderText("Required, mm")
        self.actual_weight = QLineEdit()
        self.actual_weight.setPlaceholderText("Optional")
        self.min_iou = QLineEdit()
        self.min_iou.setPlaceholderText("0.85")
        self.max_percentage_zero = QLineEdit()
        self.max_percentage_zero.setPlaceholderText("2.0")

        self.stage_selector = QComboBox()
        self.stage_selector.addItems(STAGE_OPTIONS)

        self.submit_button = QPushButton("Submit")
        self.canvas = Canvas()
        self.statistics = StatisticsPanel()

        layout = QVBoxLayout(self)
        self.build_input_section(layout)

        navigation = QHBoxLayout()
        navigation.addWidget(QLabel("Stage"))
        navigation.addWidget(self.stage_selector, 1)
        navigation.addWidget(self.submit_button)
        layout.addLayout(navigation)

        content = QHBoxLayout()
        image_column = QVBoxLayout()
        self.build_display_section(image_column)
        image_column.addWidget(self.canvas, 1)
        image_column.addWidget(self.display_summary)
        content.addLayout(image_column, 3)
        content.addWidget(self.statistics, 2)
        layout.addLayout(content, 1)

        self.submit_button.clicked.connect(self.submit)
        self.stage_selector.currentTextChanged.connect(self.refresh_display_options)
        self.stage_selector.currentTextChanged.connect(self.refresh_view)
        self.refresh_display_options()

    def build_display_section(self, layout: QVBoxLayout):
        """Adds a compact display toolbar directly above the canvas."""
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Base"))
        self.base_selector = QComboBox()
        controls.addWidget(self.base_selector)

        self.overlay_toggles = {}
        for key, label in OVERLAY_LABELS.items():
            toggle = QCheckBox(label)
            toggle.toggled.connect(self.update_display_summary)
            self.overlay_toggles[key] = toggle
            controls.addWidget(toggle)

        controls.addStretch()
        layout.addLayout(controls)
        self.display_summary = QLabel()
        self.display_summary.setWordWrap(True)
        self.display_summary.setToolTip(
            "Preview only: base and overlay choices are not applied yet."
        )
        self.base_selector.currentTextChanged.connect(self.update_display_summary)

    def refresh_display_options(self, *_):
        """Offers the mapped choices without changing canvas rendering."""
        options = STAGE_OPTIONS[self.stage_selector.currentText()]
        previous_base = self.base_selector.currentData()
        self.base_selector.blockSignals(True)
        self.base_selector.clear()
        for base in options["bases"]:
            self.base_selector.addItem(base.title(), base)
        index = self.base_selector.findData(previous_base)
        self.base_selector.setCurrentIndex(max(index, 0))
        self.base_selector.blockSignals(False)
        for key, toggle in self.overlay_toggles.items():
            toggle.setEnabled(key in options["overlays"])
            toggle.setVisible(key in options["overlays"])
        self.update_display_summary()

    def update_display_summary(self, *_):
        """Reports the current choices while rendering is still a placeholder."""
        overlays = [
            toggle.text()
            for toggle in self.overlay_toggles.values()
            if toggle.isEnabled() and toggle.isChecked()
        ]
        self.display_summary.setText(
            f"Base image: {self.base_selector.currentText()} · "
            f"Overlays: {', '.join(overlays) or 'None'} (preview)"
        )

    def build_input_section(self, layout: QVBoxLayout):
        """Adds file selectors and numeric configuration fields above the canvas."""
        files = QFormLayout()
        for name, field in (
            ("Color frame", self.color_path),
            ("Depth frame", self.depth_path),
        ):
            button = QPushButton("Browse")
            button.clicked.connect(
                lambda checked=False, target=field: self.select_image(target)
            )
            row = QHBoxLayout()
            row.addWidget(field)
            row.addWidget(button)
            files.addRow(name, row)
        layout.addLayout(files)

        parameters = QHBoxLayout()
        for name, field in (
            ("Camera height (mm)", self.camera_height),
            ("Actual weight (optional)", self.actual_weight),
            ("Minimum IoU (optional)", self.min_iou),
            ("Maximum zero % (optional)", self.max_percentage_zero),
        ):
            group = QVBoxLayout()
            group.addWidget(QLabel(name))
            group.addWidget(field)
            parameters.addLayout(group)
        layout.addLayout(parameters)

    def select_image(self, field: QLineEdit):
        """Puts the selected image path in the corresponding input field."""
        path, _ = QFileDialog.getOpenFileName(self, "Select frame")
        if path:
            field.setText(path)

    def get_configuration(self) -> dict:
        """Reads and validates inputs, applying defaults to blank thresholds."""
        color_path = self.color_path.text().strip()
        depth_path = self.depth_path.text().strip()
        if not color_path or not depth_path:
            raise ValueError("Select both a color frame and a depth frame.")

        try:
            camera_height = float(self.camera_height.text())
            actual_weight = (
                float(self.actual_weight.text())
                if self.actual_weight.text().strip()
                else None
            )
            min_iou = float(self.min_iou.text().strip() or "0.85")
            max_percentage_zero = float(
                self.max_percentage_zero.text().strip() or "2.0"
            )
        except ValueError as exc:
            raise ValueError(
                "Enter a camera height and valid numeric settings."
            ) from exc

        if not np.isfinite(camera_height) or not 0 < camera_height <= 65535:
            raise ValueError(
                "Camera height must be greater than 0 and at most 65535 mm."
            )
        if actual_weight is not None and (
            not np.isfinite(actual_weight) or actual_weight < 0
        ):
            raise ValueError("Actual weight must be finite and nonnegative.")
        if not 0 <= min_iou <= 1 or not 0 <= max_percentage_zero <= 100:
            raise ValueError(
                "Minimum IoU must be 0–1 and maximum zero % must be 0–100."
            )

        return {
            "color_frame": color_path,
            "depth_frame": depth_path,
            "camera_height": camera_height,
            "actual_weight": actual_weight,
            "min_iou": min_iou,
            "max_percentage_zero": max_percentage_zero,
        }

    def submit(self):
        """Loads inputs, runs inspection, and saves the reached stages for display."""
        try:
            configuration = self.get_configuration()
            color = load_color_frame(configuration["color_frame"])
            depth = load_depth_frame(configuration["depth_frame"])
            if depth is None:
                raise ValueError("The depth frame could not be loaded.")
            if depth.shape != color.shape[:2]:
                raise ValueError(
                    "Color and depth frames must have matching dimensions."
                )
            result = inspect_frame(
                color_frame=color,
                depth_frame=depth,
                camera_height=configuration["camera_height"],
                min_iou=configuration["min_iou"],
                max_percentage_zero=configuration["max_percentage_zero"],
            )
        except (ValueError, OSError, cv2.error) as exc:
            QMessageBox.warning(self, "Unable to inspect frames", str(exc))
            return

        self.selection = configuration
        self.color_frame = color
        self.depth_frame = depth
        self.result = result
        self.stage_selector.blockSignals(True)
        self.stage_selector.clear()
        self.stage_selector.addItems(result.frames)
        self.stage_selector.setCurrentIndex(self.stage_selector.count() - 1)
        self.stage_selector.blockSignals(False)
        self.refresh_display_options()
        self.refresh_view()
        self.canvas.view.autoRange()

    def refresh_view(self, *_):
        """Shows the selected stage's color frame and statistics."""
        if self.result is None:
            return
        frame = self.result.frames[self.stage_selector.currentText()]
        self.canvas.display_image(frame.color_frame)
        self.statistics.display(
            get_statistics(
                self.result,
                self.stage_selector.currentText(),
                actual_weight=self.selection["actual_weight"],
            )
        )
