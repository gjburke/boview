"""Image display controls and rendering for inspection stages"""

import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from .data import InspectionResult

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


class Canvas(QWidget):
    """Displays saved inspection stages with base and overlay selection controls"""

    def __init__(self):
        super().__init__()
        self.result: InspectionResult | None = None
        self.stage = "start"

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.build_display_section(layout)

        self.graphics = pg.GraphicsLayoutWidget()
        self.view = self.graphics.addViewBox()
        self.view.setAspectLocked(True)
        self.view.invertY(True)
        self.image_item = pg.ImageItem(axisOrder="row-major")
        self.view.addItem(self.image_item)

        layout.addWidget(self.graphics, 1)
        layout.addWidget(self.display_summary)
        self.refresh_display_options()

    def display(self, result: InspectionResult, stage: str):
        """Displays a saved stage's color frame and updates its selection controls

        Fits the image for a new inspection and preserves zoom between stages.
        Base and overlay selections update preview text only.

        Args:
            result: saved inspection frames and timings
            stage: reached stage to display

        Raises:
            KeyError: the selected stage was not reached
        """
        frame = result.frames[stage]
        new_inspection = result is not self.result

        self.result = result
        self.stage = stage
        self.refresh_display_options()
        self.display_image(frame.color_frame)

        if new_inspection:
            self.view.autoRange()

    def build_display_section(self, layout: QVBoxLayout):
        """Adds base and overlay selectors above the drawing area

        Args:
            layout: canvas layout to receive the toolbar
        """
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
        """Updates stage choices while preserving supported selections"""
        options = STAGE_OPTIONS[self.stage]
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
        """Shows base and enabled overlay selections in the preview text"""
        overlays = [
            toggle.text()
            for toggle in self.overlay_toggles.values()
            if toggle.isEnabled() and toggle.isChecked()
        ]
        self.display_summary.setText(
            f"Base image: {self.base_selector.currentText()} · "
            f"Overlays: {', '.join(overlays) or 'None'} (preview)"
        )

    def display_image(self, image: np.ndarray):
        """Updates the displayed RGB image without changing zoom

        Args:
            image: HxWx3 uint8 RGB image from the selected stage
        """
        self.image_item.setImage(image, autoLevels=False, levels=(0, 255))
