"""Image display controls and rendering for inspection stages"""

import pyqtgraph as pg
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from ..pipeline.frame import PipelineFrame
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
        """Displays a saved stage using the current base and overlay selections

        Fits the image for a new inspection and preserves zoom between stages.
        Overlay selections update preview text only until rendering is implemented.

        Args:
            result: saved inspection frames and timings
            stage: reached stage to display

        Raises:
            KeyError: the selected stage was not reached
        """
        new_inspection = result is not self.result

        self.result = result
        self.stage = stage
        self.refresh_display_options()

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
            toggle.toggled.connect(self.refresh_display)
            self.overlay_toggles[key] = toggle
            controls.addWidget(toggle)

        controls.addStretch()
        layout.addLayout(controls)

        self.display_summary = QLabel()
        self.display_summary.setWordWrap(True)
        self.display_summary.setToolTip(
            "Base image choices are applied. Overlay choices are preview only."
        )
        self.base_selector.currentTextChanged.connect(self.refresh_display)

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

        self.refresh_display()

    def refresh_display(self, *_):
        """Reads selected options, updates the summary, and redraws the saved frame"""
        base = self.base_selector.currentData()
        overlays = tuple(
            key
            for key, toggle in self.overlay_toggles.items()
            if toggle.isEnabled() and toggle.isChecked()
        )
        overlay_names = ", ".join(OVERLAY_LABELS[key] for key in overlays)
        self.display_summary.setText(
            f"Base image: {self.base_selector.currentText()} · "
            f"Overlays: {overlay_names or 'None'} (overlays preview)"
        )

        if self.result is not None:
            self.display_image(self.result.frames[self.stage], base, overlays)

    def display_image(
        self,
        frame: PipelineFrame,
        base: str,
        overlays: tuple[str, ...] = (),
    ):
        """Draws a stage's base image using the supplied display options

        Depth and height use grayscale from zero to the frame's maximum value.
        Overlay identifiers are accepted for future rendering and currently have
        no effect on the image. Saved arrays and the current zoom are unchanged.

        Args:
            frame: saved snapshot for the selected stage
            base: color, depth, or height; depth uses height_frame at start
            overlays: selected overlay identifiers, currently preview only

        Raises:
            KeyError: the base image identifier is unknown
        """
        image = {
            "color": frame.color_frame,
            "depth": frame.height_frame,
            "height": frame.height_frame,
        }[base]
        levels = (0, 255) if base == "color" else (0, max(float(image.max()), 1.0))
        self.image_item.setImage(image, autoLevels=False, levels=levels)
