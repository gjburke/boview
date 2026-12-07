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
# refined_mask refers to height_mask. Display choices also depend on which
# arrays exist in the selected snapshot.

OVERLAY_LABELS = {
    "color_mask": "Color mask",
    "height_mask": "Height mask",
    "refined_mask": "Refined mask",
    "keypoints": "Keypoints",
}

MASK_COLORS = {
    "color_mask": (0, 188, 212, 90),
    "height_mask": (233, 30, 233, 90),
    "overlap": (255, 235, 59, 90),
    "refined_mask": (76, 175, 80, 90),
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

        self.mask_item = pg.ImageItem(axisOrder="row-major")
        self.mask_item.setZValue(1)
        self.view.addItem(self.mask_item, ignoreBounds=True)
        self.mask_item.hide()

        self.keypoint_item = pg.ScatterPlotItem(
            pxMode=True,
            pen=pg.mkPen("black", width=1.5),
            hoverable=True,
            tip=lambda x, y, data: (
                f"Hip keypoint {data}" if data in (10, 14) else f"Keypoint {data}"
            ),
        )
        self.keypoint_item.setZValue(2)
        self.view.addItem(self.keypoint_item, ignoreBounds=True)
        self.keypoint_item.hide()

        layout.addWidget(self.graphics, 1)
        self.refresh_display_options()

    def display(self, result: InspectionResult, stage: str):
        """Displays a saved stage using the current base and overlay selections

        Fits the image for a new inspection and preserves zoom between stages.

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

        self.base_selector.currentTextChanged.connect(self.refresh_display)
        self.overlay_toggles["color_mask"].setToolTip(
            "Cyan; yellow where both selected segmentation masks overlap"
        )
        self.overlay_toggles["height_mask"].setToolTip(
            "Magenta; yellow where both selected segmentation masks overlap"
        )
        self.overlay_toggles["refined_mask"].setToolTip("Green cleaned silhouette")
        self.overlay_toggles["keypoints"].setToolTip(
            "White points; orange hips (10 and 14). Hover to see the point index."
        )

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

        frame = self.result.frames[self.stage] if self.result is not None else None
        for key, toggle in self.overlay_toggles.items():
            attribute = "height_mask" if key == "refined_mask" else key
            available = key in options["overlays"] and (
                frame is not None and getattr(frame, attribute) is not None
            )
            toggle.setEnabled(available)
            toggle.setVisible(available)

        self.refresh_display()

    def refresh_display(self, *_):
        """Reads selected options and redraws the saved frame"""
        base = self.base_selector.currentData()
        overlays = tuple(
            key
            for key, toggle in self.overlay_toggles.items()
            if toggle.isEnabled() and toggle.isChecked()
        )
        if self.result is not None:
            self.display_image(self.result.frames[self.stage], base, overlays)

    def display_image(
        self,
        frame: PipelineFrame,
        base: str,
        overlays: tuple[str, ...] = (),
    ):
        """Draws a stage's base image, masks, and keypoints

        Depth and height use grayscale from zero to the frame's maximum value.
        Saved arrays and the current zoom are unchanged. Unselected or missing
        overlays are cleared on each redraw.

        Args:
            frame: saved snapshot for the selected stage
            base: color, depth, or height; depth uses height_frame at start
            overlays: selected mask and keypoint overlay identifiers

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
        self.display_masks(frame, overlays)
        self.display_keypoints(frame, overlays)

    def display_masks(self, frame: PipelineFrame, overlays: tuple[str, ...]):
        """Draws translucent masks with an explicit color for segmentation overlap

        Args:
            frame: saved snapshot containing boolean masks
            overlays: selected overlay identifiers
        """
        masks = {
            "color_mask": frame.color_mask,
            "height_mask": frame.height_mask,
            "refined_mask": frame.height_mask,
        }
        selected = {
            key: mask
            for key, mask in masks.items()
            if key in overlays and mask is not None
        }
        if not selected:
            self.mask_item.clear()
            self.mask_item.hide()
            return

        rgba = np.zeros((*frame.color_frame.shape[:2], 4), dtype=np.uint8)
        for key, mask in selected.items():
            rgba[mask] = MASK_COLORS[key]

        if "color_mask" in selected and "height_mask" in selected:
            overlap = selected["color_mask"] & selected["height_mask"]
            rgba[overlap] = MASK_COLORS["overlap"]

        self.mask_item.setImage(rgba, autoLevels=False, levels=(0, 255))
        self.mask_item.show()

    def display_keypoints(self, frame: PipelineFrame, overlays: tuple[str, ...]):
        """Draws indexed keypoints above masks and highlights hip points 10 and 14

        Missing points at (0, 0) and nonfinite coordinates are omitted. Marker
        sizes remain fixed on screen while zooming.

        Args:
            frame: saved snapshot with Kx2 or Kx3 keypoint coordinates
            overlays: selected overlay identifiers
        """
        self.keypoint_item.clear()
        self.keypoint_item.hide()
        self.view.setToolTip("")
        if "keypoints" not in overlays or frame.keypoints is None:
            return

        points = frame.keypoints[:, :2]
        valid = np.isfinite(points).all(axis=1) & np.any(points != 0, axis=1)
        spots = [
            {
                "pos": point,
                "data": int(index),
                "size": 11 if index in (10, 14) else 8,
                "brush": pg.mkBrush("#ff9800" if index in (10, 14) else "white"),
            }
            for index, point in enumerate(points)
            if valid[index]
        ]
        if spots:
            self.keypoint_item.setData(spots=spots)
            self.keypoint_item.show()
