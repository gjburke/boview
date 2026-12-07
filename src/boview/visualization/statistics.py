"""Grouped statistics for the selected inspection stage"""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFormLayout,
    QGroupBox,
    QLabel,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .data import InspectionResult, get_statistics


class StatisticsPanel(QScrollArea):
    """Displays stage diagnostics, timings, predictions, and optional features"""

    def __init__(self):
        super().__init__()
        self.setWidgetResizable(True)
        content = QWidget()
        self.setWidget(content)
        layout = QVBoxLayout(content)
        layout.setSpacing(12)
        self.setStyleSheet(
            "QGroupBox { font-weight: bold; margin-top: 8px; }"
            "QGroupBox::title { subcontrol-origin: margin; left: 8px; }"
        )

        # Rows define the data key, display label, numeric format, and units.
        groups = {
            "Stage": (
                ("stage", "Stage", "", ""),
                ("status", "Status", "", ""),
                ("rejection_reason", "Reason", "", ""),
                ("camera_height", "Camera height", ".0f", "mm"),
            ),
            "Timing": (
                ("stage_time_s", "Stage duration", ".1f", "ms"),
                ("elapsed_time_s", "Elapsed processing", ".1f", "ms"),
            ),
            "Quality": (
                ("mask_iou", "Mask IoU", ".3f", ""),
                ("percentage_zero", "Missing height", ".2f", "%"),
            ),
            "Prediction": (
                ("predicted_weight", "Predicted weight", ".1f", "kg"),
                ("actual_weight", "Actual weight", ".1f", "kg"),
            ),
            "Error": (
                ("error", "Signed error", "+.1f", "kg"),
                ("abs_error", "Absolute error", ".1f", "kg"),
                ("rel_error", "Relative error", ".2f", "%"),
            ),
        }
        self.groups = []
        self.value_labels = {}
        for title, rows in groups.items():
            group = QGroupBox(title)
            form = QFormLayout(group)
            form.setRowWrapPolicy(QFormLayout.WrapLongRows)
            for key, label, _, _ in rows:
                value = QLabel()
                value.setWordWrap(True)
                value.setTextFormat(Qt.PlainText)
                value.setTextInteractionFlags(Qt.TextSelectableByMouse)
                form.addRow(label, value)
                self.value_labels[key] = value
            self.groups.append((group, form, rows))
            layout.addWidget(group)

        self.features_toggle = QToolButton()
        self.features_toggle.setText("Features")
        self.features_toggle.setCheckable(True)
        self.features_toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.features_toggle.setArrowType(Qt.RightArrow)
        self.features_content = QWidget()
        self.features_form = QFormLayout(self.features_content)
        self.features_content.hide()
        self.features_toggle.toggled.connect(self.toggle_features)
        layout.addWidget(self.features_toggle)
        layout.addWidget(self.features_content)
        layout.addStretch()
        self._display_values({})

    def toggle_features(self, expanded: bool):
        """Expands or collapses the feature values

        Args:
            expanded: whether to show the feature rows
        """
        self.features_content.setVisible(expanded)
        self.features_toggle.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)

    def display(
        self,
        result: InspectionResult,
        stage: str,
        actual_weight: float | None = None,
    ):
        """Prepares and displays statistics for a saved inspection stage

        Args:
            result: saved inspection frames and timings
            stage: reached stage to display
            actual_weight: optional finite, nonnegative ground truth weight

        Raises:
            KeyError: the selected stage was not reached
            ValueError: actual_weight is negative or nonfinite
        """
        self._display_values(get_statistics(result, stage, actual_weight))

    def _display_values(self, values: dict):
        """Formats available values and hides empty rows and groups

        Args:
            values: statistics prepared by get_statistics, or an empty dictionary
                to clear the panel
        """
        for group, form, rows in self.groups:
            available = False
            for index, (key, _, spec, unit) in enumerate(rows):
                value = values.get(key)
                form.setRowVisible(index, value is not None)
                if value is None:
                    continue

                available = True
                label = self.value_labels[key]
                if key in ("stage_time_s", "elapsed_time_s"):
                    value *= 1000
                elif key == "rel_error":
                    value *= 100

                text = format(value, spec) if spec else str(value).replace("_", " ")
                label.setText(f"{text} {unit}".rstrip())
                if key == "status":
                    color = {
                        "accepted": "#22863a",
                        "rejected": "#c62828",
                        "pending": "#986800",
                    }.get(value, "inherit")
                    label.setStyleSheet(f"color: {color}; font-weight: bold;")
            group.setVisible(available)

        while self.features_form.rowCount():
            self.features_form.removeRow(0)
        features = values.get("features") or {}
        for name, value in features.items():
            label = QLabel(f"{value:,.3f}")
            label.setTextInteractionFlags(Qt.TextSelectableByMouse)
            self.features_form.addRow(name, label)
        self.features_toggle.setVisible(bool(features))
        self.features_content.setVisible(
            bool(features) and self.features_toggle.isChecked()
        )
