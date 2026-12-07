"""Controls, layout, and interactions for the visualization"""

import numpy as np
from PySide6.QtCore import QThread, Slot
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QButtonGroup,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..pipeline.setup import load_color_frame, load_depth_frame
from .canvas import Canvas
from .data import InspectionResult, inspect_frame
from .statistics import StatisticsPanel


class InspectionWorker(QThread):
    """Loads images and runs inspection without blocking the window"""

    def __init__(self, configuration: dict, parent: QWidget):
        super().__init__(parent)
        self.configuration = configuration
        self.color_frame: np.ndarray | None = None
        self.depth_frame: np.ndarray | None = None
        self.result: InspectionResult | None = None
        self.error: str | None = None

    def run(self):
        """Loads the submitted images and captures inspection results or errors"""
        try:
            self.color_frame = load_color_frame(self.configuration["color_frame"])
            self.depth_frame = load_depth_frame(self.configuration["depth_frame"])
            if self.depth_frame is None:
                raise ValueError("The depth frame could not be loaded.")
            if self.depth_frame.shape != self.color_frame.shape[:2]:
                raise ValueError(
                    "Color and depth frames must have matching dimensions."
                )

            self.result = inspect_frame(
                color_frame=self.color_frame,
                depth_frame=self.depth_frame,
                camera_height=self.configuration["camera_height"],
                min_iou=self.configuration["min_iou"],
                max_percentage_zero=self.configuration["max_percentage_zero"],
            )
        except Exception as exc:
            self.error = str(exc)


class ViewerWindow(QWidget):
    """Loads frame pairs and coordinates stage selection across both displays"""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("BoViEW frame inspection")
        self.selection: dict | None = None
        self.result: InspectionResult | None = None
        self.color_frame: np.ndarray | None = None
        self.depth_frame: np.ndarray | None = None
        self.worker: InspectionWorker | None = None
        self._close_when_finished = False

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

        self.stage_group = QButtonGroup(self)
        self.stage_group.setExclusive(True)
        self.stage_buttons: dict[str, QPushButton] = {}
        self.stage_bar = QWidget()
        self.stage_bar.setEnabled(False)
        self.stage_layout = QHBoxLayout(self.stage_bar)
        self.stage_layout.setContentsMargins(0, 0, 0, 0)
        self.stage_layout.setSpacing(2)
        self.stage_bar.setStyleSheet(
            "QPushButton { padding: 4px 6px; border: 1px solid palette(mid);"
            " border-radius: 4px; background-color: palette(button); }"
            "QPushButton:hover { background-color: palette(midlight); }"
            "QPushButton:checked { background-color: #2563eb; color: white;"
            " border-color: #2563eb; }"
        )

        self.submit_button = QPushButton("Submit")
        self.submit_button.setStyleSheet(
            "QPushButton { background-color: #238636; color: white;"
            " border: 1px solid #1b6b2f; border-radius: 4px;"
            " padding: 4px 16px; font-weight: bold; }"
            "QPushButton:hover { background-color: #2ea043; }"
            "QPushButton:pressed { background-color: #196c2e; }"
        )
        self.loading_indicator = QProgressBar()
        self.loading_indicator.setRange(0, 0)
        self.loading_indicator.setTextVisible(False)
        self.loading_indicator.setFixedWidth(80)
        self.loading_indicator.hide()
        self.canvas = Canvas()
        self.statistics = StatisticsPanel()

        layout = QVBoxLayout(self)
        self.input_section = QWidget()
        input_layout = QVBoxLayout(self.input_section)
        input_layout.setContentsMargins(0, 0, 0, 0)
        self.build_input_section(input_layout)
        layout.addWidget(self.input_section)

        navigation = QHBoxLayout()
        navigation.addWidget(QLabel("Stage"))
        navigation.addWidget(self.stage_bar, 1)
        navigation.addSpacing(12)
        navigation.addWidget(self.loading_indicator)
        navigation.addWidget(self.submit_button)
        layout.addLayout(navigation)

        content = QHBoxLayout()
        content.addWidget(self.canvas, 3)
        content.addWidget(self.statistics, 2)
        layout.addLayout(content, 1)

        self.submit_button.clicked.connect(self.submit)
        self.stage_group.buttonClicked.connect(self.refresh_view)

    def build_input_section(self, layout: QVBoxLayout):
        """Adds file selectors and numeric settings above the displays

        Args:
            layout: window layout to receive the input controls
        """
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
        """Opens a file picker and fills the corresponding image path

        Args:
            field: input field to receive the selected path
        """
        path, _ = QFileDialog.getOpenFileName(self, "Select frame")
        if path:
            field.setText(path)

    def get_configuration(self) -> dict:
        """Reads input paths and settings, applying defaults to blank thresholds

        Returns:
            configuration: image paths, camera height, optional actual weight,
                and filtering thresholds

        Raises:
            ValueError: an image path is missing or a numeric setting is invalid
        """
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
        """Validates settings and starts inspection with a visible busy indicator

        Prevents duplicate submissions while the worker loads images and models.
        Previous results remain available until inspection succeeds.
        """
        if self.worker is not None:
            return

        try:
            configuration = self.get_configuration()
        except ValueError as exc:
            QMessageBox.warning(self, "Unable to inspect frames", str(exc))
            return

        self.submit_button.setEnabled(False)
        self.submit_button.setText("Processing...")
        self.input_section.setEnabled(False)
        self.loading_indicator.show()

        self.worker = InspectionWorker(configuration, self)
        self.worker.finished.connect(self.finish_inspection)
        self.worker.start()

    @Slot()
    def finish_inspection(self):
        """Restores controls and applies worker results on the UI thread

        Shows a warning on failure while retaining the previous inspection.
        Completes a pending window close after the worker has finished.
        """
        worker = self.worker
        self.worker = None
        worker.deleteLater()

        self.loading_indicator.hide()
        self.submit_button.setText("Submit")
        self.submit_button.setEnabled(True)
        self.input_section.setEnabled(True)

        if self._close_when_finished:
            self.close()
            return
        if worker.error is not None:
            QMessageBox.warning(self, "Unable to inspect frames", worker.error)
            return

        self.selection = worker.configuration
        self.color_frame = worker.color_frame
        self.depth_frame = worker.depth_frame
        self.result = worker.result
        self.update_stage_buttons()
        self.refresh_view()

    def closeEvent(self, event: QCloseEvent):
        """Waits for active processing before allowing the window to close

        Args:
            event: Qt close event for the window
        """
        if self.worker is not None:
            self._close_when_finished = True
            event.ignore()
            return
        super().closeEvent(event)

    def update_stage_buttons(self):
        """Creates mutually exclusive buttons for the reached inspection stages

        Selects the final reached stage after each successful submission.
        """
        for button in self.stage_buttons.values():
            self.stage_group.removeButton(button)
            self.stage_layout.removeWidget(button)
            button.hide()
            button.deleteLater()
        self.stage_buttons.clear()

        for stage in self.result.frames:
            button = QPushButton(stage.title())
            button.setCheckable(True)
            button.setProperty("stage", stage)
            self.stage_group.addButton(button)
            self.stage_layout.addWidget(button, 1)
            self.stage_buttons[stage] = button

        self.stage_buttons[next(reversed(self.stage_buttons))].setChecked(True)
        self.stage_bar.setEnabled(True)

    def refresh_view(self, *_):
        """Passes the current inspection and selected stage to both displays"""
        if self.result is None:
            return

        stage = self.stage_group.checkedButton().property("stage")
        self.canvas.display(self.result, stage)
        self.statistics.display(
            self.result,
            stage,
            actual_weight=self.selection["actual_weight"],
        )
