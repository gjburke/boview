"""Controls, layout, and interactions for the visualization."""

from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .canvas import Canvas
from .data import COLORS, SHAPES
from .statistics import StatisticsPanel


class ViewerWindow(QWidget):
    """Coordinates selections, the drawing canvas, and submitted statistics."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Color and shape demo")
        self.selection: dict[str, str] | None = None

        self.color_selector = QComboBox()
        self.color_selector.addItems(COLORS)

        self.shape_selector = QComboBox()
        self.shape_selector.addItems(SHAPES)

        self.submit_button = QPushButton("Submit")
        self.canvas = Canvas()
        self.statistics = StatisticsPanel()

        controls = QHBoxLayout()
        controls.addWidget(self.color_selector)
        controls.addWidget(self.shape_selector)
        controls.addWidget(self.submit_button)

        content = QHBoxLayout()
        content.addWidget(self.canvas, 1)
        content.addWidget(self.statistics)

        layout = QVBoxLayout(self)
        layout.addLayout(controls)
        layout.addLayout(content, 1)

        self.submit_button.clicked.connect(self.submit)

    def submit(self):
        """Saves the selections and updates both display sections."""
        self.selection = {
            "color": self.color_selector.currentText(),
            "shape": self.shape_selector.currentText(),
        }

        self.canvas.display_shape(
            color=self.selection["color"],
            symbol=SHAPES[self.selection["shape"]],
        )
        self.statistics.display(self.selection)
