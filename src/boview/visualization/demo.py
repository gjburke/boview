"""Minimal color and shape demo using Qt signals and PyQtGraph."""

import sys

import pyqtgraph as pg
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

SHAPES = {"Circle": "o", "Square": "s", "Triangle": "t"}


class ShapeDemo(QWidget):
    """Displays the selected color and shape when Submit is clicked."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Color and shape demo")

        self.color_selector = QComboBox()
        self.color_selector.addItems(["red", "green", "blue"])

        self.shape_selector = QComboBox()
        self.shape_selector.addItems(SHAPES)

        self.submit_button = QPushButton("Submit")

        self.canvas = pg.GraphicsLayoutWidget()
        self.view = self.canvas.addViewBox()
        self.view.setRange(xRange=(-1, 1), yRange=(-1, 1))

        self.shape_item = pg.ScatterPlotItem(size=100)
        self.view.addItem(self.shape_item)

        layout = QVBoxLayout(self)
        layout.addWidget(self.color_selector)
        layout.addWidget(self.shape_selector)
        layout.addWidget(self.submit_button)
        layout.addWidget(self.canvas)

        self.submit_button.clicked.connect(self.refresh_view)

    def refresh_view(self):
        """Reads the selectors and updates the existing drawing item."""
        color = self.color_selector.currentText()
        shape = self.shape_selector.currentText()

        self.shape_item.setData(
            x=[0],
            y=[0],
            symbol=SHAPES[shape],
            brush=pg.mkBrush(color),
            pen=None,
        )


def main():
    """Opens the demo and starts the Qt event loop."""
    app = QApplication(sys.argv)
    viewer = ShapeDemo()
    viewer.resize(400, 400)
    viewer.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
