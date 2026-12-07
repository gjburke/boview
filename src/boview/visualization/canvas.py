"""Drawing area for the visualization."""

import pyqtgraph as pg


class Canvas(pg.GraphicsLayoutWidget):
    """Draws a shape using the supplied color and symbol."""

    def __init__(self):
        super().__init__()
        self.view = self.addViewBox()
        self.view.setRange(xRange=(-1, 1), yRange=(-1, 1))

        self.shape_item = pg.ScatterPlotItem(size=100)
        self.view.addItem(self.shape_item)

    def display_shape(self, color: str, symbol: str):
        """Updates the existing shape item."""
        self.shape_item.setData(
            x=[0],
            y=[0],
            symbol=symbol,
            brush=pg.mkBrush(color),
            pen=None,
        )
