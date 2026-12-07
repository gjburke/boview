"""Drawing area for the visualization."""

import numpy as np
import pyqtgraph as pg


class Canvas(pg.GraphicsLayoutWidget):
    """Displays a supplied RGB frame."""

    def __init__(self):
        super().__init__()
        self.view = self.addViewBox()
        self.view.setAspectLocked(True)
        self.view.invertY(True)

        self.image_item = pg.ImageItem(axisOrder="row-major")
        self.view.addItem(self.image_item)

    def display_image(self, image: np.ndarray):
        """Updates the image using HxWx3 uint8 RGB values."""
        self.image_item.setImage(image, autoLevels=False, levels=(0, 255))
