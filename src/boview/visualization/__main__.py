"""Launch the visualization with python -m boview.visualization."""

import sys

from PySide6.QtWidgets import QApplication

from .window import ViewerWindow


def main():
    """Opens the viewer and starts the Qt event loop."""
    app = QApplication(sys.argv)
    viewer = ViewerWindow()
    viewer.resize(1000, 650)
    viewer.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
