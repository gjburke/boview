"""Text display for submitted statistics."""

from pprint import pformat

from PySide6.QtWidgets import QPlainTextEdit


class StatisticsPanel(QPlainTextEdit):
    """Displays the supplied dictionary as plain text."""

    def __init__(self):
        super().__init__()
        self.setReadOnly(True)

    def display(self, values: dict):
        """Replaces the text with the supplied values."""
        self.setPlainText(pformat(values, sort_dicts=False))
