"""Text display for submitted statistics."""

from PySide6.QtWidgets import QLabel


class StatisticsPanel(QLabel):
    """Displays the supplied dictionary as plain text."""

    def display(self, values: dict[str, str]):
        """Replaces the text with the supplied values."""
        self.setText(str(values))
