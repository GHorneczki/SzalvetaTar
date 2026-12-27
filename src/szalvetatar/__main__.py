from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from szalvetatar.config import APP_NAME, ORGANIZATION_NAME
from szalvetatar.gui.main_window import MainWindow


def main() -> int:
    app = QApplication(sys.argv)

    app.setApplicationName(APP_NAME)
    app.setOrganizationName(ORGANIZATION_NAME)

    window = MainWindow()
    window.show()

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
