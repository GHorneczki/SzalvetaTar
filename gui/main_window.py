from __future__ import annotations

from pathlib import Path

import cv2

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from camera.camera_service import (
    CameraError,
    CameraService,
)


class MainWindow(QMainWindow):
    # Preview mód
    PREVIEW_WIDTH = 1800
    PREVIEW_HEIGHT = 1200
    PREVIEW_FPS = 30

    # Fotó mód
    PHOTO_WIDTH = 3264
    PHOTO_HEIGHT = 2448

    # kb. 30 FPS
    PREVIEW_INTERVAL_MS = 33

    def __init__(self) -> None:
        super().__init__()

        self.setWindowTitle(
            "SzalvétaTár - Kamera teszt"
        )

        self.resize(1300, 900)

        self.camera = CameraService()

        self.capture_directory = (
            Path(__file__).resolve().parent.parent
            / "captures"
        )

        self.timer = QTimer(self)
        self.timer.setInterval(
            self.PREVIEW_INTERVAL_MS
        )
        self.timer.timeout.connect(
            self.update_preview
        )

        self.create_widgets()
        self.create_layout()
        self.create_connections()

        self.statusBar().showMessage(
            "Kamera nincs elindítva."
        )

    def create_widgets(self) -> None:
        self.preview_label = QLabel(
            "Nincs kamera kép"
        )

        self.preview_label.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        self.preview_label.setMinimumSize(
            900,
            600,
        )

        self.preview_label.setStyleSheet(
            """
            QLabel {
                background-color: #202020;
                color: #dddddd;
                border: 1px solid #555555;
                font-size: 20px;
            }
            """
        )

        self.camera_label = QLabel(
            "Kamera index:"
        )

        self.camera_selector = QSpinBox()

        self.camera_selector.setRange(
            0,
            20,
        )

        # A teszt alapján ez a megfelelő kamera.
        self.camera_selector.setValue(1)

        self.camera_selector.setFixedWidth(80)

        self.start_button = QPushButton(
            "Kamera indítása"
        )

        self.stop_button = QPushButton(
            "Kamera leállítása"
        )

        self.capture_button = QPushButton(
            "8 MP fénykép készítése"
        )

        self.capture_button.setMinimumHeight(45)

        self.stop_button.setEnabled(False)
        self.capture_button.setEnabled(False)

        self.resolution_label = QLabel(
            "Preview: -"
        )

        self.photo_resolution_label = QLabel(
            "Fotó: "
            f"{self.PHOTO_WIDTH} × "
            f"{self.PHOTO_HEIGHT}"
        )

        self.fps_label = QLabel(
            "FPS: -"
        )

    def create_layout(self) -> None:
        controls_layout = QHBoxLayout()

        controls_layout.addWidget(
            self.camera_label
        )

        controls_layout.addWidget(
            self.camera_selector
        )

        controls_layout.addSpacing(20)

        controls_layout.addWidget(
            self.start_button
        )

        controls_layout.addWidget(
            self.stop_button
        )

        controls_layout.addStretch()

        controls_layout.addWidget(
            self.resolution_label
        )

        controls_layout.addSpacing(20)

        controls_layout.addWidget(
            self.photo_resolution_label
        )

        controls_layout.addSpacing(20)

        controls_layout.addWidget(
            self.fps_label
        )

        capture_layout = QHBoxLayout()

        capture_layout.addStretch()

        capture_layout.addWidget(
            self.capture_button
        )

        capture_layout.addStretch()

        main_layout = QVBoxLayout()

        main_layout.addLayout(
            controls_layout
        )

        main_layout.addSpacing(10)

        main_layout.addWidget(
            self.preview_label,
            stretch=1,
        )

        main_layout.addSpacing(10)

        main_layout.addLayout(
            capture_layout
        )

        container = QWidget()
        container.setLayout(main_layout)

        self.setCentralWidget(container)

        self.setStatusBar(
            QStatusBar(self)
        )

    def create_connections(self) -> None:
        self.start_button.clicked.connect(
            self.start_camera
        )

        self.stop_button.clicked.connect(
            self.stop_camera
        )

        self.capture_button.clicked.connect(
            self.capture_image
        )

    def start_camera(self) -> None:
        camera_index = (
            self.camera_selector.value()
        )

        try:
            self.camera.open(
                camera_index=camera_index,
                width=self.PREVIEW_WIDTH,
                height=self.PREVIEW_HEIGHT,
                fps=self.PREVIEW_FPS,
            )

        except CameraError as exc:
            QMessageBox.critical(
                self,
                "Kamera hiba",
                str(exc),
            )
            return

        width, height = (
            self.camera.get_resolution()
        )

        fps = self.camera.get_fps()

        self.resolution_label.setText(
            f"Preview: {width} × {height}"
        )

        if fps > 0:
            self.fps_label.setText(
                f"FPS: {fps:.1f}"
            )
        else:
            self.fps_label.setText(
                "FPS: ismeretlen"
            )

        self.camera_selector.setEnabled(
            False
        )

        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.capture_button.setEnabled(True)

        self.timer.start()

        self.statusBar().showMessage(
            f"Kamera {camera_index} működik."
        )

    def stop_camera(self) -> None:
        self.timer.stop()

        self.camera.close()

        self.preview_label.clear()

        self.preview_label.setText(
            "Nincs kamera kép"
        )

        self.resolution_label.setText(
            "Preview: -"
        )

        self.fps_label.setText(
            "FPS: -"
        )

        self.camera_selector.setEnabled(
            True
        )

        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.capture_button.setEnabled(False)

        self.statusBar().showMessage(
            "Kamera leállítva."
        )

    def update_preview(self) -> None:
        frame = self.camera.read_frame()

        if frame is None:
            self.statusBar().showMessage(
                "Nem sikerült képkockát "
                "olvasni a kamerából."
            )
            return

        self.display_frame(frame)

    def display_frame(self, frame) -> None:
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB,
        )

        height, width, channels = (
            rgb_frame.shape
        )

        bytes_per_line = (
            channels * width
        )

        image = QImage(
            rgb_frame.data,
            width,
            height,
            bytes_per_line,
            QImage.Format.Format_RGB888,
        ).copy()

        pixmap = QPixmap.fromImage(
            image
        )

        scaled_pixmap = pixmap.scaled(
            self.preview_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )

        self.preview_label.setPixmap(
            scaled_pixmap
        )

    def capture_image(self) -> None:
        if not self.camera.is_open:
            return

        # Preview időzítő leállítása, hogy ne
        # próbáljon közben frame-et olvasni.
        self.timer.stop()

        self.capture_button.setEnabled(
            False
        )

        self.start_button.setEnabled(
            False
        )

        self.stop_button.setEnabled(
            False
        )

        self.statusBar().showMessage(
            "Nagy felbontású kép készítése..."
        )

        # A státuszsor frissüljön a
        # blokkoló kameraművelet előtt.
        from PySide6.QtWidgets import QApplication

        QApplication.processEvents()

        photo = None
        output_path = None
        photo_width = 0
        photo_height = 0

        try:
            photo = (
                self.camera.capture_high_resolution(
                    width=self.PHOTO_WIDTH,
                    height=self.PHOTO_HEIGHT,
                    stabilization_frames=8,
                )
            )

            photo_height, photo_width = (
                photo.shape[:2]
            )

            output_path = (
                self.camera.save_image(
                    photo,
                    self.capture_directory,
                    jpeg_quality=95,
                )
            )

        except CameraError as exc:
            QMessageBox.critical(
                self,
                "Fényképezési hiba",
                str(exc),
            )

        finally:
            self.restore_preview_mode()

        if (
            output_path is not None
            and photo is not None
        ):
            self.statusBar().showMessage(
                "Kép elmentve: "
                f"{output_path.name} "
                f"({photo_width} × "
                f"{photo_height})",
                8000,
            )

            QMessageBox.information(
                self,
                "Fénykép elkészült",
                "A nagyfelbontású kép "
                "sikeresen elkészült.\n\n"
                f"Felbontás: "
                f"{photo_width} × "
                f"{photo_height}\n\n"
                f"Fájl:\n{output_path}",
            )

    def restore_preview_mode(self) -> None:
        """
        Fotózás után visszaállítjuk
        az 1280 × 720 preview módot.
        """

        try:
            actual_width, actual_height = (
                self.camera.set_resolution(
                    self.PREVIEW_WIDTH,
                    self.PREVIEW_HEIGHT,
                )
            )

            # Pár frame-et eldobunk a
            # felbontásváltás után.
            self.camera.flush_frames(
                count=4,
                delay=0.03,
            )

            self.resolution_label.setText(
                f"Preview: "
                f"{actual_width} × "
                f"{actual_height}"
            )

        except CameraError as exc:
            QMessageBox.critical(
                self,
                "Preview hiba",
                "Nem sikerült visszaállítani "
                "a preview módot.\n\n"
                f"{exc}",
            )

            self.camera.close()

            self.camera_selector.setEnabled(
                True
            )

            self.start_button.setEnabled(
                True
            )

            self.stop_button.setEnabled(
                False
            )

            self.capture_button.setEnabled(
                False
            )

            return

        self.capture_button.setEnabled(
            True
        )

        self.stop_button.setEnabled(
            True
        )

        self.timer.start()

    def closeEvent(self, event) -> None:
        self.timer.stop()
        self.camera.close()

        event.accept()