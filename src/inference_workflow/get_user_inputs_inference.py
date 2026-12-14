# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Michael Holm
# Developed at Purdue University

import sys
import os
from PyQt5 import QtWidgets, QtGui, QtCore
from utils import ensure_app, make_label_with_tooltip
from image_folder_preview import ImageFolderPreviewMixin


class InputDialogInference(ImageFolderPreviewMixin, QtWidgets.QDialog):
    """Dialog that collects all parameters needed before the inference workflow begins."""

    check_folder_memory = True

    def __init__(self):
        super().__init__()
        font = QtGui.QFont()
        font.setPointSize(14)
        self.setFont(font)
        self.setWindowFlags(QtCore.Qt.Window | QtCore.Qt.WindowStaysOnTopHint)
        self.setWindowTitle("Input Parameters")
        self.close_flag = False

        self.image_path_edit = QtWidgets.QLineEdit()
        self.browse_image_button = QtWidgets.QPushButton("Browse Folder of Images...")

        self.output_path_edit = QtWidgets.QLineEdit()
        self.browse_output_button = QtWidgets.QPushButton("Browse Output Folder...")

        self.model_path_edit = QtWidgets.QLineEdit()
        self.browse_model_button = QtWidgets.QPushButton("Select trained YOLO Model...")

        model_label = make_label_with_tooltip(
            "Trained YOLO Model:",
            "Select the trained YOLO model to use for object detection. This should be a model that you trained previously using the training workflow. This should be a .pt file.",
        )

        self.confidence_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.confidence_slider.setRange(0, 100)
        self.confidence_slider.setValue(50)
        self.confidence_slider.setSingleStep(1)

        self.confidence_spinbox = QtWidgets.QDoubleSpinBox()
        self.confidence_spinbox.setRange(0.0, 1.0)
        self.confidence_spinbox.setSingleStep(0.01)
        self.confidence_spinbox.setDecimals(2)
        self.confidence_spinbox.setValue(0.5)

        self.confidence_slider.valueChanged.connect(
            lambda val: self.confidence_spinbox.setValue(val / 100)
        )
        self.confidence_spinbox.valueChanged.connect(
            # round, not int: int(0.29 * 100) truncates to 28, which feeds back
            # into the spin box and silently changes the value the user typed.
            lambda val: self.confidence_slider.setValue(round(val * 100))
        )

        self.confidence_spinbox.editingFinished.connect(
            lambda: self.confidence_spinbox.setValue(
                min(max(self.confidence_spinbox.value(), 0.0), 1.0)
            )
        )

        conf_container = QtWidgets.QWidget()
        outer_layout = QtWidgets.QVBoxLayout(conf_container)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(4)

        conf_label = make_label_with_tooltip(
            "Confidence Threshold:",
            "Set the confidence threshold for objects to be detected by the YOLO model. "
            "Higher values mean the model must be more certain before it labels an object.",
        )

        bottom_row = QtWidgets.QHBoxLayout()
        bottom_row.setSpacing(4)

        bottom_row.addWidget(self.confidence_slider)
        bottom_row.addWidget(self.confidence_spinbox)

        outer_layout.addWidget(conf_label)
        outer_layout.addLayout(bottom_row)

        self.confidence_container = conf_container

        self.run_button = QtWidgets.QPushButton("Run")
        self.run_button.setStyleSheet("""
            QPushButton {
                background-color: #0078d7;
                color: white;
                border-radius: 6px;
                padding: 8px 16px;
                font-size: 14pt;
            }
            QPushButton:hover { background-color: #005a9e; }
            QPushButton:pressed { background-color: #004578; }
            QPushButton:disabled { background-color: #cccccc; color: #666666; }
        """)

        self.status_label = QtWidgets.QLabel()
        palette = self.status_label.palette()
        palette.setColor(QtGui.QPalette.WindowText, QtGui.QColor("red"))
        self.status_label.setPalette(palette)
        self.status_label.setWordWrap(True)
        font = self.status_label.font()
        font.setPointSize(16)
        self.status_label.setFont(font)
        self.status_label.show()

        preview_widget = self.build_image_preview(self.image_path_edit)

        image_path_label = make_label_with_tooltip(
            "Image Folder:",
            "Select a folder containing the images to run the trained model on.",
        )
        output_path_label = make_label_with_tooltip(
            "Output Folder:",
            "Select a folder where any generated outputs will be saved.",
        )

        controls_layout = QtWidgets.QVBoxLayout()
        controls_layout.addWidget(image_path_label)
        controls_layout.addWidget(self.image_path_edit)
        controls_layout.addWidget(self.browse_image_button)
        controls_layout.addSpacing(10)
        controls_layout.addWidget(output_path_label)
        controls_layout.addWidget(self.output_path_edit)
        controls_layout.addWidget(self.browse_output_button)
        controls_layout.addSpacing(10)
        controls_layout.addWidget(model_label)
        controls_layout.addWidget(self.model_path_edit)
        controls_layout.addWidget(self.browse_model_button)
        controls_layout.addSpacing(10)
        controls_layout.addWidget(self.confidence_container)
        controls_layout.addSpacing(20)
        controls_layout.addWidget(self.run_button)
        controls_layout.addSpacing(10)
        controls_layout.addWidget(self.status_label)
        controls_layout.addStretch()

        controls_widget = QtWidgets.QWidget()
        controls_widget.setLayout(controls_layout)
        controls_widget.setMinimumWidth(600)

        main_layout = QtWidgets.QHBoxLayout()
        main_layout.addWidget(controls_widget)
        main_layout.addWidget(preview_widget, stretch=1)
        self.setLayout(main_layout)

        self.browse_image_button.clicked.connect(self.browse_image)
        self.browse_model_button.clicked.connect(self.browse_model)
        self.browse_output_button.clicked.connect(self.browse_output)
        self.run_button.clicked.connect(self.on_run_clicked)
        self.image_path_edit.textChanged.connect(self.sync_image_folder)
        self.image_path_edit.textChanged.connect(self.update_run_button_state)
        self.output_path_edit.textChanged.connect(self.update_run_button_state)
        self.model_path_edit.textChanged.connect(self.update_run_button_state)

        self.run_button.setEnabled(False)
        self.update_run_button_state()

        self.showMaximized()
        self.setWindowFlags(self.windowFlags() & ~QtCore.Qt.WindowStaysOnTopHint)
        self.show()

    def browse_model(self):
        """Open a file dialog for the YOLO model and show/hide confidence controls accordingly."""
        file_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select YOLO Model",
            "",
            "Model Files (*.pt);;All Files (*)",
        )
        if file_path:
            self.model_path_edit.setText(file_path)

        if self.model_path_edit.text().strip():
            self.confidence_container.setVisible(True)
        else:
            self.confidence_container.setVisible(False)

    def browse_image(self):
        """Open a folder dialog, load valid image files, and display the first one in the preview."""
        self.browse_image_folder()

    def browse_output(self):
        """Open a folder dialog and set the output path field."""
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select Output Folder"
        )
        if folder:
            self.output_path_edit.setText(folder)

    def update_run_button_state(self):
        """Validate all inputs and enable the Run button only when everything is valid."""
        image_path = self.image_path_edit.text().strip()
        output_path = self.output_path_edit.text().strip()
        YOLO_model = self.model_path_edit.text().strip()

        errors = []
        if not image_path:
            errors.append("Please select an image folder.")
        elif not os.path.isdir(image_path):
            errors.append("Selected path must be a folder.")
        elif not self.image_files:
            errors.append("No valid image files found in selected image folder.")

        if not output_path:
            errors.append("Please select an output folder.")

        if not os.path.isfile(YOLO_model) or not YOLO_model.lower().endswith(".pt"):
            errors.append("YOLO model path is invalid.")

        if errors:
            self.run_button.setEnabled(False)
            self.status_label.setText("\n".join(errors))
            self.status_label.show()
        else:
            self.run_button.setEnabled(True)
            self.status_label.hide()

    def on_run_clicked(self):
        """Mark the dialog as accepted and close it."""
        self.close_flag = True
        self.accept()

    def closeEvent(self, event):
        """Exit the program if the user closed with X; accept normally after Run."""
        if getattr(self, "close_flag", False):
            event.accept()
        else:
            print("Window closed, exiting program.")
            QtWidgets.QApplication.quit()
            sys.exit(0)

    def keyPressEvent(self, event: QtGui.QKeyEvent):
        """Escape immediately exits the program."""
        if event.key() == QtCore.Qt.Key_Escape:
            sys.exit(0)
        else:
            super().keyPressEvent(event)

    def get_values(self):
        """Return a dict of all user-selected parameters for the inference workflow."""
        return {
            "image_paths": self.image_files,
            "output_folder": self.output_path_edit.text().strip(),
            "YOLO_model": self.model_path_edit.text().strip() or None,
            "YOLO_confidence": (
                self.confidence_spinbox.value()
                if self.model_path_edit.text().strip()
                else None
            ),
        }


def get_user_inference_inputs():
    """Show the inference input dialog and return the values dict, or None if the user cancelled."""
    ensure_app()

    dialog = InputDialogInference()
    result = None
    if dialog.exec_() == QtWidgets.QDialog.Accepted:
        result = dialog.get_values()

    return result
