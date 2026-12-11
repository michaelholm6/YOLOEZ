# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Michael Holm
# Developed at Purdue University

import sys
import os
from PyQt5 import QtWidgets, QtGui, QtCore
from utils import (
    ensure_app,
    load_model_task,
    make_label_with_tooltip,
    unsupported_task_message,
)
from image_folder_preview import ImageFolderPreviewMixin
from labelling_workflow.bootstrap_runner import annotation_mode_for_task


class InputDialogLabelling(ImageFolderPreviewMixin, QtWidgets.QDialog):
    """Dialog that collects all parameters needed before the labeling workflow begins."""

    check_folder_memory = True

    def __init__(self):
        super().__init__()
        font = QtGui.QFont()
        font.setPointSize(14)
        self.setFont(font)
        self.setWindowFlags(QtCore.Qt.Window | QtCore.Qt.WindowStaysOnTopHint)
        self.setWindowTitle("Input Parameters")
        self._model_type_cache = {}

        self.image_path_edit = QtWidgets.QLineEdit()
        self.browse_image_button = QtWidgets.QPushButton("Browse Folder of Images...")

        self.output_path_edit = QtWidgets.QLineEdit()
        self.browse_output_button = QtWidgets.QPushButton("Browse Output Folder...")

        self.model_path_edit = QtWidgets.QLineEdit()
        self.browse_model_button = QtWidgets.QPushButton(
            "Select Bootstrapping Model..."
        )

        model_label = make_label_with_tooltip(
            "Bootstrapping Model:",
            "Optional: Select a pre-trained bootstrapping model to use. This will automatically generate initial annotations for your images. \
You will have a chance to edit these annotations later. This should be a .pt file, and can be a model you have previously trained using this tool. \
The idea here is that you can incrementally improve your model by labelling some images, training a model, and then using that model to bootstrap annotations on more images.",
        )

        self.confidence_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.confidence_slider.setRange(0, 100)
        self.confidence_slider.setValue(50)  # default 0.5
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
            "Higher values mean the model must be more certain before it labels an object. "
            "If you're bootstrapping, it's recommended to set a relatively low threshold to get more initial annotations, and then you can remove false positives during the editing step. "
            "A good value to start with is around 0.2 to 0.4, but you can experiment with this based on the quality of the bootstrapping annotations you get.",
        )

        bottom_row = QtWidgets.QHBoxLayout()
        bottom_row.setSpacing(4)

        bottom_row.addWidget(self.confidence_slider)
        bottom_row.addWidget(self.confidence_spinbox)

        outer_layout.addWidget(conf_label)
        outer_layout.addLayout(bottom_row)

        conf_container.setVisible(False)
        self.confidence_container = conf_container

        mode_label = make_label_with_tooltip(
            "Annotation Mode:",
            "Choose how you want to annotate images: Bounding Boxes or Segmentation Masks. Segmentation masks are many-sided polygons that can better fit irregular shapes, while bounding boxes are simple rectangles.",
        )
        mode_label.setToolTip(
            "Choose how you want to annotate images: Bounding Boxes or Segmentation Masks."
        )

        self.bbox_radio = QtWidgets.QRadioButton("Bounding Boxes")
        self.segmentation_radio = QtWidgets.QRadioButton("Segmentation")

        self.mode_group = QtWidgets.QButtonGroup(self)
        self.mode_group.addButton(self.bbox_radio)
        self.mode_group.addButton(self.segmentation_radio)

        mode_layout = QtWidgets.QHBoxLayout()
        mode_layout.addWidget(self.bbox_radio)
        mode_layout.addWidget(self.segmentation_radio)
        mode_layout.addStretch()
        mode_container = QtWidgets.QWidget()
        mode_container.setLayout(mode_layout)
        self.close_flag = False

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
            "Select a folder containing input images to label for future training.",
        )
        output_path_label = make_label_with_tooltip(
            "Output Folder:",
            "Select a folder where any generated outputs will be saved.",
        )

        self.save_yolo_checkbox = QtWidgets.QCheckBox()
        yolo_container = QtWidgets.QWidget()
        yolo_layout = QtWidgets.QHBoxLayout(yolo_container)
        yolo_layout.setContentsMargins(0, 0, 0, 0)
        yolo_layout.setSpacing(4)
        yolo_layout.addWidget(self.save_yolo_checkbox)
        yolo_label = QtWidgets.QLabel("Save YOLO Training Sample")
        yolo_layout.addWidget(yolo_label)
        yolo_icon = QtWidgets.QLabel()
        icon_pix = self.style().standardIcon(QtWidgets.QStyle.SP_MessageBoxQuestion)
        yolo_icon.setPixmap(icon_pix.pixmap(20, 20))
        yolo_icon.setToolTip(
            "Check to save a YOLO training sample for future model training based on your annotations."
        )
        yolo_layout.addWidget(yolo_icon)
        yolo_layout.addStretch()

        self.save_unlabeled_checkbox = QtWidgets.QCheckBox()
        unlabeled_container = QtWidgets.QWidget()
        unlabeled_layout = QtWidgets.QHBoxLayout(unlabeled_container)
        unlabeled_layout.setContentsMargins(0, 0, 0, 0)
        unlabeled_layout.setSpacing(4)
        unlabeled_layout.addWidget(self.save_unlabeled_checkbox)
        unlabeled_label = QtWidgets.QLabel("Save Unlabeled Images")
        unlabeled_layout.addWidget(unlabeled_label)
        unlabeled_icon = QtWidgets.QLabel()
        icon_pix = self.style().standardIcon(QtWidgets.QStyle.SP_MessageBoxQuestion)
        unlabeled_icon.setPixmap(icon_pix.pixmap(20, 20))
        unlabeled_icon.setToolTip(
            "Check to save images that do not contain any labeled objects to the YOLO training sample. This is off by default, because\
 the default behavior is to assume that unlabeled images are unlabeled because you ran out of time trying to label everything. However, it is important to train\
 your model with images that do not contain objects of interest, so you may want to enable this option."
        )
        unlabeled_layout.addWidget(unlabeled_icon)
        unlabeled_layout.addStretch()

        controls_layout = QtWidgets.QVBoxLayout()
        controls_layout.addWidget(image_path_label)
        controls_layout.addWidget(self.image_path_edit)
        controls_layout.addWidget(self.browse_image_button)
        controls_layout.addSpacing(10)
        controls_layout.addWidget(mode_label)
        controls_layout.addWidget(mode_container)
        controls_layout.addSpacing(10)
        controls_layout.addWidget(yolo_container)
        controls_layout.addSpacing(10)
        controls_layout.addWidget(unlabeled_container)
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
        self.bbox_radio.toggled.connect(self.update_run_button_state)
        self.segmentation_radio.toggled.connect(self.update_run_button_state)
        self.model_path_edit.textChanged.connect(self.update_run_button_state)

        self.run_button.setEnabled(False)
        self.update_run_button_state()

        self.showMaximized()
        self.setWindowFlags(self.windowFlags() & ~QtCore.Qt.WindowStaysOnTopHint)
        self.show()

    def browse_model(self):
        """Open a file dialog to select an optional bootstrapping model."""
        file_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Bootstrapping Model",
            "",
            "PyTorch Model Files (*.pt);;All Files (*)",
        )
        if file_path:
            self.model_path_edit.setText(file_path)

    def on_run_clicked(self):
        """Mark the dialog as accepted and close it."""
        self.close_flag = True
        self.accept()

    def browse_image(self):
        """Open a folder dialog, load valid image files, and display the first one in the preview."""
        self.browse_image_folder()

    def closeEvent(self, event):
        """Exit the program if the user closed with X; accept normally after Run."""
        if getattr(self, "close_flag", False):
            event.accept()
        else:
            print("Window closed, exiting program.")
            QtWidgets.QApplication.quit()
            sys.exit(0)

    def browse_output(self):
        """Open a folder dialog and set the output path field."""
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select Output Folder"
        )
        if folder:
            self.output_path_edit.setText(folder)

    def get_yolo_model_task(self, model_path):
        """Load the model at model_path and return its Ultralytics task name, or None on failure.

        Results are cached per (path, mtime): this runs on every keystroke in the
        model path field, and loading the weights each time freezes the dialog.
        """
        try:
            stamp = (model_path, os.path.getmtime(model_path))
        except OSError:
            return None

        if stamp in self._model_type_cache:
            return self._model_type_cache[stamp]

        try:
            task = load_model_task(model_path)
        except Exception:
            task = None

        self._model_type_cache[stamp] = task
        return task

    def update_run_button_state(self):
        """Validate all inputs, enable Run only when everything is valid, and show the confidence controls only when a bootstrapping model is set."""
        image_path = self.image_path_edit.text().strip()
        output_path = self.output_path_edit.text().strip()
        mode_selected = (
            self.bbox_radio.isChecked() or self.segmentation_radio.isChecked()
        )
        bootstrapping_model = self.model_path_edit.text().strip()
        self.confidence_container.setVisible(bool(bootstrapping_model))

        errors = []
        if not image_path:
            errors.append("Please select an image folder.")
        elif not os.path.isdir(image_path):
            errors.append("Selected path must be a folder.")
        elif not self.image_files:
            errors.append("No valid image files found in selected image folder.")

        if not output_path:
            errors.append("Please select an output folder.")
        elif os.path.exists(output_path) and not os.path.isdir(output_path):
            errors.append("Output path must be a folder.")

        if not mode_selected:
            errors.append("Please select either Bounding Boxes or Segmentation.")

        # Only .pt checkpoints record their task. Ultralytics guesses the task of
        # other formats from the file name, so an exported segmentation model
        # called best.onnx would be taken for a detection model.
        model_path_valid = False
        if bootstrapping_model:
            if not os.path.isfile(bootstrapping_model):
                errors.append("Bootstrapping model path is invalid.")
            elif not bootstrapping_model.lower().endswith(".pt"):
                errors.append("Bootstrapping model must be a .pt file.")
            else:
                model_path_valid = True

        if model_path_valid and mode_selected:
            task = self.get_yolo_model_task(bootstrapping_model)
            model_type = annotation_mode_for_task(task)

            if task is None:
                errors.append("Failed to load bootstrapping model.")
            elif model_type is None:
                errors.append(unsupported_task_message(task, "bootstrapping model"))
            else:
                selected_mode = (
                    "bounding_box" if self.bbox_radio.isChecked() else "segmentation"
                )

                if model_type != selected_mode:
                    errors.append(
                        f"Bootstrapping model type mismatch:\n"
                        f"• Model is '{model_type.replace('_', ' ')}'\n"
                        f"• Annotation mode is '{selected_mode.replace('_', ' ')}'"
                    )

        if errors:
            self.run_button.setEnabled(False)
            self.status_label.setText("\n".join(errors))
            self.status_label.show()
        else:
            self.run_button.setEnabled(True)
            self.status_label.hide()

    def keyPressEvent(self, event: QtGui.QKeyEvent):
        """Escape immediately exits the program."""
        if event.key() == QtCore.Qt.Key_Escape:
            sys.exit(0)
        else:
            super().keyPressEvent(event)

    def get_values(self):
        """Return a dict of all user-selected parameters for the labeling workflow."""
        mode = "bounding_box" if self.bbox_radio.isChecked() else "segmentation"
        return {
            "image_paths": self.image_files,
            "output_folder": self.output_path_edit.text().strip(),
            "YOLO_true": self.save_yolo_checkbox.isChecked(),
            "annotation_mode": mode,
            "bootstrapping_model": self.model_path_edit.text().strip() or None,
            "bootstrapping_confidence": (
                self.confidence_spinbox.value()
                if self.model_path_edit.text().strip()
                else None
            ),
            "save_unlabeled_images": self.save_unlabeled_checkbox.isChecked(),
        }


def get_user_labelling_inputs():
    """Show the labeling input dialog and return the values dict, or None if the user cancelled."""
    ensure_app()

    dialog = InputDialogLabelling()
    result = None
    if dialog.exec_() == QtWidgets.QDialog.Accepted:
        result = dialog.get_values()

    return result
