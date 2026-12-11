# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Michael Holm
# Developed at Purdue University

import sys, os
from PyQt5 import QtWidgets, QtGui, QtCore
import cv2
from utils import ensure_app, make_label_with_tooltip, read_image
from training_workflow.apply_augmentations import detect_label_format
from image_folder_preview import IMAGE_EXTENSIONS, ImageFolderPreviewMixin


class YOLOTrainingDialog(ImageFolderPreviewMixin, QtWidgets.QDialog):
    """Dialog that collects all parameters needed before the training workflow begins."""

    preview_placeholder = "No Dataset Selected"
    no_images_text = "No valid images found."
    folder_dialog_title = "Select Training Dataset"

    def __init__(self):
        super().__init__()
        self.setWindowTitle("YOLO Training Setup")
        font = QtGui.QFont()
        font.setPointSize(14)
        self.setFont(font)
        self.task = "segmentation"
        self.close_flag = False

        left_layout = QtWidgets.QVBoxLayout()

        dataset_container = make_label_with_tooltip(
            "Training Dataset Folder:",
            "Select the root folder containing your training images and YOLO label txt files created using this tool.",
        )

        self.dataset_path_edit = QtWidgets.QLineEdit()
        self.browse_dataset_button = QtWidgets.QPushButton("Browse Training Dataset...")
        left_layout.addWidget(dataset_container)
        left_layout.addWidget(self.dataset_path_edit)
        left_layout.addWidget(self.browse_dataset_button)

        apply_transforms_label = make_label_with_tooltip(
            "Apply Data Augmentations:",
            "Data augmentations help improve model robustness by artificially increasing dataset diversity. Select the augmentations you want to apply during training. "
            "Basically, this will create more images from your existing ones by applying these transformations, and use those images for training.",
        )
        left_layout.addWidget(apply_transforms_label)
        self.transform_options = [
            ("Flip", "Randomly horizontally flip some images."),
            ("Rotate", "Randomly rotate some images. Disabled for detection tasks."),
            (
                "Color Jitter",
                "Randomly adjust brightness/contrast/saturation/hue of some images.",
            ),
            ("Blur", "Randomly apply Gaussian blur to some photos."),
            ("Noise", "Randomly add Gaussian noise to some photos."),
            ("Scale", "Randomly scale some photos."),
        ]
        self.transform_checkboxes = []

        for text, tooltip in self.transform_options:
            container = QtWidgets.QWidget()
            layout = QtWidgets.QHBoxLayout(container)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(4)

            cb = QtWidgets.QCheckBox(text)
            cb.setToolTip(tooltip)
            layout.addWidget(cb)

            icon_label = QtWidgets.QLabel()
            icon_pix = self.style().standardIcon(QtWidgets.QStyle.SP_MessageBoxQuestion)
            icon_label.setPixmap(icon_pix.pixmap(20, 20))
            icon_label.setToolTip(tooltip)
            layout.addWidget(icon_label)

            layout.addStretch()
            container.setLayout(layout)
            left_layout.addWidget(container)
            self.transform_checkboxes.append(cb)

            # Keep reference to the container for showing/hiding
            if text == "Rotate":
                self.rotate_container = container

        self.update_transform_visibility()

        aug_layout = QtWidgets.QHBoxLayout()
        aug_label_container = make_label_with_tooltip(
            "Augmentations per image:",
            "Set how many augmented versions of each training image to generate. "
            "Validation images are never augmented.",
        )
        self.aug_spin = QtWidgets.QSpinBox()
        self.aug_spin.setMinimum(1)
        self.aug_spin.setMaximum(100)
        self.aug_spin.setValue(1)
        aug_layout.addWidget(aug_label_container)
        aug_layout.addWidget(self.aug_spin)
        left_layout.addLayout(aug_layout)

        model_label_container = make_label_with_tooltip(
            "YOLO Model Size:",
            "Select the model size (nano, small, medium, large, extra-large) to train. Larger models are typically more accurate but require more computational resources. Choosing a model that is larger "
            "than what your hardware can handle can lead to unexplained crashes during training.",
        )
        left_layout.addWidget(model_label_container)
        self.model_combo = QtWidgets.QComboBox()
        self.model_combo.addItems(["Nano", "Small", "Medium", "Large", "Extra-Large"])
        left_layout.addWidget(self.model_combo)

        split_container = make_label_with_tooltip(
            "Train/Test Split (% for training):",
            "Specify the fraction of images used for training. The rest will be used for validation. Validation is a set that's not seen during training and is used to evaluate model performance throughout the training process. "
            "A typical split is 80% for training and 20% for validation.",
        )
        self.split_spin = QtWidgets.QSpinBox()
        self.split_spin.setMinimum(1)
        self.split_spin.setMaximum(99)
        self.split_spin.setValue(80)
        split_layout = QtWidgets.QHBoxLayout()
        split_layout.addWidget(split_container)
        split_layout.addWidget(self.split_spin)
        left_layout.addLayout(split_layout)

        prev_model_container = make_label_with_tooltip(
            "Continue Training from Model:",
            "Optional: Select a previously trained YOLO model to continue training. This should be a .pt file.",
        )
        self.prev_model_edit = QtWidgets.QLineEdit()
        self.browse_prev_model_button = QtWidgets.QPushButton("Browse Model...")
        left_layout.addWidget(prev_model_container)
        prev_model_layout = QtWidgets.QHBoxLayout()
        prev_model_layout.addWidget(self.prev_model_edit)
        prev_model_layout.addWidget(self.browse_prev_model_button)
        left_layout.addLayout(prev_model_layout)

        self.browse_prev_model_button.clicked.connect(self.browse_prev_model)

        save_container = make_label_with_tooltip(
            "Save Directory:",
            "Select the folder where the trained model and results will be saved.",
        )
        self.save_path_edit = QtWidgets.QLineEdit()
        self.browse_save_button = QtWidgets.QPushButton("Browse Save Directory...")
        left_layout.addWidget(save_container)
        left_layout.addWidget(self.save_path_edit)
        left_layout.addWidget(self.browse_save_button)
        self.dataset_path_edit.textChanged.connect(self.update_run_button_state)
        # Browse fills the image list itself.  A typed or pasted folder is
        # scanned once the user finishes editing the field, rather than on every
        # keystroke, since the scan walks subfolders and reads every label.
        self.dataset_path_edit.editingFinished.connect(self.sync_image_folder)
        self.save_path_edit.textChanged.connect(self.update_run_button_state)
        self.prev_model_edit.textChanged.connect(self.update_run_button_state)

        run_container = QtWidgets.QWidget()
        run_layout = QtWidgets.QVBoxLayout(run_container)
        run_layout.setContentsMargins(0, 0, 0, 0)
        run_layout.setSpacing(4)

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
        self.run_button.setEnabled(False)
        run_layout.addWidget(self.run_button)

        self.status_label = QtWidgets.QLabel("")
        self.status_label.setStyleSheet("color: red;")
        self.status_label.setWordWrap(True)
        self.status_label.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)
        self.status_label.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed
        )
        font = self.status_label.font()
        font.setPointSize(16)
        self.status_label.setFont(font)
        run_layout.addWidget(self.status_label)

        left_layout.addWidget(run_container)
        left_layout.addStretch()

        left_container = QtWidgets.QWidget()
        left_container.setLayout(left_layout)
        left_container.setMinimumWidth(400)

        right_container = self.build_image_preview(
            self.dataset_path_edit,
            preview_style="background-color: #eee; font-size: 16pt;",
            preview_size_policy=QtWidgets.QSizePolicy.Ignored,
        )

        main_layout = QtWidgets.QHBoxLayout()
        main_layout.addWidget(left_container)
        main_layout.addWidget(right_container, stretch=1)
        self.setLayout(main_layout)

        self.browse_dataset_button.clicked.connect(self.browse_dataset)
        self.browse_save_button.clicked.connect(self.browse_save)
        self.run_button.clicked.connect(self.on_run_clicked)
        for cb in self.transform_checkboxes:
            cb.stateChanged.connect(self.disable_rotation_if_detection)

        self.setWindowFlags(QtCore.Qt.Window | QtCore.Qt.WindowStaysOnTopHint)
        self.showMaximized()
        self.setWindowFlags(self.windowFlags() & ~QtCore.Qt.WindowStaysOnTopHint)
        self.show()
        self.update_run_button_state()

    def on_run_clicked(self):
        """Set the close flag and accept the dialog so get_values() can be called."""
        # A folder typed into the field may not have been scanned yet; if the
        # scan finds nothing usable, Run is disabled again and the dialog stays.
        self.sync_image_folder()
        if not self.run_button.isEnabled():
            return
        self.close_flag = True
        self.accept()

    def closeEvent(self, event):
        """Accept normally after Run; exit the whole program if the user clicks X."""
        if getattr(self, "close_flag", False):
            event.accept()
        else:
            print("Window closed, exiting program.")
            QtWidgets.QApplication.quit()
            sys.exit(0)

    def update_run_button_state(self):
        """Enable the Run button only when dataset and save folders are valid and non-empty."""
        errors = []
        dataset_folder = self.dataset_path_edit.text().strip()
        save_folder = self.save_path_edit.text().strip()

        if not dataset_folder:
            errors.append("Please select a dataset folder.")
        elif not os.path.isdir(dataset_folder):
            errors.append("Dataset folder does not exist.")

        if dataset_folder:
            if not self.image_files:
                errors.append(
                    "Selected dataset folder does not contain any valid images with corresponding YOLO label files."
                )

        if not save_folder:
            errors.append("Please select a save directory.")
        elif not os.path.isdir(save_folder):
            errors.append("Save folder does not exist.")

        prev_model = self.prev_model_edit.text().strip()
        if prev_model:
            if not os.path.isfile(prev_model):
                errors.append("The model to continue training from does not exist.")
            elif os.path.splitext(prev_model)[1].lower() != ".pt":
                errors.append(
                    "The model to continue training from must be a .pt file. "
                    "Exported formats such as ONNX cannot be trained."
                )

        if errors:
            self.run_button.setEnabled(False)
            self.status_label.setText("\n".join(errors))
        else:
            self.run_button.setEnabled(True)
            self.status_label.setText("")

    def browse_prev_model(self):
        """Open a file dialog to pick a pre-trained model and populate the path field."""
        file_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Select Previously Trained Model",
            "",
            "PyTorch Models (*.pt)",
        )
        if file_path:
            self.prev_model_edit.setText(file_path)

    def update_transform_visibility(self):
        """Show or hide the rotation augmentation control based on the detected task type."""
        if self.task == "detection":
            self.rotate_container.hide()
        else:
            self.rotate_container.show()
            for cb in self.transform_checkboxes:
                if cb.text() == "Rotate":
                    cb.setEnabled(True)

    def showEvent(self, event):
        """Maximize the window whenever it becomes visible."""
        super().showEvent(event)
        self.showMaximized()

    def detect_label_format(self, label_path):
        """Return 'detection', 'segmentation', or 'empty' for a label with no usable lines.

        Delegates to the augmentation step's detector so the task locked here is
        the same one that step will infer; if they disagreed, that step would
        skip the image.
        """
        return detect_label_format(label_path) or "empty"

    def browse_dataset(self):
        """Let the user pick a dataset folder, show it in the path field, and scan it."""
        self.browse_image_folder()

    def scan_image_folder(self, folder):
        """Return the images under folder that have a label file of the dataset's task.

        The task is locked from the first non-empty label found, and images
        whose labels are of the other task are left out.  Images with empty
        labels are kept as negative samples, but a folder with no non-empty
        label at all has nothing to train on and gives an empty list.
        """
        image_files = []
        detected_task = None

        for root, _dirs, files in os.walk(folder):
            label_basenames = {
                os.path.splitext(f)[0] for f in files if f.lower().endswith(".txt")
            }

            for f in sorted(files):
                if not f.lower().endswith(IMAGE_EXTENSIONS):
                    continue

                base = os.path.splitext(f)[0]
                if base not in label_basenames:
                    continue

                img_path = os.path.join(root, f)
                label_path = os.path.join(root, base + ".txt")

                try:
                    label_type = self.detect_label_format(label_path)
                except Exception:
                    continue

                if label_type == "empty":
                    image_files.append(img_path)
                    continue

                if detected_task is None:
                    detected_task = label_type
                    self.task = detected_task

                if label_type == detected_task:
                    image_files.append(img_path)

        if detected_task is None:
            return []

        self.update_transform_visibility()
        self.disable_rotation_if_detection()
        return image_files

    def browse_save(self):
        """Open a directory picker and set the model save path."""
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select Save Directory"
        )
        if folder:
            self.save_path_edit.setText(folder)

    def load_preview_pixmap(self, img_path):
        """Return the image with its YOLO labels drawn on it, or a null pixmap if it cannot be read."""
        lbl_path = os.path.splitext(img_path)[0] + ".txt"

        img = read_image(img_path)
        if img is None:
            return QtGui.QPixmap()

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        qt_img = QtGui.QImage(
            img_rgb.data,
            img_rgb.shape[1],
            img_rgb.shape[0],
            img_rgb.strides[0],
            QtGui.QImage.Format_RGB888,
        )
        pixmap = QtGui.QPixmap.fromImage(qt_img)

        if os.path.exists(lbl_path):
            painter = QtGui.QPainter(pixmap)
            pen = QtGui.QPen(QtGui.QColor(0, 255, 0))
            pen.setWidth(5)
            painter.setPen(pen)

            h, w = img.shape[:2]
            with open(lbl_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    try:
                        coords = [float(x) for x in parts[1:]]
                    except ValueError:
                        continue
                    # An odd count would run off the end when pairing x with y.
                    if len(coords) != 4 and len(coords) % 2 != 0:
                        continue
                    if len(coords) == 4:
                        xc, yc, bw, bh = coords
                        x1 = int((xc - bw / 2) * w)
                        y1 = int((yc - bh / 2) * h)
                        x2 = int((xc + bw / 2) * w)
                        y2 = int((yc + bh / 2) * h)
                        painter.drawRect(x1, y1, x2 - x1, y2 - y1)
                    else:
                        pts = [
                            QtCore.QPointF(coords[i] * w, coords[i + 1] * h)
                            for i in range(0, len(coords), 2)
                        ]
                        polygon = QtGui.QPolygonF(pts)
                        pen.setColor(QtGui.QColor(255, 0, 0))
                        painter.setPen(pen)
                        painter.drawPolygon(polygon)

            painter.end()

        return pixmap

    def get_transform_dict(self):
        """Return a dict of augmentation flags from the checked checkboxes."""
        selected = [cb.text() for cb in self.transform_checkboxes if cb.isChecked()]
        rotate_enabled = "Rotate" in selected
        if self.task == "detection":
            rotate_enabled = False
        return {
            "flip": "Flip" in selected,
            "rotate": rotate_enabled,
            "scale": "Scale" in selected,
            "color": "Color Jitter" in selected,
            "blur": "Blur" in selected,
            "noise": "Noise" in selected,
        }

    def disable_rotation_if_detection(self):
        """Uncheck and disable the Rotate augmentation when the dataset task is detection."""
        for cb in self.transform_checkboxes:
            if cb.text() == "Rotate":
                if self.task == "detection":
                    cb.setChecked(False)
                    cb.setEnabled(False)
                else:
                    cb.setEnabled(True)

    def get_values(self):
        """Return a dict of all training parameters collected by the dialog."""
        # image_paths must come from the folder the field shows.
        self.sync_image_folder()
        model_size_map = {
            "Nano": "n",
            "Small": "s",
            "Medium": "m",
            "Large": "l",
            "Extra-Large": "x",
        }

        return {
            "dataset_folder": self.dataset_path_edit.text().strip(),
            # The images still listed after any removals; the training workflow
            # trains on exactly these rather than re-scanning the folder.
            "image_paths": list(self.image_files),
            "save_folder": self.save_path_edit.text().strip(),
            "model_size": model_size_map[self.model_combo.currentText()],
            "task": self.task,
            "transformations": self.get_transform_dict(),
            "train_split": self.split_spin.value() / 100.0,
            "prev_model_path": self.prev_model_edit.text().strip() or None,
            "number_of_augs": self.aug_spin.value(),
        }


def get_training_inputs():
    """Show the training input dialog and return the values dict, or None if the user cancelled."""
    ensure_app()

    dialog = YOLOTrainingDialog()
    result = None
    if dialog.exec_() == QtWidgets.QDialog.Accepted:
        result = dialog.get_values()

    return result


if __name__ == "__main__":
    inputs = get_training_inputs()
    print(inputs)
