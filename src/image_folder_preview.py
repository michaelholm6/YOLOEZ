# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Michael Holm
# Developed at Purdue University

import os
from PyQt5 import QtWidgets, QtGui, QtCore
from utils import estimate_image_memory, available_memory

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")

# A folder whose decoded images would take more than this fraction of the
# available RAM triggers the memory warning.
MEMORY_WARNING_FRACTION = 0.5

REMOVE_BUTTON_STYLE = """
    QPushButton {
        background-color: #d32f2f;
        color: white;
        border-radius: 6px;
        padding: 8px 16px;
        font-size: 14pt;
    }
    QPushButton:hover { background-color: #b71c1c; }
    QPushButton:pressed { background-color: #8e0000; }
    QPushButton:disabled { background-color: #cccccc; color: #666666; }
"""


class ImageFolderPreviewMixin:
    """The image list, preview and navigation shared by the input dialogs.

    A dialog lists this class before QDialog in its bases, calls
    build_image_preview() while laying itself out, and defines
    update_run_button_state(), which runs whenever the image list changes.
    It decides itself when the folder field is rescanned, by connecting the
    field's signals to sync_image_folder().

    The image list is image_files, the previewed position in it is
    current_image_index (-1 when there are no images), and the widgets are
    image_preview, image_index_label, prev_button, next_button and
    remove_image_button.

    Subclasses can override scan_image_folder() to choose which files are
    listed and load_preview_pixmap() to change what the preview shows.

    Dialogs whose workflow holds every selected image in memory at once set
    check_folder_memory, which warns when a folder would not fit comfortably
    in the available RAM.  The check runs once per folder, when a folder is
    browsed or a typed path is committed.
    """

    # Preview text before a folder is chosen, and after a folder with no usable
    # images is scanned.
    preview_placeholder = "No Folder Selected"
    no_images_text = "No image files found in folder."
    folder_dialog_title = "Select Folder of Images"
    check_folder_memory = False

    def build_image_preview(
        self,
        folder_edit,
        preview_style="font-size: 16pt;",
        preview_size_policy=QtWidgets.QSizePolicy.Expanding,
    ):
        """Create the preview widgets and return the panel holding them.

        Args:
            folder_edit: The QLineEdit holding the image folder path.
            preview_style: Style sheet for the preview label.
            preview_size_policy: Size policy of the preview label in both
                directions.
        """
        self._image_folder_edit = folder_edit
        self.image_files = []
        self.current_image_index = -1
        # Normalised path of the folder image_files was scanned from, so edits
        # that still name the same folder keep the list and any removals.
        self._loaded_folder = None
        # Normalised path of the folder the memory check last ran for.
        self._memory_checked_folder = None
        self._original_pixmap = None
        self._original_pixmap_path = None
        self._last_scaled_size = None

        self.remove_image_button = QtWidgets.QPushButton("Remove Image")
        self.remove_image_button.setStyleSheet(REMOVE_BUTTON_STYLE)
        self.remove_image_button.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed
        )
        self.remove_image_button.setVisible(False)

        # The container keeps the button's space when the button is hidden, so
        # the layout never jumps.
        self.remove_image_container = QtWidgets.QWidget()
        remove_layout = QtWidgets.QHBoxLayout(self.remove_image_container)
        remove_layout.setContentsMargins(0, 0, 0, 0)
        remove_layout.addWidget(self.remove_image_button)
        self.remove_image_container.setFixedHeight(
            self.remove_image_button.sizeHint().height()
        )

        self.image_preview = QtWidgets.QLabel()
        self.image_preview.setAlignment(QtCore.Qt.AlignCenter)
        self.image_preview.setStyleSheet(preview_style)
        self.image_preview.setText(self.preview_placeholder)
        self.image_preview.setScaledContents(False)
        self.image_preview.setSizePolicy(preview_size_policy, preview_size_policy)

        self.image_index_label = QtWidgets.QLabel("Image 0/0")
        self.image_index_label.setAlignment(QtCore.Qt.AlignCenter)
        font = self.image_index_label.font()
        font.setPointSize(14)
        self.image_index_label.setFont(font)
        self.image_index_label.setSizePolicy(
            QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed
        )

        # As with the remove button, the container reserves the label's space.
        self.image_index_container = QtWidgets.QWidget()
        index_layout = QtWidgets.QVBoxLayout(self.image_index_container)
        index_layout.setContentsMargins(0, 0, 0, 0)
        index_layout.addWidget(self.image_index_label)
        self.image_index_container.setFixedHeight(
            self.image_index_label.sizeHint().height()
        )
        self.image_index_label.setVisible(False)

        self.prev_button = QtWidgets.QPushButton("◀ Previous")
        self.next_button = QtWidgets.QPushButton("Next ▶")
        self.prev_button.setEnabled(False)
        self.next_button.setEnabled(False)
        nav_layout = QtWidgets.QHBoxLayout()
        nav_layout.addWidget(self.prev_button)
        nav_layout.addWidget(self.next_button)

        preview_layout = QtWidgets.QVBoxLayout()
        preview_layout.addWidget(self.remove_image_container)
        preview_layout.addWidget(self.image_preview)
        preview_layout.addWidget(self.image_index_container)
        preview_layout.addLayout(nav_layout)
        preview_widget = QtWidgets.QWidget()
        preview_widget.setLayout(preview_layout)

        self.remove_image_button.clicked.connect(self.remove_current_image)
        self.prev_button.clicked.connect(self.show_previous_image)
        self.next_button.clicked.connect(self.show_next_image)
        if self.check_folder_memory:
            # Checking on editingFinished rather than textChanged avoids a
            # warning for every intermediate folder while a path is typed.
            folder_edit.editingFinished.connect(self.warn_if_low_memory_once)

        return preview_widget

    @staticmethod
    def _folder_key(path):
        """Normalise a folder path so that equivalent spellings compare equal."""
        return os.path.normcase(os.path.abspath(path))

    def browse_image_folder(self):
        """Let the user pick a folder, show it in the path field and scan it.

        Returns True if a folder was chosen.
        """
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, self.folder_dialog_title
        )
        if not folder:
            return False

        # Choosing a folder always rescans it, even when it is the folder
        # already shown, since its contents may have changed.
        self._loaded_folder = None
        self._image_folder_edit.setText(folder)
        self.sync_image_folder()
        if self.check_folder_memory:
            self._memory_checked_folder = None
            self.warn_if_low_memory_once()
        return True

    def warn_if_low_memory_once(self):
        """Run the memory check once for each loaded folder."""
        if self._loaded_folder is None:
            return
        if self._memory_checked_folder == self._loaded_folder:
            return
        self._memory_checked_folder = self._loaded_folder
        self.warn_if_low_memory(self.image_files)

    def warn_if_low_memory(self, image_files):
        """Warn if holding every image in image_files would use too much of the available RAM."""
        needed = estimate_image_memory(image_files)
        available = available_memory()
        if needed <= MEMORY_WARNING_FRACTION * available:
            return
        QtWidgets.QMessageBox.warning(
            self,
            "High Memory Use",
            f"These {len(image_files)} images need about {needed / 1e9:.1f} GB "
            "of memory, because YOLOEZ keeps every selected image in memory at "
            "full resolution while it works on them. This computer has about "
            f"{available / 1e9:.1f} GB available.\n\n"
            "YOLOEZ may become very slow or close unexpectedly. Consider "
            "splitting the images into smaller folders and processing them "
            "separately, or reducing their resolution.",
        )

    def sync_image_folder(self, *_):
        """Make image_files match the folder in the path field.

        A field naming a folder other than the scanned one rescans it, so a
        typed or pasted path is treated like a browsed one.  A path that is not
        an existing folder clears the list rather than leaving an earlier
        folder's images behind.
        """
        path = self._image_folder_edit.text().strip()
        if path and os.path.isdir(path):
            if self._folder_key(path) != self._loaded_folder:
                self.load_image_folder(path)
        elif self._loaded_folder is not None or self.image_files:
            self.clear_image_folder()

    def scan_image_folder(self, folder):
        """Return the paths of the image files directly inside folder, sorted by name."""
        try:
            names = sorted(os.listdir(folder))
        except OSError:
            names = []
        return [
            os.path.join(folder, f)
            for f in names
            if f.lower().endswith(IMAGE_EXTENSIONS)
        ]

    def load_image_folder(self, folder):
        """Scan folder and preview the first image found."""
        self._loaded_folder = self._folder_key(folder)
        self.image_files = self.scan_image_folder(folder)

        # Rescanning the folder already shown must redraw its first image, which
        # may have changed on disk.
        self._original_pixmap_path = None

        if self.image_files:
            self.current_image_index = 0
            self.show_current_image()
        else:
            self.current_image_index = -1
            self.image_preview.setText(self.no_images_text)
        self.update_navigation_buttons()
        self.update_run_button_state()

    def clear_image_folder(self):
        """Empty the image list and reset the preview to its initial state."""
        self.image_files = []
        self.current_image_index = -1
        self._loaded_folder = None
        self.image_preview.setText(self.preview_placeholder)
        self.update_navigation_buttons()
        self.update_run_button_state()

    def load_preview_pixmap(self, image_path):
        """Return the pixmap previewed for image_path; a null pixmap if it cannot be read."""
        return QtGui.QPixmap(image_path)

    def show_current_image(self):
        """Display the current image in the preview, re-scaling only when the preview's size changes."""
        if not self.image_files or self.current_image_index < 0:
            return

        image_path = self.image_files[self.current_image_index]

        if self._original_pixmap_path != image_path:
            self._original_pixmap = self.load_preview_pixmap(image_path)
            self._original_pixmap_path = image_path
            self._last_scaled_size = None

        if self._original_pixmap.isNull():
            self.image_preview.setText("Failed to load image")
            # Text replaced the pixmap, so returning to an image must redraw it.
            self._last_scaled_size = None
            return

        label_size = self.image_preview.size()
        w, h = label_size.width(), label_size.height()
        rounded_size = (w // 10 * 10, h // 10 * 10)

        if self._last_scaled_size == rounded_size:
            return
        self._last_scaled_size = rounded_size

        scaled_pixmap = self._original_pixmap.scaled(
            label_size, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation
        )
        self.image_preview.setPixmap(scaled_pixmap)

    def show_next_image(self):
        """Advance to the next image in the preview list."""
        if not self.image_files:
            return
        if self.current_image_index < len(self.image_files) - 1:
            self.current_image_index += 1
            self.show_current_image()
        self.update_navigation_buttons()

    def show_previous_image(self):
        """Go back to the previous image in the preview list."""
        if not self.image_files:
            return
        if self.current_image_index > 0:
            self.current_image_index -= 1
            self.show_current_image()
        self.update_navigation_buttons()

    def update_navigation_buttons(self):
        """Sync the navigation buttons, the remove button and the "Image N/M" label with the list."""
        has_images = bool(self.image_files)

        self.prev_button.setEnabled(has_images and self.current_image_index > 0)
        self.next_button.setEnabled(
            has_images and self.current_image_index < len(self.image_files) - 1
        )
        self.remove_image_button.setVisible(has_images)
        self.image_index_label.setVisible(has_images)

        if has_images:
            self.image_index_label.setText(
                f"Image {self.current_image_index + 1}/{len(self.image_files)}"
            )
        else:
            self.image_index_label.setText("Image 0/0")

    def remove_current_image(self):
        """Drop the previewed image from the list, without deleting the file, and refresh the preview."""
        if not self.image_files or self.current_image_index < 0:
            return

        self.image_files.pop(self.current_image_index)

        if self.current_image_index >= len(self.image_files):
            self.current_image_index = len(self.image_files) - 1

        if self.image_files:
            self.show_current_image()
        else:
            self.image_preview.setText("No images loaded.")
        self.update_navigation_buttons()
        self.update_run_button_state()

    def resizeEvent(self, event):
        """Re-scale the preview image whenever the dialog is resized."""
        super().resizeEvent(event)
        self.show_current_image()
