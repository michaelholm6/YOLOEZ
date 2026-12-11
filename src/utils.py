# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Michael Holm
# Developed at Purdue University

import os
import sys

import cv2
import numpy as np
import psutil
from PyQt5 import QtWidgets, QtCore, QtGui

_fallback_app = None

# Ultralytics task names of the models YOLOEZ works with, mapped to the dataset
# task each one is trained for.
SUPPORTED_MODEL_TASKS = {"detect": "detection", "segment": "segmentation"}


def read_image(path, flags=cv2.IMREAD_COLOR):
    """Read an image, returning None if it cannot be read.

    cv2.imread passes the path to the C++ layer, which on Windows cannot open
    anything outside the system code page, so a single accented or non-Latin
    character anywhere in the path makes it fail.  Reading the bytes in Python
    and decoding them in memory works for any path.
    """
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def write_image(path, image):
    """Write an image, returning False if it could not be written.

    Encodes in memory and writes the bytes from Python for the same reason
    read_image reads them that way.
    """
    extension = os.path.splitext(path)[1]
    if not extension:
        extension = ".png"
        path = path + extension
    try:
        ok, buffer = cv2.imencode(extension, image)
    except cv2.error:
        ok = False
    if not ok:
        return False
    try:
        buffer.tofile(path)
    except OSError:
        return False
    return True


def estimate_image_memory(image_paths):
    """Return the bytes needed to hold every image in image_paths decoded at once.

    Each image is counted as a full-resolution 3-channel 8-bit array, the form
    read_image returns.  Only the file headers are read, so this is fast even
    for large folders.  Files whose size cannot be read are skipped.
    """
    total = 0
    for path in image_paths:
        size = QtGui.QImageReader(path).size()
        if size.isValid():
            total += size.width() * size.height() * 3
    return total


def available_memory():
    """Return the bytes of RAM currently available to new allocations."""
    return psutil.virtual_memory().available


def ensure_app():
    """Return the running QApplication, creating one if there is none.

    The created application is kept in a module-level reference so it is not
    garbage collected while widgets are still using it.
    """
    global _fallback_app
    app = QtWidgets.QApplication.instance()
    if app is None:
        _fallback_app = QtWidgets.QApplication(sys.argv)
        app = _fallback_app
    return app


def show_instructions(message: str, title: str = "Instructions"):
    """Show a scrollable instructional dialog.  Exits the program if the user closes with X."""
    ensure_app()

    dialog = QtWidgets.QDialog()
    dialog.setWindowTitle(title)
    dialog.setModal(True)

    layout = QtWidgets.QVBoxLayout(dialog)
    layout.setContentsMargins(12, 12, 12, 12)

    label = QtWidgets.QLabel(message)
    label.setWordWrap(True)
    label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)

    scroll = QtWidgets.QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
    scroll.setWidget(label)

    layout.addWidget(scroll)

    btn = QtWidgets.QPushButton("OK")
    btn.clicked.connect(dialog.accept)
    btn.setDefault(True)

    btn_layout = QtWidgets.QHBoxLayout()
    btn_layout.addStretch()
    btn_layout.addWidget(btn)
    layout.addLayout(btn_layout)

    screen = QtWidgets.QApplication.primaryScreen()
    geom = screen.availableGeometry()

    dialog.setMinimumSize(450, 300)
    dialog.resize(min(700, int(geom.width() * 0.7)), min(500, int(geom.height() * 0.7)))

    result = dialog.exec_()

    # If dialog was closed with the window 'X', exit the script
    if result != QtWidgets.QDialog.Accepted:
        print("Instructions window closed, exiting script.")
        sys.exit(0)


def make_label_with_tooltip(text, tooltip, icon_size=20):
    """Return a QWidget containing a text label and a question-mark icon with the given tooltip.

    The text label is kept as the container's ``label`` attribute, for callers
    that change its text later.
    """
    container = QtWidgets.QWidget()
    layout = QtWidgets.QHBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(4)
    label = QtWidgets.QLabel(text)
    icon_label = QtWidgets.QLabel()
    icon_pix = QtWidgets.QApplication.style().standardIcon(
        QtWidgets.QStyle.SP_MessageBoxQuestion
    )
    icon_label.setPixmap(icon_pix.pixmap(icon_size, icon_size))
    icon_label.setToolTip(tooltip)
    layout.addWidget(label)
    layout.addWidget(icon_label)
    layout.addStretch()
    container.label = label
    return container


def load_model_task(model_path):
    """Load the YOLO model at model_path and return its Ultralytics task name.

    Errors from loading propagate, so each caller can report them in its own
    words.  Ultralytics is imported here rather than at the top of the module
    because it pulls in torch, which nothing else in this module needs.
    """
    from ultralytics import YOLO

    return YOLO(model_path).task


def unsupported_task_message(task, subject, use="supports"):
    """Explain that a model of the given Ultralytics task cannot be used.

    Args:
        task: The model's Ultralytics task name, such as "classify".
        subject: How the caller refers to the model, such as "bootstrapping model".
        use: What YOLOEZ does with the models it accepts, completing
            "YOLOEZ <use> detection and segmentation models only."
    """
    return (
        f"The {subject} is a '{task}' model. "
        f"YOLOEZ {use} detection and segmentation models only."
    )


def show_error_window(message: str, title: str = "Error", details: str = None):
    """Show a modal error message box.

    details, when given, goes behind the box's "Show Details..." button, which
    displays it in a scrollable plain-text area suited to tracebacks.
    """
    ensure_app()

    msg_box = QtWidgets.QMessageBox()
    msg_box.setWindowTitle(title)
    msg_box.setIcon(QtWidgets.QMessageBox.Critical)
    msg_box.setText(message)
    if details:
        msg_box.setDetailedText(details)
    msg_box.setStandardButtons(QtWidgets.QMessageBox.Ok)

    msg_box.setMinimumWidth(400)
    msg_box.exec_()
