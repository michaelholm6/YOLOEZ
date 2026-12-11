# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Michael Holm
# Developed at Purdue University

"""Helpers shared by the test modules: the offscreen QApplication, synthetic
mouse, key and wheel events, editor fixtures and small on-disk datasets."""

import os
import sys

import cv2
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

_qapp = None

# Widgets deliberately kept referenced for the session; see test_training_monitor.
kept_alive = []


def ensure_qapp():
    """Offscreen QApplication shared by the tests.

    The instance is cached at module level: without a lasting Python reference it
    is garbage collected straight away and widget construction then fails.
    """
    global _qapp
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    if QtWidgets.QApplication.instance() is None:
        _qapp = QtWidgets.QApplication(sys.argv)
    return QtWidgets.QApplication.instance()


def press_key(widget, key, modifier=QtCore.Qt.NoModifier):
    widget.keyPressEvent(QtGui.QKeyEvent(QtCore.QEvent.KeyPress, key, modifier))


def click(widget, x, y):
    pos = QtCore.QPoint(x, y)
    widget.mousePressEvent(
        QtGui.QMouseEvent(
            QtCore.QEvent.MouseButtonPress,
            pos,
            QtCore.Qt.LeftButton,
            QtCore.Qt.LeftButton,
            QtCore.Qt.NoModifier,
        )
    )
    widget.mouseReleaseEvent(
        QtGui.QMouseEvent(
            QtCore.QEvent.MouseButtonRelease,
            pos,
            QtCore.Qt.LeftButton,
            QtCore.Qt.NoButton,
            QtCore.Qt.NoModifier,
        )
    )


def mouse_drag(widget, start, end):
    """Press at start, move to end with the left button held, release at end."""
    for kind, (x, y), button, buttons, handler in (
        (
            QtCore.QEvent.MouseButtonPress,
            start,
            QtCore.Qt.LeftButton,
            QtCore.Qt.LeftButton,
            widget.mousePressEvent,
        ),
        (
            QtCore.QEvent.MouseMove,
            end,
            QtCore.Qt.NoButton,
            QtCore.Qt.LeftButton,
            widget.mouseMoveEvent,
        ),
        (
            QtCore.QEvent.MouseButtonRelease,
            end,
            QtCore.Qt.LeftButton,
            QtCore.Qt.NoButton,
            widget.mouseReleaseEvent,
        ),
    ):
        handler(
            QtGui.QMouseEvent(
                kind, QtCore.QPoint(x, y), button, buttons, QtCore.Qt.NoModifier
            )
        )


def _scene_mouse(view, kind, x, y):
    """Send a left-button press, release or plain move at scene coordinates."""
    button, buttons, handler = {
        QtCore.QEvent.MouseButtonPress: (
            QtCore.Qt.LeftButton,
            QtCore.Qt.LeftButton,
            view.mousePressEvent,
        ),
        QtCore.QEvent.MouseButtonRelease: (
            QtCore.Qt.LeftButton,
            QtCore.Qt.NoButton,
            view.mouseReleaseEvent,
        ),
        QtCore.QEvent.MouseMove: (
            QtCore.Qt.NoButton,
            QtCore.Qt.NoButton,
            view.mouseMoveEvent,
        ),
    }[kind]
    handler(
        QtGui.QMouseEvent(
            kind,
            view.mapFromScene(QtCore.QPointF(x, y)),
            button,
            buttons,
            QtCore.Qt.NoModifier,
        )
    )


def press_at_scene(view, x, y):
    _scene_mouse(view, QtCore.QEvent.MouseButtonPress, x, y)


def release_at_scene(view, x, y):
    _scene_mouse(view, QtCore.QEvent.MouseButtonRelease, x, y)


def move_to_scene(view, x, y):
    _scene_mouse(view, QtCore.QEvent.MouseMove, x, y)


def sideways_wheel():
    """A horizontal scroll: angleDelta has an x component and no y component."""
    return QtGui.QWheelEvent(
        QtCore.QPointF(10, 10),
        QtCore.QPointF(10, 10),
        QtCore.QPoint(0, 0),
        QtCore.QPoint(120, 0),
        QtCore.Qt.NoButton,
        QtCore.Qt.NoModifier,
        QtCore.Qt.NoScrollPhase,
        False,
    )


def box_contour(x1, y1, x2, y2):
    """A box in the editor's corner order: top-left, top-right, bottom-right, bottom-left."""
    return np.array([[[x1, y1]], [[x2, y1]], [[x2, y2]], [[x1, y2]]], dtype=np.int32)


def square_contour(x, y, size=40):
    return box_contour(x, y, x + size, y + size)


class DummyLoop:
    """Stand-in for the QEventLoop the editors quit when the user clicks Finish."""

    def __init__(self):
        self.quit_called = False

    def quit(self):
        self.quit_called = True


def write_dataset(root, label_body, count=4):
    """Write a flat image+label dataset and return the image paths."""
    os.makedirs(root, exist_ok=True)
    paths = []
    for i in range(count):
        image_path = os.path.join(root, f"im{i}.png")
        cv2.imwrite(image_path, np.full((40, 40, 3), 90, np.uint8))
        with open(os.path.join(root, f"im{i}.txt"), "w") as handle:
            handle.write(label_body)
        paths.append(image_path)
    return paths


def write_split_dataset(root, label_body, image=None):
    """Write a YOLO dataset with images/labels train and val subdirectories."""
    if image is None:
        image = np.full((40, 40, 3), 200, np.uint8)
    for split in ("train", "val"):
        os.makedirs(os.path.join(root, "images", split), exist_ok=True)
        os.makedirs(os.path.join(root, "labels", split), exist_ok=True)
        cv2.imwrite(os.path.join(root, "images", split, "img1.png"), image)
        with open(os.path.join(root, "labels", split, "img1.txt"), "w") as handle:
            handle.write(label_body)
