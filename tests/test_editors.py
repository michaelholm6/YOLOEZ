# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Michael Holm
# Developed at Purdue University

"""Mode handling, undo history and redraw behaviour of the box and contour editors."""

import sys

import numpy as np
import pytest
from PyQt5 import QtCore, QtGui, QtWidgets

from labelling_workflow.edit_box_points import (
    BoundingBoxEditorView,
    MultiImageBoxEditor,
)
from labelling_workflow.edit_contour_points import (
    ContourEditorView,
    MultiImageContourEditor,
)
from helpers import (
    DummyLoop,
    box_contour,
    ensure_qapp,
    move_to_scene,
    press_key,
    press_at_scene,
    release_at_scene,
    square_contour,
)

CTRL = QtCore.Qt.ControlModifier


@pytest.fixture(autouse=True)
def _headless(monkeypatch):
    """Offscreen Qt, with the exit the editors call on window close disarmed."""
    ensure_qapp()
    monkeypatch.setattr(sys, "exit", lambda *a, **k: None)
    monkeypatch.setattr(QtWidgets.QApplication, "quit", lambda *a, **k: None)


def _right_button(view, kind, view_pos):
    """Send a right-button press, move or release at a viewport position."""
    handler, button, buttons = {
        QtCore.QEvent.MouseButtonPress: (
            view.mousePressEvent,
            QtCore.Qt.RightButton,
            QtCore.Qt.RightButton,
        ),
        QtCore.QEvent.MouseMove: (
            view.mouseMoveEvent,
            QtCore.Qt.NoButton,
            QtCore.Qt.RightButton,
        ),
        QtCore.QEvent.MouseButtonRelease: (
            view.mouseReleaseEvent,
            QtCore.Qt.RightButton,
            QtCore.Qt.NoButton,
        ),
    }[kind]
    handler(QtGui.QMouseEvent(kind, view_pos, button, buttons, QtCore.Qt.NoModifier))


def _box_view(boxes):
    view = BoundingBoxEditorView(
        np.zeros((400, 400, 3), np.uint8),
        boxes=[b.copy() for b in boxes],
        line_thickness=2,
    )
    view.resize(400, 400)
    view.show()
    return view


def _start_box_move(view, corners):
    """Select corners and enter move mode with a known start point."""
    view.selected_points = set(corners)
    press_key(view, QtCore.Qt.Key_M)
    assert view.moving_active is True
    view.move_start_mouse_pos = QtCore.QPointF(150, 150)


def _boxes_equal(a, b):
    return len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))


# ---------------------------------------------------------------------------
# Box editor
# ---------------------------------------------------------------------------


def test_box_move_mode_ignores_delete_undo_and_redo():
    """D, Ctrl+Z and Ctrl+Y do nothing while boxes are being moved."""
    original = [box_contour(100, 100, 160, 160), box_contour(250, 250, 300, 300)]
    view = _box_view(original)

    _start_box_move(view, [(0, i) for i in range(4)])
    move_to_scene(view, 180, 180)
    moved = [b.copy() for b in view.boxes]
    assert not _boxes_equal(moved, original), "the move itself must shift box 0"

    # None of these may change the boxes or leave move mode.
    press_key(view, QtCore.Qt.Key_D)
    press_key(view, QtCore.Qt.Key_Z, CTRL)
    press_key(view, QtCore.Qt.Key_Y, CTRL)
    assert view.moving_active is True
    assert _boxes_equal(view.boxes, moved)

    # A later move works from the pre-move boxes, so a delete would have been
    # silently undone here; both boxes are still present.
    move_to_scene(view, 190, 190)
    assert len(view.boxes) == 2

    press_key(view, QtCore.Qt.Key_M)
    assert view.moving_active is False

    # The whole move is one undo step back to the original boxes.
    assert len(view.undo_stack) == 1
    press_key(view, QtCore.Qt.Key_Z, CTRL)
    assert _boxes_equal(view.boxes, original)
    assert view.undo_stack == []


def test_box_move_without_change_leaves_no_undo_step():
    """Entering and leaving move mode without moving records nothing."""
    original = [box_contour(100, 100, 160, 160)]
    corners = [(0, i) for i in range(4)]
    redo_entry = [b.copy() for b in original]

    # Leave with Esc.
    view = _box_view(original)
    view.redo_stack.append(redo_entry)
    _start_box_move(view, corners)
    press_key(view, QtCore.Qt.Key_Escape)
    assert view.undo_stack == []
    assert len(view.redo_stack) == 1

    # Leave with M.
    _start_box_move(view, corners)
    press_key(view, QtCore.Qt.Key_M)
    assert view.undo_stack == []

    # Leave with a click.
    _start_box_move(view, corners)
    press_at_scene(view, 150, 150)
    release_at_scene(view, 150, 150)
    assert view.moving_active is False
    assert view.undo_stack == []
    assert len(view.redo_stack) == 1

    # A real move is recorded once and drops the redo history.
    _start_box_move(view, corners)
    move_to_scene(view, 170, 170)
    press_key(view, QtCore.Qt.Key_M)
    assert len(view.undo_stack) == 1
    assert view.redo_stack == []


def test_box_m_leaves_move_mode_with_empty_selection():
    """M exits move mode even after the selection has emptied."""
    view = _box_view([box_contour(100, 100, 160, 160)])
    _start_box_move(view, [(0, 0)])
    view.selected_points.clear()

    press_key(view, QtCore.Qt.Key_M)
    assert view.moving_active is False
    assert view.current_mode == "Selection"


def test_box_pans_while_placing_second_corner():
    """Right-drag pans the view between the first and second corner clicks."""
    view = _box_view([])
    press_key(view, QtCore.Qt.Key_C)
    press_at_scene(view, 50, 50)
    assert view.first_corner is not None

    h_bar, v_bar = view.horizontalScrollBar(), view.verticalScrollBar()
    assert h_bar.maximum() > h_bar.minimum(), "the padded scene must be scrollable"
    before = (h_bar.value(), v_bar.value())

    start = QtCore.QPoint(200, 200)
    end = QtCore.QPoint(140, 150)
    _right_button(view, QtCore.QEvent.MouseButtonPress, start)
    _right_button(view, QtCore.QEvent.MouseMove, end)
    _right_button(view, QtCore.QEvent.MouseButtonRelease, end)

    assert (h_bar.value(), v_bar.value()) == (before[0] + 60, before[1] + 50)

    # The preview still runs from the first corner to the point under the cursor.
    under_cursor = view.mapToScene(end)
    rect = view.rect_item.rect()
    corners = [rect.topLeft(), rect.topRight(), rect.bottomLeft(), rect.bottomRight()]
    assert any(corner == under_cursor for corner in corners)
    assert view.creating_box is True and view.first_corner is not None


# ---------------------------------------------------------------------------
# Contour editor
# ---------------------------------------------------------------------------


def _place_points(view, points):
    for x, y in points:
        press_at_scene(view, x, y)
        release_at_scene(view, x, y)


def _close_at(view, points):
    """Place points and click the first one again to close the polygon."""
    _place_points(view, points)
    move_to_scene(view, *points[0])
    press_at_scene(view, *points[0])
    release_at_scene(view, *points[0])


TRIANGLE = [(20, 20), (120, 20), (120, 120)]
SECOND = [(150, 150), (180, 150), (180, 180)]


@pytest.mark.parametrize("route", ["esc", "c", "finish", "navigate"])
@pytest.mark.parametrize(
    "closed, unfinished, expected_sizes",
    [
        ([], [], []),
        ([], SECOND[:2], []),
        ([], SECOND, [3]),
        ([TRIANGLE], [], [3]),
        ([TRIANGLE], SECOND[:1], [3]),
        ([TRIANGLE], SECOND, [3, 3]),
    ],
)
def test_contour_unfinished_shape_rule(route, closed, unfinished, expected_sizes):
    """Esc, C, Finish and navigation all keep 3+ point shapes and drop the rest."""
    images = {
        "a.png": np.zeros((200, 200, 3), np.uint8),
        "b.png": np.zeros((200, 200, 3), np.uint8),
    }
    shell = MultiImageContourEditor(images, DummyLoop())
    view = shell.editor_view
    view.resize(400, 400)

    press_key(view, QtCore.Qt.Key_C)
    for points in closed:
        _close_at(view, points)
    _place_points(view, unfinished)

    if route == "esc":
        press_key(view, QtCore.Qt.Key_Escape)
        assert view.creating_contour is False
    elif route == "c":
        press_key(view, QtCore.Qt.Key_C)
        assert view.creating_contour is False
    elif route == "finish":
        shell.finish_editing()
    else:
        shell.change_image(1)
        assert shell.editor_view.creating_contour is False

    saved = shell.get_results()["a.png"]
    assert [len(c) for c in saved] == expected_sizes


def test_contour_mode_entry_keeps_redo_history():
    """Entering S, M, R or C and pressing Esc leaves redo history intact."""
    image = np.zeros((200, 200, 3), np.uint8)
    view = ContourEditorView(image, [square_contour(40, 40, 50)], 2)
    view.resize(400, 400)
    view.show()

    all_points = {(0, i) for i in range(4)}
    view.selected_points = set(all_points)
    press_key(view, QtCore.Qt.Key_D)
    assert view.contours == []
    press_key(view, QtCore.Qt.Key_Z, CTRL)
    assert len(view.contours) == 1
    assert len(view.redo_stack) == 1

    for key in (QtCore.Qt.Key_S, QtCore.Qt.Key_M, QtCore.Qt.Key_R, QtCore.Qt.Key_C):
        view.selected_points = set(all_points)
        press_key(view, key)
        assert view.current_mode != "Selection"
        press_key(view, QtCore.Qt.Key_Escape)
        assert view.current_mode == "Selection"
        assert len(view.redo_stack) == 1, f"key {key} discarded redo history"

    press_key(view, QtCore.Qt.Key_Y, CTRL)
    assert view.contours == []

    # A committed edit still drops redo history.
    press_key(view, QtCore.Qt.Key_Z, CTRL)
    assert len(view.redo_stack) == 1
    view.selected_points = set(all_points)
    press_key(view, QtCore.Qt.Key_M)
    view.move_start_mouse_pos = QtCore.QPointF(60, 60)
    move_to_scene(view, 80, 80)
    press_at_scene(view, 100, 100)
    release_at_scene(view, 100, 100)
    assert view.moving_active is False
    assert view.redo_stack == []


# ---------------------------------------------------------------------------
# Redraws
# ---------------------------------------------------------------------------


def _pixmap_key(view):
    return view.pixmap_item.pixmap().cacheKey()


def test_box_mouse_moves_do_not_rebuild_pixmap():
    """Moves redraw only the overlay; loading another image rebuilds the pixmap."""
    images = {
        "a.png": np.zeros((300, 300, 3), np.uint8),
        "b.png": np.full((300, 300, 3), 80, np.uint8),
    }
    initial = {
        "a.png": [box_contour(50, 50, 100, 100), box_contour(150, 150, 200, 200)]
    }
    shell = MultiImageBoxEditor(images, DummyLoop(), initial_boxes=initial)
    view = shell.editor_view
    key = _pixmap_key(view)
    untouched = view.box_items[1]

    view.selected_points = {(0, i) for i in range(4)}
    press_key(view, QtCore.Qt.Key_M)
    view.move_start_mouse_pos = QtCore.QPointF(75, 75)
    for step in range(5):
        move_to_scene(view, 80 + step * 5, 80 + step * 5)
    press_key(view, QtCore.Qt.Key_M)

    assert _pixmap_key(view) == key
    # The box that did not move keeps its scene item.
    assert view.box_items[1] is untouched

    shell.change_image(1)
    assert _pixmap_key(view) != key


def test_contour_mouse_moves_do_not_rebuild_pixmap():
    """Moves redraw only the overlay; loading another image rebuilds the pixmap."""
    images = {
        "a.png": np.zeros((300, 300, 3), np.uint8),
        "b.png": np.full((300, 300, 3), 80, np.uint8),
    }
    detected = {"a.png": [square_contour(40, 40), square_contour(150, 150)]}
    shell = MultiImageContourEditor(images, DummyLoop(), detected_contours=detected)
    view = shell.editor_view
    view.resize(400, 400)
    key = _pixmap_key(view)
    untouched = view.contour_items[1]

    for step in range(5):
        move_to_scene(view, 20 + step * 10, 30)

    view.selected_points = {(0, i) for i in range(4)}
    press_key(view, QtCore.Qt.Key_M)
    view.move_start_mouse_pos = QtCore.QPointF(60, 60)
    for step in range(5):
        move_to_scene(view, 65 + step * 5, 65 + step * 5)

    assert _pixmap_key(view) == key
    assert view.contour_items[1] is untouched

    shell.change_image(1)
    assert _pixmap_key(view) != key


def _render(scene, rect):
    image = QtGui.QImage(
        int(rect.width()), int(rect.height()), QtGui.QImage.Format_RGB32
    )
    image.fill(0)
    painter = QtGui.QPainter(image)
    scene.render(painter, QtCore.QRectF(image.rect()), rect)
    painter.end()
    return image


def test_incremental_redraw_matches_full_redraw():
    """Reusing unchanged overlay items draws the same picture as a fresh editor."""
    rect = QtCore.QRectF(0, 0, 300, 300)
    image = np.full((300, 300, 3), 40, np.uint8)

    contours = [
        square_contour(20, 20),
        square_contour(100, 100),
        square_contour(180, 60),
    ]
    view = ContourEditorView(image, [c.copy() for c in contours], 2)
    view.resize(400, 400)
    view.selected_points = {(1, 0), (1, 1)}
    press_key(view, QtCore.Qt.Key_M)
    view.move_start_mouse_pos = QtCore.QPointF(100, 100)
    for step in range(4):
        move_to_scene(view, 110 + step * 7, 104 + step * 3)
    fresh = ContourEditorView(image, [c.copy() for c in view.contours], 2)
    fresh.selected_points = set(view.selected_points)
    fresh.update_display()
    assert _render(view.scene, rect) == _render(fresh.scene, rect)

    boxes = [box_contour(20, 20, 80, 80), box_contour(100, 100, 160, 160)]
    box_view = _box_view(boxes)
    box_view.selected_points = {(1, 2)}
    press_key(box_view, QtCore.Qt.Key_M)
    box_view.move_start_mouse_pos = QtCore.QPointF(160, 160)
    for step in range(4):
        move_to_scene(box_view, 170 + step * 6, 165 + step * 4)
    fresh_box = BoundingBoxEditorView(image, boxes=box_view.boxes, line_thickness=2)
    fresh_box.image = box_view.image
    fresh_box.selected_points = set(box_view.selected_points)
    fresh_box.update_display()
    assert _render(box_view.scene, rect) == _render(fresh_box.scene, rect)
