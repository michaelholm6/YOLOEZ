# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Michael Holm
# Developed at Purdue University

import sys
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
import cv2
import utils
from PyQt5.QtGui import QPolygonF
from PyQt5.QtCore import QPointF, Qt


def _same_contours(a, b):
    """True when two contour lists hold the same contours in the same order."""
    return len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))


class ContourEditorView(QtWidgets.QGraphicsView):
    """Interactive polygon/contour editor backed by a QGraphicsScene.

    Supports lasso selection, creation (click or freehand), deletion, move, scale, rotate, and union.
    """

    def __init__(
        self,
        image,
        contours,
        line_thickness,
        current_image_path=None,
        aois_dict=None,
        detected_contours=None,
        parent=None,
    ):
        """Initialize the editor with an image and optional pre-existing contours.

        Args:
            image: BGR numpy array.
            contours: List of (N,1,2) int32 numpy arrays to start with (may be empty).
            line_thickness: Pixel width for contour lines and point handles.
            current_image_path: Key used to look up AOI polygons from aois_dict.
            aois_dict: Optional {image_path: [(x,y)...]} restricting where new points can be placed.
            detected_contours: Bootstrap contours used only when contours is empty.
            parent: Optional Qt parent widget.
        """
        super().__init__(parent)
        self.image = image
        self.selected_points = set()
        self.scaling_active = False
        self.redo_stack = []
        self.contour_creation_undo_stack = None
        self.mouse_pos = None
        self.scaling_initial_distance = None
        self.contours_original_for_scaling = None
        self.contour_creation_redo_stack = None
        self.moving_active = False
        self.move_start_mouse_pos = None
        self.contours_original_for_move = None
        self.scaling_reference = {}
        self.rotating_active = False
        self.freehand_drawing = False
        self.last_freehand_point = None
        self.freehand_min_dist = 10
        self.rotation_reference = {}
        self.rotation_start_angle = None
        self.contours_original_for_rotation = None
        self.creating_contour = False
        self.hovering_start_point = False
        self.start_point_radius = 10
        self.new_contour_points = []
        self.currently_creating_contour = False
        self.contour_items = []  # QGraphicsPathItem
        self.point_items = []
        # One (signature, path_item, point_items) entry per contour, used to
        # skip recreating items for contours that have not changed.
        self._item_groups = []
        self.current_mode = "Selection"
        self.line_thickness = line_thickness
        self.current_image_path = current_image_path
        self.aois_dict = aois_dict if aois_dict is not None else {}

        if detected_contours is not None and len(contours) == 0:
            contours = [c.copy() for c in detected_contours]

        self.contours = [c.copy() for c in contours]

        self.scene = QtWidgets.QGraphicsScene(self)
        self.pixmap_item = QtWidgets.QGraphicsPixmapItem()
        # The image array the pixmap was last built from.  Converting a large
        # image is far slower than redrawing the overlay, so the pixmap is only
        # rebuilt when this no longer matches self.image.
        self._pixmap_source = None
        self.scene.addItem(self.pixmap_item)
        self.setScene(self.scene)
        self.lasso_points = []
        self.lasso_item = None

        self.setRenderHint(QtGui.QPainter.Antialiasing)
        self.setDragMode(QtWidgets.QGraphicsView.NoDrag)
        self.setMouseTracking(True)
        self.pan_active = False
        self.last_mouse_pos = None
        self.undo_stack = []

        self.drawing = False
        self.initial_fit_done = False
        # Once the user zooms, their scale is theirs to keep: a resize then
        # shows more or less of the scene instead of refitting under them.
        self.user_zoomed = False
        self.horizontalScrollBar().valueChanged.connect(self.viewport().update)
        self.verticalScrollBar().valueChanged.connect(self.viewport().update)

        # Fitting is deferred to the event loop so the viewport has its final size.
        self.update_display()
        QtCore.QTimer.singleShot(0, self._initial_center_and_fit)

    def _clear_redo(self):
        """Discard the redo stack (called whenever a new undoable action is performed)."""
        self.redo_stack.clear()

    def _record_creation_state(self):
        """Save the in-progress points so Ctrl+Z in creation mode can step back to them."""
        if self.contour_creation_undo_stack is None:
            return
        if not self.contour_creation_undo_stack:
            self.contour_creation_undo_stack.append([])
        self.contour_creation_undo_stack[-1].append(self.new_contour_points.copy())
        self.contour_creation_redo_stack.clear()

    def _close_current_contour(self):
        """Close the contour in progress, keep it, and start a new empty one.

        The closed state is pushed onto undo_stack.  Undoing the close inside
        creation mode pops that snapshot, and redoing it comes back through
        this method, so the redo pushes the same snapshot again.
        """
        if not self.contours:
            self.contours.append(np.empty((0, 1, 2), dtype=np.int32))
        self.contours[-1] = np.array(self.new_contour_points, dtype=np.int32).reshape(
            (-1, 1, 2)
        )
        self.new_contour_points.clear()
        self.currently_creating_contour = False
        self.hovering_start_point = False

        self.undo_stack.append([c.copy() for c in self.contours])
        self._clear_redo()

        # One creation stack frame per contour: a second frame here would have
        # no contour behind it and would swallow a later undo press.
        self.contours.append(np.empty((0, 1, 2), dtype=np.int32))
        if self.contour_creation_undo_stack is not None:
            self.contour_creation_undo_stack.append([])

    def exit_creation_mode(self):
        """Leave contour creation, keeping or discarding the contour in progress.

        A contour in progress with 3 or more points is closed and kept, as if
        its start point had been clicked; one with fewer points cannot form a
        polygon and is discarded.  Esc, C, Finish and image navigation all end
        creation here, so no empty or 1-2 point contour reaches the results.
        """
        if not self.creating_contour:
            return

        if len(self.new_contour_points) >= 3:
            self._close_current_contour()

        self.creating_contour = False
        self.currently_creating_contour = False
        self.hovering_start_point = False
        self.freehand_drawing = False
        self.last_freehand_point = None
        self.new_contour_points = []
        self.contour_creation_undo_stack = None
        self.contour_creation_redo_stack = None
        self.current_mode = "Selection"

        # The last slot, which held the contour in progress, now has fewer
        # than 3 points and is dropped here.
        self.remove_small_contours()

    def _commit_transform(self):
        """End an active scale, move or rotate, keeping the transformed contours.

        The pre-transform contours go on the undo stack, and redo history is
        dropped, only when the contours actually changed.  Entering a mode and
        leaving it without moving the mouse leaves both stacks untouched.
        """
        if self.scaling_active:
            original = self.contours_original_for_scaling
        elif self.moving_active:
            original = self.contours_original_for_move
        elif self.rotating_active:
            original = self.contours_original_for_rotation
        else:
            original = None

        if original is not None and not _same_contours(original, self.contours):
            self.undo_stack.append([c.copy() for c in original])
            self._clear_redo()

        self.scaling_active = False
        self.moving_active = False
        self.rotating_active = False
        self.mouse_pos = None
        self.scaling_reference = {}
        self.rotation_reference = {}
        self.contours_original_for_scaling = None
        self.contours_original_for_move = None
        self.contours_original_for_rotation = None
        self.move_start_mouse_pos = None
        self.rotation_start_angle = None
        self.current_mode = "Selection"

    def _initial_center_and_fit(self):
        """Center the pixmap in the view and scale to fit the window."""
        if self.pixmap_item.pixmap().isNull():
            return

        self.resetTransform()
        self.fitInView(self.pixmap_item, QtCore.Qt.KeepAspectRatio)
        self.centerOn(self.pixmap_item)

        # Pad the scene rect so the view can pan well past the image edges.
        padding = 5000
        pixmap_rect = self.pixmap_item.boundingRect()
        big_rect = pixmap_rect.adjusted(-padding, -padding, padding, padding)
        self.scene.setSceneRect(big_rect)

        self.initial_fit_done = True

    def clamp_to_image(self, x, y):
        """Clamp coordinates to stay within the image."""
        h, w = self.image.shape[:2]
        x_c = int(min(max(0, round(x)), w - 1))
        y_c = int(min(max(0, round(y)), h - 1))
        return x_c, y_c

    def _rebuild_contour_items(self):
        """Bring the contour and point handle scene items in line with self.contours.

        A contour's items are recreated only when its points, selected points,
        open or closed state, or start-point highlight differ from what was
        last drawn.  Moving a few contours therefore leaves every other
        contour's items alone, which keeps redraws during drags fast.
        """
        selected_by_contour = {}
        for c_idx, pt_idx in self.selected_points:
            selected_by_contour.setdefault(c_idx, set()).add(pt_idx)

        last = len(self.contours) - 1
        old_groups = self._item_groups
        groups = []
        for c_idx, cnt in enumerate(self.contours):
            is_open = self.creating_contour and c_idx == last
            hover = is_open and self.hovering_start_point and len(cnt) >= 3
            selected = selected_by_contour.get(c_idx, set())
            signature = (
                cnt.shape,
                cnt.dtype.str,
                cnt.tobytes(),
                is_open,
                hover,
                tuple(sorted(selected)),
            )
            if c_idx < len(old_groups):
                if old_groups[c_idx][0] == signature:
                    groups.append(old_groups[c_idx])
                    continue
                self._remove_item_group(old_groups[c_idx])
            groups.append(
                (signature,)
                + self._build_contour_items(c_idx, cnt, is_open, hover, selected)
            )

        for group in old_groups[len(self.contours) :]:
            self._remove_item_group(group)

        self._item_groups = groups
        self.contour_items = [g[1] for g in groups if g[1] is not None]
        self.point_items = [item for g in groups for item in g[2]]

    def _remove_item_group(self, group):
        """Remove one contour's path item and point handles from the scene."""
        _, path_item, point_items = group
        if path_item is not None:
            self.scene.removeItem(path_item)
        for item in point_items:
            self.scene.removeItem(item)

    def _build_contour_items(self, c_idx, cnt, is_open, hover, selected):
        """Add the path item and point handles for one contour to the scene.

        Returns (path_item, point_items); path_item is None for an empty
        contour.  Items sharing a Z value stack in insertion order, so the Z
        value is nudged by the contour index to keep later contours drawn over
        earlier ones however the items were reused.
        """
        if len(cnt) == 0:
            return None, []

        z_offset = c_idx * 1e-6

        path = QtGui.QPainterPath()
        pts = [QtCore.QPointF(x, y) for x, y in cnt.reshape(-1, 2)]
        path.moveTo(pts[0])
        for p in pts[1:]:
            path.lineTo(p)

        if not is_open:
            path.closeSubpath()

        pen = QtGui.QPen(QtGui.QColor(255, 0, 0))
        pen.setWidth(self.line_thickness)
        pen.setCosmetic(True)

        path_item = QtWidgets.QGraphicsPathItem(path)
        path_item.setPen(pen)
        path_item.setZValue(10 + z_offset)
        self.scene.addItem(path_item)

        point_items = []
        for pt_idx, (x, y) in enumerate(cnt.reshape(-1, 2)):
            color = QtGui.QColor(0, 255, 0)

            if hover and pt_idx == 0:
                color = QtGui.QColor(0, 0, 255)

            if pt_idx in selected:
                color = QtGui.QColor(255, 0, 0)

            r = self.line_thickness * 2  # SCREEN pixels

            item = QtWidgets.QGraphicsEllipseItem(-r, -r, 2 * r, 2 * r)
            item.setPos(x, y)

            item.setBrush(QtGui.QBrush(color))
            item.setPen(QtGui.QPen(Qt.NoPen))

            item.setFlag(QtWidgets.QGraphicsItem.ItemIgnoresTransformations)

            item.setZValue(20 + z_offset)

            self.scene.addItem(item)
            point_items.append(item)

        return path_item, point_items

    def _refresh_pixmap(self):
        """Build the background pixmap from self.image."""
        h, w = self.image.shape[:2]
        image = self.image
        # Single-channel images would be misread by the 3-byte-per-pixel stride.
        if image.ndim == 2:
            image = np.repeat(image[:, :, None], 3, axis=2)
        image = np.ascontiguousarray(image)
        qimage = QtGui.QImage(image.data, w, h, 3 * w, QtGui.QImage.Format_BGR888)
        self.pixmap_item.setPixmap(QtGui.QPixmap.fromImage(qimage))
        self._pixmap_source = self.image

    def update_display(self):
        """Redraw the contours and point handles over the image.

        The image pixmap is rebuilt only when self.image is a different array
        from the one last drawn, so redraws during mouse moves touch only the
        overlay items.
        """
        if self._pixmap_source is not self.image:
            self._refresh_pixmap()

        self._rebuild_contour_items()

    def paintEvent(self, event):
        """Draw the scene normally, then overlay the current mode name on the viewport."""
        super().paintEvent(event)

        if self.current_mode:
            painter = QtGui.QPainter(self.viewport())
            painter.setRenderHint(QtGui.QPainter.Antialiasing)

            painter.setPen(QtGui.QPen(QtGui.QColor(255, 0, 0)))
            font = QtGui.QFont("Arial", 20)
            font.setBold(True)
            painter.setFont(font)

            painter.drawText(50, 50, f"Mode: {self.current_mode}")

            painter.end()

    def keyPressEvent(self, event):
        """Route keyboard shortcuts: Ctrl+Z/Y, U (union), D (delete), Escape, S (scale), M (move), R (rotate), C (create)."""
        k = event.key()
        ctrl = event.modifiers() & Qt.ControlModifier

        if ctrl and k == QtCore.Qt.Key_Z:
            if self.creating_contour and self.contour_creation_undo_stack:
                current_stack = self.contour_creation_undo_stack[-1]

                if current_stack:
                    self.contour_creation_redo_stack.append(
                        self.new_contour_points.copy()
                    )

                    self.new_contour_points = current_stack.pop()

                    if self.contours:
                        self.contours.pop()

                    if self.new_contour_points:
                        self.contours.append(
                            np.array(self.new_contour_points, dtype=np.int32).reshape(
                                (-1, 1, 2)
                            )
                        )
                    else:
                        self.contours.append(np.empty((0, 1, 2), dtype=np.int32))

                    self.update_display()

                else:
                    # No point states left for the contour in progress.  Step back
                    # to the previous contour closed during this creation session
                    # and re-open it.  With only one entry on the stack there is
                    # no earlier contour, so there is nothing left to undo.
                    if len(self.contour_creation_undo_stack) < 2:
                        return

                    self.contour_creation_undo_stack.pop()
                    if self.contour_creation_undo_stack[-1]:
                        self.contour_creation_undo_stack[-1].pop()
                    if self.contours:
                        self.contours.pop()
                    if self.contours:
                        self.new_contour_points = (
                            self.contours[-1].reshape(-1, 2).tolist()
                        )
                    self.contour_creation_redo_stack.append("close")
                    if self.undo_stack:
                        self.undo_stack.pop()
                    self.update_display()

                return

            if (
                not self.creating_contour
                and not self.scaling_active
                and not self.moving_active
                and not self.rotating_active
            ):
                if self.undo_stack:
                    current = [c.copy() for c in self.contours]

                    # Save redo once, even if several snapshots are popped below.
                    self.redo_stack.append(current)

                    # Skip snapshots that are identical to the current state;
                    # some mode toggles record one without changing anything.
                    while self.undo_stack:
                        prev = self.undo_stack.pop()
                        self.contours = prev
                        if not _same_contours(prev, current):
                            break

                    self.selected_points.clear()
                    self.update_display()

        elif ctrl and k == QtCore.Qt.Key_Y:
            if self.creating_contour and self.contour_creation_redo_stack:
                if not self.contour_creation_undo_stack:
                    self.contour_creation_undo_stack.append([])
                self.contour_creation_undo_stack[-1].append(
                    self.new_contour_points.copy()
                )

                redo_item = self.contour_creation_redo_stack.pop()

                if redo_item == "close":
                    # The same method as the original close, so the redo
                    # pushes the snapshot that undoing the close popped.
                    self._close_current_contour()

                else:
                    self.new_contour_points = redo_item.copy()
                    if self.contours:
                        self.contours[-1] = np.array(
                            self.new_contour_points, dtype=np.int32
                        ).reshape((-1, 1, 2))
                    else:
                        self.contours.append(
                            np.array(self.new_contour_points, dtype=np.int32).reshape(
                                (-1, 1, 2)
                            )
                        )

                self.update_display()
                return

            if (
                not self.creating_contour
                and not self.scaling_active
                and not self.moving_active
                and not self.rotating_active
            ):
                if self.redo_stack:
                    self.undo_stack.append([c.copy() for c in self.contours])

                    self.contours = self.redo_stack.pop()
                    self.selected_points.clear()
                    self.update_display()

        elif k == QtCore.Qt.Key_U:
            if (
                not self.creating_contour
                and not self.scaling_active
                and not self.moving_active
                and not self.rotating_active
                and len({c for c, _ in self.selected_points}) >= 2
            ):
                self.union_selected_contours()
                self.remove_small_contours()
                self.update_display()

        elif k == QtCore.Qt.Key_D:
            if (
                not self.creating_contour
                and not self.scaling_active
                and not self.moving_active
                and not self.rotating_active
            ):
                self.delete_selected_points()
                self.remove_small_contours()
                self.update_display()

        elif k == QtCore.Qt.Key_Escape:

            if self.creating_contour:
                self.exit_creation_mode()
                self.viewport().update()
                self.update_display()
                return

            if self.scaling_active:
                self.scaling_active = False
                self.mouse_pos = None
                self.scaling_reference = {}
                self.contours = [c.copy() for c in self.contours_original_for_scaling]
                self.current_mode = "Selection"
                self.update_display()
                return

            if self.rotating_active:
                self.rotating_active = False
                self.mouse_pos = None
                self.rotation_reference = {}
                self.contours = [c.copy() for c in self.contours_original_for_rotation]
                self.rotation_start_angle = None
                self.current_mode = "Selection"
                self.update_display()
                return

            if self.moving_active:
                self.moving_active = False
                self.move_start_mouse_pos = None
                self.contours = [c.copy() for c in self.contours_original_for_move]
                self.current_mode = "Selection"
                self.update_display()
                return

            if self.drawing:
                self.drawing = False
                self.lasso_points = []
                if self.lasso_item:
                    self.scene.removeItem(self.lasso_item)
                    self.lasso_item = None
                self.viewport().update()
                return

            return

        elif k == QtCore.Qt.Key_S:
            if (
                not self.creating_contour
                and not self.moving_active
                and not self.rotating_active
            ):
                # Leaving the mode never depends on the selection, so S always
                # gets the user out.
                if self.scaling_active:
                    self._commit_transform()
                    self.viewport().update()
                elif self.selected_points:
                    self.scaling_active = True
                    self.current_mode = "Scaling"
                    self.viewport().update()
                    cursor_pos = QtGui.QCursor.pos()
                    local_pos = self.mapFromGlobal(cursor_pos)
                    self.mouse_pos = self.mapToScene(local_pos)

                    self.scaling_reference = {}
                    self.contours_original_for_scaling = [
                        c.copy() for c in self.contours
                    ]

                    for c_idx, cnt in enumerate(self.contours):
                        for pt_idx, pt in enumerate(cnt):
                            if (c_idx, pt_idx) in self.selected_points:
                                self.scaling_reference[(c_idx, pt_idx)] = tuple(pt[0])

                    # Record initial distance from image center
                    img_center = QtCore.QPointF(
                        self.image.shape[1] / 2, self.image.shape[0] / 2
                    )
                    mouse_vec = np.array(
                        [
                            self.mouse_pos.x() - img_center.x(),
                            self.mouse_pos.y() - img_center.y(),
                        ]
                    )
                    self.scaling_initial_distance = np.linalg.norm(mouse_vec)

                self.update_display()

        elif k == QtCore.Qt.Key_M:
            if (
                not self.creating_contour
                and not self.scaling_active
                and not self.rotating_active
            ):
                if self.moving_active:
                    self._commit_transform()
                    self.viewport().update()
                elif self.selected_points:
                    self.moving_active = True
                    self.current_mode = "Moving"
                    self.viewport().update()
                    cursor_pos = QtGui.QCursor.pos()
                    local_pos = self.mapFromGlobal(cursor_pos)
                    self.move_start_mouse_pos = self.mapToScene(local_pos)
                    self.contours_original_for_move = [c.copy() for c in self.contours]
                self.update_display()

        elif k == QtCore.Qt.Key_R:
            if (
                not self.creating_contour
                and not self.scaling_active
                and not self.moving_active
            ):
                if self.rotating_active:
                    self._commit_transform()
                    self.viewport().update()
                elif self.selected_points:
                    self.rotating_active = True
                    self.current_mode = "Rotating"
                    self.viewport().update()
                    cursor_pos = QtGui.QCursor.pos()
                    local_pos = self.mapFromGlobal(cursor_pos)
                    self.mouse_pos = self.mapToScene(local_pos)
                    self.rotation_reference = {}
                    self.contours_original_for_rotation = [
                        c.copy() for c in self.contours
                    ]

                    img_center = QtCore.QPointF(
                        self.image.shape[1] / 2, self.image.shape[0] / 2
                    )
                    start_vec = np.array(
                        [
                            self.mouse_pos.x() - img_center.x(),
                            self.mouse_pos.y() - img_center.y(),
                        ]
                    )
                    self.rotation_start_angle = np.arctan2(start_vec[1], start_vec[0])

                    for c_idx, cnt in enumerate(self.contours):
                        for pt_idx, pt in enumerate(cnt):
                            if (c_idx, pt_idx) in self.selected_points:
                                self.rotation_reference[(c_idx, pt_idx)] = tuple(pt[0])
                self.update_display()

        elif k == QtCore.Qt.Key_C:
            if self.creating_contour:
                self.exit_creation_mode()
                self.viewport().update()
                self.update_display()
            else:
                self.current_mode = "Contour Creation"
                self.viewport().update()
                # Redo history survives until a contour is actually closed, so
                # entering and leaving creation mode keeps it intact.
                self.undo_stack.append([c.copy() for c in self.contours])

                self.creating_contour = True
                self.currently_creating_contour = False
                self.new_contour_points = []
                self.contour_creation_undo_stack = [[]]
                self.contour_creation_redo_stack = []

                self.contours.append(np.empty((0, 1, 2), dtype=np.int32))
                self.update_display()

        else:
            super().keyPressEvent(event)

    def mousePressEvent(self, event):
        """Left-click: start lasso, add contour point, or close polygon.  Right-click: start panning."""
        if event.button() == QtCore.Qt.LeftButton:
            # Outside creation mode a left click commits any active scale, move, or rotate.
            if not self.creating_contour:
                self._commit_transform()
                self.currently_creating_contour = False
                self.viewport().update()

            if (
                not self.creating_contour
                and not self.scaling_active
                and not self.moving_active
                and not self.rotating_active
            ):
                self.drawing = True
                self.lasso_points = [self.mapToScene(event.pos())]

            if self.lasso_item:
                self.scene.removeItem(self.lasso_item)
                self.lasso_item = None

            if self.creating_contour:
                scene_pos = self.mapToScene(event.pos())
                x, y = int(scene_pos.x()), int(scene_pos.y())
                x, y = self.clamp_to_image(x, y)
                self.freehand_drawing = True
                self.last_freehand_point = (x, y)
                self.currently_creating_contour = True

                # Clicking the start point closes the polygon.
                if self.hovering_start_point and len(self.new_contour_points) >= 3:
                    self._record_creation_state()
                    self._close_current_contour()
                    self.update_display()
                    return

                # aois_dict maps an image to a LIST of polygons, so build one
                # QPolygonF per polygon and accept a point inside any of them.
                aoi_polygons = [
                    QPolygonF([QPointF(px, py) for px, py in poly])
                    for poly in self.aois_dict.get(self.current_image_path, [])
                    if len(poly) >= 3
                ]

                if not aoi_polygons or any(
                    poly.containsPoint(QPointF(x, y), QtCore.Qt.OddEvenFill)
                    for poly in aoi_polygons
                ):
                    self._record_creation_state()
                    self.new_contour_points.append((x, y))
                    if not self.contours:
                        self.contours.append(np.empty((0, 1, 2), dtype=np.int32))

                    self.contours[-1] = np.array(
                        self.new_contour_points, dtype=np.int32
                    ).reshape((-1, 1, 2))
                else:
                    print("Contour point outside AOI; ignoring")

                self.update_display()

        elif event.button() == QtCore.Qt.RightButton:
            self.pan_active = True
            self.last_mouse_pos = event.pos()
            self.setCursor(QtCore.Qt.ClosedHandCursor)

        super().mousePressEvent(event)

    def move_selected_points(self):
        """Translate selected contour points by the delta between the move start and current mouse position."""
        if (
            not self.selected_points
            or self.move_start_mouse_pos is None
            or self.mouse_pos is None
        ):
            return

        dx = self.mouse_pos.x() - self.move_start_mouse_pos.x()
        dy = self.mouse_pos.y() - self.move_start_mouse_pos.y()

        # Reset contours to original snapshot to avoid cumulative translation
        self.contours = [c.copy() for c in self.contours_original_for_move]

        for c_idx, cnt in enumerate(self.contours):
            for pt_idx, pt in enumerate(cnt):
                if (c_idx, pt_idx) in self.selected_points:
                    x, y = pt[0]
                    new_x, new_y = self.clamp_to_image(x + dx, y + dy)
                    cnt[pt_idx][0] = [new_x, new_y]

    def mouseMoveEvent(self, event):
        """Handle freehand drawing, lasso update, panning, and active operation updates.

        The contour overlay is redrawn only when this move changes it: a new
        freehand point, a scale, move or rotate step, or the start point
        turning blue or green as the cursor enters or leaves it.
        """
        was_hovering = self.hovering_start_point
        self.hovering_start_point = False
        self.mouse_pos = self.mapToScene(event.pos())

        if self.creating_contour and self.new_contour_points:
            scene_pos = self.mapToScene(event.pos())
            mx, my = int(scene_pos.x()), int(scene_pos.y())
            mx, my = self.clamp_to_image(mx, my)

            sx, sy = self.new_contour_points[0]
            dist = np.hypot(mx - sx, my - sy)

            if dist <= self.start_point_radius and len(self.new_contour_points) >= 3:
                self.hovering_start_point = True

        redraw = self.hovering_start_point != was_hovering

        if self.creating_contour and self.freehand_drawing:
            scene_pos = self.mapToScene(event.pos())
            x, y = int(scene_pos.x()), int(scene_pos.y())
            x, y = self.clamp_to_image(x, y)

            if self.last_freehand_point is not None:
                lx, ly = self.last_freehand_point
                dist = np.hypot(x - lx, y - ly)

                if dist >= self.freehand_min_dist:
                    self.last_freehand_point = (x, y)

                    self._record_creation_state()
                    self.new_contour_points.append((x, y))
                    if not self.contours:
                        self.contours.append(np.empty((0, 1, 2), dtype=np.int32))

                    self.contours[-1] = np.array(
                        self.new_contour_points, dtype=np.int32
                    ).reshape((-1, 1, 2))
                    redraw = True

            if redraw:
                self.update_display()
            return

        if self.drawing:
            self.lasso_points.append(self.mouse_pos)
            polygon = QtGui.QPolygonF(self.lasso_points)
            if self.lasso_item:
                self.lasso_item.setPolygon(polygon)
            else:
                pen = QtGui.QPen(QtGui.QColor("red"))
                pen.setWidth(self.line_thickness)
                pen.setCosmetic(True)
                self.lasso_item = self.scene.addPolygon(polygon, pen)
        elif self.pan_active:
            delta = event.pos() - self.last_mouse_pos
            self.last_mouse_pos = event.pos()
            self.horizontalScrollBar().setValue(
                self.horizontalScrollBar().value() - delta.x()
            )
            self.verticalScrollBar().setValue(
                self.verticalScrollBar().value() - delta.y()
            )
            self.viewport().update()
        elif self.scaling_active:
            self.scale_selected_points()
            redraw = True
        elif self.moving_active:
            self.move_selected_points()
            redraw = True
        elif self.rotating_active:
            self.rotate_selected_points()
            redraw = True
        if redraw:
            self.update_display()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        """Finalize freehand drawing or lasso selection on left release; end panning on right release."""
        if (
            self.creating_contour
            and self.freehand_drawing
            and event.button() == QtCore.Qt.LeftButton
        ):
            self.freehand_drawing = False

            if self.hovering_start_point and len(self.new_contour_points) >= 3:
                self._record_creation_state()
                self._close_current_contour()

            self.last_freehand_point = None
            self.update_display()
            return

        if self.drawing and event.button() == QtCore.Qt.LeftButton:
            self.drawing = False

            # If fewer than 3 points, treat it as a click: deselect all
            if len(self.lasso_points) < 3:
                self.selected_points.clear()
            else:
                polygon = QtGui.QPolygonF(self.lasso_points)
                self.select_points_in_polygon(polygon)

            if self.lasso_item:
                self.scene.removeItem(self.lasso_item)
                self.lasso_item = None

            self.update_display()

        elif event.button() == QtCore.Qt.RightButton:
            self.pan_active = False
            self.setCursor(QtCore.Qt.ArrowCursor)

        super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        """Zoom in or out on mouse wheel scroll."""
        delta = event.angleDelta().y()
        # A purely horizontal scroll has no vertical delta and must not zoom.
        if delta == 0:
            return
        zoom_factor = 1.2 if delta > 0 else 1 / 1.2
        self.user_zoomed = True
        self.scale(zoom_factor, zoom_factor)

    def resizeEvent(self, event):
        """Keep the image fitted when the window changes size.

        Without this the view keeps the scale it was given when the window was
        first shown, so maximizing or moving to a larger monitor leaves the
        image at its old on-screen size in the corner of a bigger viewport.
        """
        super().resizeEvent(event)
        if not self.initial_fit_done or self.user_zoomed:
            return
        if self.pixmap_item.pixmap().isNull():
            return
        self.fitInView(self.pixmap_item, QtCore.Qt.KeepAspectRatio)
        self.centerOn(self.pixmap_item)

    def select_points_in_polygon(self, polygon):
        """Replace the selection set with all contour points that fall inside the lasso polygon."""
        self.selected_points.clear()
        for c_idx, cnt in enumerate(self.contours):
            for pt_idx, pt in enumerate(cnt):
                x, y = pt[0]
                pointf = QtCore.QPointF(x, y)
                if polygon.containsPoint(pointf, QtCore.Qt.OddEvenFill):
                    self.selected_points.add((c_idx, pt_idx))

    def get_edited_contours(self):
        """Return the current list of contour arrays."""
        return self.contours

    def delete_selected_points(self):
        """Remove all selected points from their contours and push an undo state."""
        new_contours = []
        for c_idx, cnt in enumerate(self.contours):
            new_cnt = []
            for pt_idx, pt in enumerate(cnt):
                if (c_idx, pt_idx) not in self.selected_points:
                    new_cnt.append(pt)
            if new_cnt:
                new_contours.append(np.array(new_cnt, dtype=np.int32))
        self.undo_stack.append([c.copy() for c in self.contours])
        self._clear_redo()
        self.contours = new_contours
        self.selected_points.clear()

    def remove_small_contours(self):
        """
        Automatically remove any contour with fewer than 3 points.
        Only runs when NOT creating a contour.
        """
        if self.creating_contour or self.currently_creating_contour:
            return

        self.contours = [cnt for cnt in self.contours if len(cnt) >= 3]

    def rotate_selected_points(self):
        """Rotate selected points around their contour's centroid by the angle delta from the start mouse position."""
        if (
            not self.rotation_reference
            or self.mouse_pos is None
            or self.rotation_start_angle is None
        ):
            return

        img_center = QtCore.QPointF(self.image.shape[1] / 2, self.image.shape[0] / 2)
        current_vec = np.array(
            [self.mouse_pos.x() - img_center.x(), self.mouse_pos.y() - img_center.y()]
        )
        current_angle = np.arctan2(current_vec[1], current_vec[0])

        angle_delta = current_angle - self.rotation_start_angle

        for (c_idx, pt_idx), orig_pt in self.rotation_reference.items():
            cnt = self.contours_original_for_rotation[c_idx]

            M = cv2.moments(cnt)
            if M["m00"] == 0:
                continue
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]

            ox, oy = orig_pt
            dx, dy = ox - cx, oy - cy
            radius = np.sqrt(dx**2 + dy**2)
            original_angle = np.arctan2(dy, dx)
            new_angle = original_angle + angle_delta

            new_x = cx + radius * np.cos(new_angle)
            new_y = cy + radius * np.sin(new_angle)
            new_x, new_y = self.clamp_to_image(new_x, new_y)

            self.contours[c_idx][pt_idx][0] = [int(new_x), int(new_y)]

    def union_selected_contours(self):
        """Merge all contours that have at least one selected point into a single union contour using pixel masks."""
        selected_contour_indices = {c_idx for (c_idx, _) in self.selected_points}

        if len(selected_contour_indices) < 2:
            return

        self.undo_stack.append([c.copy() for c in self.contours])
        self._clear_redo()

        h, w = self.image.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)

        for c_idx in selected_contour_indices:
            cv2.drawContours(mask, self.contours, c_idx, 255, thickness=cv2.FILLED)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return

        # Overlapping selections collapse into one contour; selections that do
        # not touch stay as separate contours rather than being discarded.
        union_contours = [cnt for cnt in contours if len(cnt) >= 3]
        if not union_contours:
            return

        new_contours = []
        for i, cnt in enumerate(self.contours):
            if i not in selected_contour_indices:
                new_contours.append(cnt)

        new_contours.extend(union_contours)

        self.contours = new_contours
        self.selected_points.clear()
        self.update_display()

    def scale_selected_points(self):
        """Scale selected points outward or inward from their contour centroid based on the mouse distance ratio."""
        if (
            not self.selected_points
            or self.mouse_pos is None
            or not self.scaling_initial_distance
        ):
            return

        img_center = QtCore.QPointF(self.image.shape[1] / 2, self.image.shape[0] / 2)
        mouse_vec = np.array(
            [self.mouse_pos.x() - img_center.x(), self.mouse_pos.y() - img_center.y()]
        )
        current_distance = np.linalg.norm(mouse_vec)

        # Relative scaling factor from initial mouse distance
        new_scale = current_distance / self.scaling_initial_distance

        for c_idx, pt_idx in self.scaling_reference:
            cnt_orig = self.contours_original_for_scaling[c_idx]
            cnt = self.contours[c_idx]

            M = cv2.moments(cnt_orig)
            if M["m00"] == 0:
                continue
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]

            ox, oy = cnt_orig[pt_idx][0]
            dx, dy = ox - cx, oy - cy
            new_x = int(cx + dx * new_scale)
            new_y = int(cy + dy * new_scale)
            new_x, new_y = self.clamp_to_image(new_x, new_y)
            cnt[pt_idx][0] = [new_x, new_y]


class MultiImageContourEditor(QtWidgets.QWidget):
    """Multi-image shell around ContourEditorView that handles navigation, persistence, and the Finish button."""

    def __init__(self, image_dict, loop, line_thickness=2, detected_contours=None):
        """Args:
        image_dict: {image_path: numpy BGR image}; keys are used as result keys.
        loop: QEventLoop to quit when the user clicks Finish.
        line_thickness: Passed through to ContourEditorView.
        detected_contours: Optional {image_path: list of contour arrays} for bootstrapped annotations.
        """
        super().__init__()
        if not image_dict:
            raise ValueError("MultiImageContourEditor requires at least one image")
        self.loop = loop
        self.close_flag = False
        self.image_dict = image_dict
        self.image_keys = list(image_dict.keys())
        self.line_thickness = line_thickness
        self.index = 0
        self.results = {k: None for k in self.image_keys}
        self.detected_contours = detected_contours or {}

        self.layout = QtWidgets.QVBoxLayout(self)
        self.button_layout = QtWidgets.QHBoxLayout()

        self.prev_btn = QtWidgets.QPushButton("◀ Previous")
        self.next_btn = QtWidgets.QPushButton("Next ▶")
        self.prev_btn.clicked.connect(lambda: self.change_image(-1))
        self.next_btn.clicked.connect(lambda: self.change_image(1))
        self.button_layout.addWidget(self.prev_btn)
        self.button_layout.addWidget(self.next_btn)

        self.finish_btn = QtWidgets.QPushButton("Finish")
        self.finish_btn.setStyleSheet("""
            QPushButton {
                background-color: #0078d7;
                color: white;
                border-radius: 6px;
                padding: 8px 16px;
                font-size: 14pt;
            }
            QPushButton:hover { background-color: #005a9e; }
            QPushButton:pressed { background-color: #004578; }
        """)
        self.finish_btn.clicked.connect(self.finish_editing)

        finish_layout = QtWidgets.QHBoxLayout()
        finish_layout.addWidget(self.finish_btn, stretch=1)

        self.status_label = QtWidgets.QLabel("")
        self.status_label.setAlignment(QtCore.Qt.AlignCenter)

        self.layout.addWidget(self.status_label)
        self.layout.addLayout(self.button_layout)
        self.layout.addLayout(finish_layout)

        self.editor_view = None

        self.load_image(self.index)

        self.showMaximized()

        def focus_window():
            self.raise_()
            self.activateWindow()
            self.setFocus(QtCore.Qt.ActiveWindowFocusReason)

        QtCore.QTimer.singleShot(0, focus_window)

        # Reload once the window has been shown so the image fits the final viewport.
        QtCore.QTimer.singleShot(0, lambda: self.change_image(0, force=True))

    def save_current_polygon(self):
        """Persist the editor's current contours for the active image into self.results.

        A contour still being created is first kept or discarded by the same
        rule as pressing Esc, so results never hold an unfinished contour.
        """
        key = self.image_keys[self.index]
        if self.editor_view is not None:
            self.editor_view.exit_creation_mode()
            self.results[key] = [
                c.copy() for c in self.editor_view.get_edited_contours()
            ]

    def finish_editing(self):
        """Called when the Finish button is clicked."""
        self.save_current_polygon()
        self.loop.quit()
        self.close_flag = True
        self.close()

    def closeEvent(self, event):
        """Called when the window is closed."""
        if getattr(self, "close_flag", False):
            # Closed by the Finish button: close the window without exiting the program.
            event.accept()
        else:
            # Closed by the user with the X button: exit the program.
            print("Window closed, exiting program.")
            QtWidgets.QApplication.quit()
            sys.exit(0)

    def update_navigation_buttons(self):
        """Enable or disable Previous / Next based on the current index."""
        self.prev_btn.setEnabled(self.index > 0)
        self.next_btn.setEnabled(self.index < len(self.image_keys) - 1)

    def load_image(self, idx):
        """Save the current contours then load the image at idx, reusing the existing editor view."""
        key = self.image_keys[idx]
        detected = self.detected_contours.get(key, [])
        img = self.image_dict[key]

        if self.editor_view is not None:
            self.save_current_polygon()

            self.editor_view.image = img.copy()
            self.editor_view.current_image_path = key
            saved_contours = self.results.get(key)

            if saved_contours is not None:
                # User has visited this image before (even if they deleted everything)
                self.editor_view.contours = [c.copy() for c in saved_contours]
            else:
                # First visit, initialize from detector
                self.editor_view.contours = [c.copy() for c in detected]

            # Undo/redo history belongs to the image it was recorded on, so it
            # must not carry over: a redo here would otherwise drop the new
            # image's contours and restore the previous image's state.
            self.editor_view.undo_stack = []
            self.editor_view.redo_stack = []
            self.editor_view.contour_creation_undo_stack = None
            self.editor_view.contour_creation_redo_stack = None
            self.editor_view.new_contour_points = []

            self.editor_view.selected_points.clear()
            self.editor_view.creating_contour = False
            self.editor_view.currently_creating_contour = False
            self.editor_view.scaling_active = False
            self.editor_view.moving_active = False
            self.editor_view.rotating_active = False
            self.editor_view.mouse_pos = None
            self.editor_view.scaling_reference = {}
            self.editor_view.rotation_reference = {}
            self.editor_view.contours_original_for_move = None
            self.editor_view.contours_original_for_rotation = None
            self.editor_view.rotation_start_angle = None
            self.editor_view.current_mode = "Selection"
            self.editor_view.resetTransform()
            self.editor_view.initial_fit_done = False
            self.editor_view.user_zoomed = False
            self.editor_view.update_display()
        else:
            self.editor_view = ContourEditorView(
                img.copy(),
                contours=[],
                line_thickness=self.line_thickness,
                current_image_path=key,
                detected_contours=detected,
            )
            self.layout.insertWidget(0, self.editor_view, stretch=1)

        self.index = idx
        self.update_status()
        self.update_navigation_buttons()

        QtCore.QTimer.singleShot(0, self.editor_view._initial_center_and_fit)
        self.editor_view.viewport().setFocus(QtCore.Qt.ActiveWindowFocusReason)

    def change_image(self, delta, force=False):
        """Navigate to the adjacent image by delta.  Pass force=True to reload the same index."""
        new_index = max(0, min(len(self.image_keys) - 1, self.index + delta))
        if force or new_index != self.index:
            self.load_image(new_index)

    def update_status(self):
        """Update the "Image N / M" status label."""
        self.status_label.setText(f"Image {self.index + 1} / {len(self.image_keys)}")

    def get_results(self):
        """Flush the current editor state and return the full {image_path: contours} dict."""
        self.save_current_polygon()

        # Images the user never opened keep their bootstrapped detections; every
        # key maps to a list so callers never have to handle None.
        resolved = {}
        for key in self.image_keys:
            saved = self.results.get(key)
            if saved is None:
                saved = [c.copy() for c in self.detected_contours.get(key, [])]
            resolved[key] = saved
        return resolved


def run_contour_editor(image_dict, line_thickness=2, detected_contours=None):
    """
    Launch a contour editor for one or more in-memory images.

    Args:
        image_dict (dict): {image_path: np.ndarray}.
        line_thickness (int): Thickness of drawn lines/points.
        detected_contours (dict, optional): {image_path: list of contour arrays} used
            as the starting annotations for images the user has not edited.

    Returns:
        dict: {image_path: contours}, where contours are lists of numpy arrays.
    """
    utils.ensure_app()

    loop = QtCore.QEventLoop()

    editor_widget = MultiImageContourEditor(
        image_dict,
        loop,
        line_thickness=line_thickness,
        detected_contours=detected_contours,
    )
    editor_widget.setWindowTitle(
        "Multi-Image Contour Editor (C=Create Contour, D=Delete, Ctrl+Z=Undo, Ctrl+Y=Redo, S=Scale, M=Move, R=Rotate, U=Union of Selected Contours, Esc=Return to Selection Mode)"
    )
    editor_widget.setWindowFlags(
        editor_widget.windowFlags() | QtCore.Qt.WindowStaysOnTopHint
    )
    editor_widget.showMaximized()
    editor_widget.setWindowFlags(
        editor_widget.windowFlags() & ~QtCore.Qt.WindowStaysOnTopHint
    )
    editor_widget.showMaximized()

    loop.exec_()

    return editor_widget.get_results()
