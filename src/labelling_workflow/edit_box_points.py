# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Michael Holm
# Developed at Purdue University

import sys
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
from utils import ensure_app, show_error_window
from PyQt5.QtCore import Qt


def _same_boxes(a, b):
    """True when two box lists hold the same boxes in the same order."""
    return len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b))


class BoundingBoxEditorView(QtWidgets.QGraphicsView):
    """
    Axis-aligned bounding box editor.

    Boxes are stored as numpy arrays of shape (4,1,2) with corner order:
      0: top-left
      1: top-right
      2: bottom-right
      3: bottom-left
    """

    def __init__(self, image, boxes=None, line_thickness=2, parent=None):
        """Initialize the view with an image and optional pre-loaded boxes.

        Args:
            image: BGR numpy array of the image to edit.
            boxes: Initial list of boxes, each a (4,1,2) int32 numpy array (TL, TR, BR, BL).
            line_thickness: Pixel width used for drawing box outlines and corner handles.
            parent: Optional Qt parent widget.
        """
        super().__init__(parent)
        self.image = image
        self.boxes = [b.copy() for b in boxes] if boxes else []
        self.selected_points = set()  # set of (box_idx, corner_idx)
        self.creating_box = False
        self.first_corner = None
        self.rect_item = None
        self.v_guide = None
        self.h_guide = None
        self.undo_stack = []
        self.box_items = []  # QGraphicsPathItem
        self.corner_items = []
        # One (signature, path_item, corner_items) entry per box, used to skip
        # recreating items for boxes that have not changed.
        self._item_groups = []
        self.redo_stack = []
        self.moving_active = False
        self.move_start_mouse_pos = None
        self.boxes_original_for_move = None
        self.drawing = False
        self.lasso_points = []
        self.lasso_item = None

        self.current_mode = "Selection"
        self.line_thickness = line_thickness

        self.scene = QtWidgets.QGraphicsScene(self)
        self.pixmap_item = QtWidgets.QGraphicsPixmapItem()
        # The image array the pixmap was last built from.  Converting a large
        # image is far slower than redrawing the overlay, so the pixmap is only
        # rebuilt when this no longer matches self.image.
        self._pixmap_source = None
        self.scene.addItem(self.pixmap_item)
        PADDING = 5000
        self.scene.setSceneRect(-PADDING, -PADDING, 2 * PADDING, 2 * PADDING)
        self.setScene(self.scene)

        self.setRenderHint(QtGui.QPainter.Antialiasing)
        self.setDragMode(QtWidgets.QGraphicsView.NoDrag)
        self.setMouseTracking(True)
        self.pan_active = False
        self.last_mouse_pos = None
        self.horizontalScrollBar().valueChanged.connect(self.viewport().update)
        self.verticalScrollBar().valueChanged.connect(self.viewport().update)

        self.initial_fit_done = False
        # Once the user zooms, their scale is theirs to keep: a resize then
        # shows more or less of the scene instead of refitting under them.
        self.user_zoomed = False
        self.update_display()

    def _reset_creation_visuals(self):
        """Remove the crosshair guides and temp rectangle, then reset creation-mode state flags."""
        self._remove_guides()

        if self.rect_item:
            self.scene.removeItem(self.rect_item)
            self.rect_item = None

        self.creating_box = False
        self.first_corner = None
        self.current_mode = "Selection"

    def _create_guides(self):
        """Add dashed horizontal and vertical crosshair lines to the scene."""
        pen = QtGui.QPen(QtGui.QColor(110, 110, 110))
        pen.setStyle(QtCore.Qt.DashLine)
        pen.setWidth(2)
        pen.setCosmetic(True)

        self.v_guide = QtWidgets.QGraphicsLineItem()
        self.v_guide.setPen(pen)
        self.v_guide.setZValue(10_000)

        self.h_guide = QtWidgets.QGraphicsLineItem()
        self.h_guide.setPen(pen)
        self.h_guide.setZValue(10_000)

        self.scene.addItem(self.v_guide)
        self.scene.addItem(self.h_guide)

    def _remove_guides(self):
        """Remove the crosshair guide lines from the scene if they exist."""
        if self.v_guide:
            self.scene.removeItem(self.v_guide)
            self.v_guide = None
        if self.h_guide:
            self.scene.removeItem(self.h_guide)
            self.h_guide = None

    def _update_guides(self, scene_pos):
        """Reposition the crosshair guides to pass through scene_pos."""
        if not self.v_guide or not self.h_guide:
            return

        rect = self.scene.sceneRect()
        x = scene_pos.x()
        y = scene_pos.y()

        self.v_guide.setLine(x, rect.top(), x, rect.bottom())
        self.h_guide.setLine(rect.left(), y, rect.right(), y)

    def _rebuild_box_items(self):
        """Bring the box outline and corner handle scene items in line with self.boxes.

        A box's items are recreated only when its corners or selected corners
        differ from what was last drawn.  Moving a few boxes therefore leaves
        every other box's items alone, which keeps redraws during drags fast.
        """
        selected_by_box = {}
        for b_idx, corner_idx in self.selected_points:
            selected_by_box.setdefault(b_idx, set()).add(corner_idx)

        old_groups = self._item_groups
        groups = []
        for b_idx, box in enumerate(self.boxes):
            selected = selected_by_box.get(b_idx, set())
            signature = (
                box.shape,
                box.dtype.str,
                box.tobytes(),
                tuple(sorted(selected)),
            )
            if b_idx < len(old_groups):
                if old_groups[b_idx][0] == signature:
                    groups.append(old_groups[b_idx])
                    continue
                self._remove_item_group(old_groups[b_idx])
            groups.append((signature,) + self._build_box_items(b_idx, box, selected))

        for group in old_groups[len(self.boxes) :]:
            self._remove_item_group(group)

        self._item_groups = groups
        self.box_items = [g[1] for g in groups if g[1] is not None]
        self.corner_items = [item for g in groups for item in g[2]]

    def _remove_item_group(self, group):
        """Remove one box's outline and corner handles from the scene."""
        _, path_item, corner_items = group
        if path_item is not None:
            self.scene.removeItem(path_item)
        for item in corner_items:
            self.scene.removeItem(item)

    def _build_box_items(self, b_idx, box, selected):
        """Add the outline and corner handles for one box to the scene.

        Returns (path_item, corner_items); path_item is None for a malformed
        box.  Items sharing a Z value stack in insertion order, so the Z value
        is nudged by the box index to keep later boxes drawn over earlier ones
        however the items were reused.
        """
        pts = box.reshape((-1, 2))
        if len(pts) != 4:
            return None, []

        z_offset = b_idx * 1e-6

        path = QtGui.QPainterPath()
        path.moveTo(pts[0][0], pts[0][1])
        for i in range(1, 4):
            path.lineTo(pts[i][0], pts[i][1])
        path.closeSubpath()

        pen = QtGui.QPen(QtGui.QColor(255, 0, 0))
        pen.setWidth(self.line_thickness)
        pen.setCosmetic(True)  # screen-space thickness

        path_item = QtWidgets.QGraphicsPathItem(path)
        path_item.setPen(pen)
        path_item.setZValue(10 + z_offset)

        self.scene.addItem(path_item)

        corner_items = []
        for corner_idx, (x, y) in enumerate(pts):
            if corner_idx in selected:
                color = QtGui.QColor(255, 0, 0)
            else:
                color = QtGui.QColor(0, 255, 0)

            r = self.line_thickness * 2  # screen pixels

            item = QtWidgets.QGraphicsEllipseItem(-r, -r, 2 * r, 2 * r)
            item.setPos(x, y)
            item.setBrush(QtGui.QBrush(color))
            item.setPen(QtGui.QPen(Qt.NoPen))

            item.setFlag(QtWidgets.QGraphicsItem.ItemIgnoresTransformations)

            item.setZValue(20 + z_offset)

            self.scene.addItem(item)
            corner_items.append(item)

        return path_item, corner_items

    def _refresh_pixmap(self):
        """Build the background pixmap from self.image and pad the scene around it."""
        img = self.image

        # Expand single-channel images to three channels for the BGR888 QImage.
        if img.ndim == 2:
            img = np.repeat(img[:, :, None], 3, axis=2)
        img = np.ascontiguousarray(img)

        height, width, _ = img.shape
        qimage = QtGui.QImage(
            img.data, width, height, 3 * width, QtGui.QImage.Format_BGR888
        )
        self.pixmap_item.setPixmap(QtGui.QPixmap.fromImage(qimage))
        self._pixmap_source = self.image

        PADDING = 5000
        scene_rect = self.pixmap_item.boundingRect()
        scene_rect = scene_rect.adjusted(-PADDING, -PADDING, PADDING, PADDING)
        self.scene.setSceneRect(scene_rect)

    def update_display(self):
        """Redraw the boxes and corner handles over the image.

        The image pixmap is rebuilt only when self.image is a different array
        from the one last drawn, so redraws during mouse moves touch only the
        overlay items.
        """
        if self._pixmap_source is not self.image:
            self._refresh_pixmap()

        if not self.initial_fit_done and not self.pixmap_item.pixmap().isNull():
            if self.viewport().width() > 1 and self.viewport().height() > 1:
                self.resetTransform()
                image_rect = self.pixmap_item.boundingRect()
                self.fitInView(image_rect, QtCore.Qt.KeepAspectRatio)
                self.centerOn(image_rect.center())
                self.initial_fit_done = True

        self._rebuild_box_items()

    def paintEvent(self, event):
        """Overlay the current mode name in the top-left corner of the viewport."""
        super().paintEvent(event)
        painter = QtGui.QPainter(self.viewport())
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setPen(QtGui.QPen(QtGui.QColor(255, 0, 0)))
        font = QtGui.QFont("Arial", 20)
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(50, 50, f"Mode: {self.current_mode}")
        painter.end()

    def keyPressEvent(self, event):
        """Handle Ctrl+Z/Y (undo/redo), D (delete), Escape (cancel mode), C (create), M (move)."""
        k = event.key()
        ctrl = event.modifiers() & Qt.ControlModifier

        # While moving, every mouse move rebuilds the boxes from the pre-move
        # snapshot, so an undo, redo, delete or new box would be overwritten
        # by the next move.  These keys wait until the move is committed (M or
        # a click) or cancelled (Esc).
        if self.moving_active and (
            k in (QtCore.Qt.Key_D, QtCore.Qt.Key_C)
            or (ctrl and k in (QtCore.Qt.Key_Z, QtCore.Qt.Key_Y))
        ):
            return

        if ctrl and k == QtCore.Qt.Key_Z:
            if self.undo_stack:
                self.redo_stack.append([b.copy() for b in self.boxes])
                self.boxes = self.undo_stack.pop()
                self.selected_points.clear()
                self.update_display()
            return

        if k == QtCore.Qt.Key_D:
            if not self.creating_box:
                self.delete_selected_boxes()
                self.update_display()
            return

        elif k == QtCore.Qt.Key_Escape:

            if self.creating_box:
                self.creating_box = False
                self.first_corner = None
                self.current_mode = "Selection"

                if self.rect_item:
                    self.scene.removeItem(self.rect_item)
                    self.rect_item = None

                self._remove_guides()
                self.viewport().update()
                self.update_display()
                return

            if self.moving_active:
                self.boxes = [b.copy() for b in self.boxes_original_for_move]
                self.moving_active = False
                self.current_mode = "Selection"
                self.move_start_mouse_pos = None
                self.boxes_original_for_move = None
                self.selected_points.clear()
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

        if ctrl and (k == QtCore.Qt.Key_Y):
            if self.redo_stack:
                self.undo_stack.append([b.copy() for b in self.boxes])
                self.boxes = self.redo_stack.pop()
                self.selected_points.clear()
                self.update_display()
            return

        if k == QtCore.Qt.Key_C:
            if self.creating_box:
                # Also clears first_corner, so re-entering creation mode starts
                # a fresh box instead of finishing one whose preview is gone.
                self._reset_creation_visuals()
                self.viewport().update()
            else:
                self.creating_box = True
                self.current_mode = "Box Creation"
                self._create_guides()
                cursor_pos = QtGui.QCursor.pos()
                local_pos = self.mapFromGlobal(cursor_pos)
                scene_pos = self.mapToScene(local_pos)
                self._update_guides(scene_pos)

                self.viewport().update()
            return

        if k == QtCore.Qt.Key_M:
            if self.creating_box:
                return
            if self.moving_active:
                # Leaving move mode never depends on the selection, so M always
                # gets the user out even if the selection has emptied.
                self._commit_move()
                self.selected_points.clear()
                self.update_display()
            elif self.selected_points:
                self.moving_active = True
                self.current_mode = "Moving"
                cursor_pos = QtGui.QCursor.pos()
                local_pos = self.mapFromGlobal(cursor_pos)
                self.move_start_mouse_pos = self.mapToScene(local_pos)
                self.boxes_original_for_move = [b.copy() for b in self.boxes]
            self.viewport().update()
            return

        super().keyPressEvent(event)

    def _commit_move(self):
        """Leave move mode keeping the moved boxes.

        The pre-move boxes go on the undo stack only when a box actually moved,
        so entering and leaving move mode without moving leaves no empty undo
        step behind.
        """
        original = self.boxes_original_for_move
        if original is not None and not _same_boxes(original, self.boxes):
            self.undo_stack.append([b.copy() for b in original])
            self.redo_stack.clear()
        self.moving_active = False
        self.current_mode = "Selection"
        self.move_start_mouse_pos = None
        self.boxes_original_for_move = None

    def _pan_to(self, pos):
        """Scroll the view by the distance the mouse moved since the last pan event."""
        delta = pos - self.last_mouse_pos
        self.last_mouse_pos = pos
        self.horizontalScrollBar().setValue(
            self.horizontalScrollBar().value() - delta.x()
        )
        self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
        self.viewport().update()

    def mousePressEvent(self, event):
        """Left-click starts box creation, lasso selection, or commits a move; right-click starts panning."""
        scene_pos = self.mapToScene(event.pos())
        if self.moving_active and event.button() == QtCore.Qt.LeftButton:
            self._commit_move()
            self.viewport().update()
            return
        if event.button() == QtCore.Qt.LeftButton:
            if self.creating_box:
                x, y = int(scene_pos.x()), int(scene_pos.y())

                if not (0 <= x < self.image.shape[1] and 0 <= y < self.image.shape[0]):
                    return
                if self.first_corner is None:
                    # First click: set starting corner
                    self.first_corner = scene_pos
                    self._remove_guides()
                    if self.rect_item:
                        self.scene.removeItem(self.rect_item)
                    rect = QtCore.QRectF(self.first_corner, self.first_corner)
                    pen = QtGui.QPen(QtGui.QColor("red"))
                    pen.setWidth(self.line_thickness)
                    pen.setCosmetic(True)
                    self.rect_item = self.scene.addRect(rect, pen)
                    self.current_mode = "Box Creation"
                else:
                    # Second click: finish box creation
                    rectf = self.rect_item.rect()
                    x1, y1 = int(rectf.left()), int(rectf.top())
                    x2, y2 = int(rectf.right()), int(rectf.bottom())

                    h, w = self.image.shape[:2]
                    if not (
                        0 <= x1 < w and 0 <= y1 < h and 0 <= x2 < w and 0 <= y2 < h
                    ):
                        self.scene.removeItem(self.rect_item)
                        self.rect_item = None
                        self.creating_box = False
                        self.first_corner = None
                        self.current_mode = "Selection"
                        self.update_display()
                        return
                    self.scene.removeItem(self.rect_item)
                    self.rect_item = None
                    # Create box corners: tl, tr, br, bl
                    tl = [x1, y1]
                    tr = [x2, y1]
                    br = [x2, y2]
                    bl = [x1, y2]
                    box = np.array(
                        [
                            [[tl[0], tl[1]]],
                            [[tr[0], tr[1]]],
                            [[br[0], br[1]]],
                            [[bl[0], bl[1]]],
                        ],
                        dtype=np.int32,
                    )
                    if abs(x2 - x1) >= 1 and abs(y2 - y1) >= 1:
                        self.undo_stack.append([b.copy() for b in self.boxes])
                        self.redo_stack.clear()
                        self.boxes.append(box)
                    self.first_corner = None
                    self.update_display()
                    if self.creating_box:
                        self._create_guides()

                        cursor_pos = QtGui.QCursor.pos()
                        local_pos = self.mapFromGlobal(cursor_pos)
                        scene_pos = self.mapToScene(local_pos)
                        self._update_guides(scene_pos)
                return

            self.drawing = True
            self.lasso_points = [scene_pos]
            if self.rect_item:
                self.scene.removeItem(self.rect_item)
                self.rect_item = None
            return

        elif event.button() == QtCore.Qt.RightButton:
            self.pan_active = True
            self.last_mouse_pos = event.pos()
            self.setCursor(QtCore.Qt.ClosedHandCursor)

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        """Update the temp rectangle, lasso path, pan offset, or move delta as the mouse moves."""
        scene_pos = self.mapToScene(event.pos())
        if self.creating_box:
            # Panning works while placing either corner.  The scroll happens
            # first so the guides or preview follow the scene point now under
            # the cursor.
            if self.pan_active:
                self._pan_to(event.pos())
                scene_pos = self.mapToScene(event.pos())
            if self.first_corner is None:
                self._update_guides(scene_pos)
            elif self.rect_item:
                rect = QtCore.QRectF(self.first_corner, scene_pos).normalized()
                self.rect_item.setRect(rect)
            if self.pan_active or self.first_corner is not None:
                return

        if self.drawing:
            self.lasso_points.append(scene_pos)
            polygon = QtGui.QPolygonF(self.lasso_points)
            if self.lasso_item:
                self.lasso_item.setPolygon(polygon)
            else:
                pen = QtGui.QPen(QtGui.QColor("red"))
                pen.setWidth(self.line_thickness)
                pen.setCosmetic(True)
                self.lasso_item = self.scene.addPolygon(polygon, pen)
            return

        if self.pan_active:
            self._pan_to(event.pos())
            return

        if self.moving_active and self.move_start_mouse_pos is not None:
            dx = scene_pos.x() - self.move_start_mouse_pos.x()
            dy = scene_pos.y() - self.move_start_mouse_pos.y()
            # Start from the snapshot each time so deltas do not accumulate.
            self.boxes = [b.copy() for b in self.boxes_original_for_move]
            self._apply_move_delta(dx, dy)
            self.update_display()
            return

        super().mouseMoveEvent(event)

    def set_image(self, image, boxes=None, center=True, refocus=True):
        """
        Reuse the same view with a new image and boxes.
        """
        self._reset_creation_visuals()
        self.image = image
        self.boxes = [b.copy() for b in boxes] if boxes else []
        self.selected_points.clear()
        self.undo_stack.clear()
        # Redo history belongs to the image it was recorded on; leaving it in
        # place lets a redo replace this image's boxes with the previous one's.
        self.redo_stack.clear()

        self.creating_box = False
        self.first_corner = None
        self.moving_active = False
        self.move_start_mouse_pos = None
        self.boxes_original_for_move = None
        self.current_mode = "Selection"
        self.user_zoomed = False

        # Loading an image always rebuilds the pixmap, even when the caller
        # passes the array that is already on screen.
        self._pixmap_source = None
        self.update_display()

        if self.initial_fit_done:
            self.resetTransform()
            image_rect = self.pixmap_item.boundingRect()
            self.fitInView(image_rect, QtCore.Qt.KeepAspectRatio)
            self.centerOn(image_rect.center())

        if refocus:
            self.setFocus(QtCore.Qt.ActiveWindowFocusReason)

    def mouseReleaseEvent(self, event):
        """Apply lasso selection on left release, or end panning on right release."""
        # Box creation is driven entirely by mousePressEvent: the first click
        # sets a corner and the second click commits the box.  A release in
        # creation mode must not touch the selection or the lasso.
        if self.creating_box and event.button() == QtCore.Qt.LeftButton:
            return

        if event.button() == QtCore.Qt.LeftButton and self.current_mode == "Selection":
            if self.selected_points:
                self.selected_points.clear()
                self.update_display()

        if self.drawing and event.button() == QtCore.Qt.LeftButton:
            self.drawing = False
            if self.lasso_item:
                polygon = QtGui.QPolygonF(self.lasso_points)
                self.select_points_in_polygon(polygon)
                self.scene.removeItem(self.lasso_item)
                self.lasso_item = None
            self.update_display()
            return

        if event.button() == QtCore.Qt.RightButton:
            self.pan_active = False
            self.setCursor(QtCore.Qt.ArrowCursor)

        super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        """Zoom in or out centered on the cursor position."""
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
        image_rect = self.pixmap_item.boundingRect()
        self.fitInView(image_rect, QtCore.Qt.KeepAspectRatio)
        self.centerOn(image_rect.center())

    def select_points_in_polygon(self, polygon):
        """Select corner points that fall inside the polygon."""
        self.selected_points.clear()
        for b_idx, box in enumerate(self.boxes):
            pts = box.reshape((-1, 2))
            for corner_idx, (x, y) in enumerate(pts):
                pointf = QtCore.QPointF(x, y)
                if polygon.containsPoint(pointf, QtCore.Qt.OddEvenFill):
                    self.selected_points.add((b_idx, corner_idx))

    def get_edited_boxes(self):
        """Return boxes as a list of numpy arrays (same internal format)."""
        return self.boxes

    def delete_selected_boxes(self):
        """If any corner of a box is selected, delete the whole box."""
        if not self.selected_points:
            return
        boxes_to_keep = []
        for idx, box in enumerate(self.boxes):
            has_selected = any(bi == idx for (bi, ci) in self.selected_points)
            if not has_selected:
                boxes_to_keep.append(box)
        self.undo_stack.append([b.copy() for b in self.boxes])
        self.redo_stack.clear()
        self.boxes = boxes_to_keep
        self.selected_points.clear()

    def _apply_move_delta(self, dx, dy):
        """
        Apply movement delta dx, dy to boxes according to selection rules:
        - one corner selected: move that corner to (x+dx, y+dy) and update adjacent corners
        - two adjacent corners selected (edge): move that edge in axis-aligned direction
        - otherwise: translate entire box
        """
        if not self.selected_points:
            return

        def clamp_point(x, y):
            h, w = self.image.shape[:2]
            x_c = int(min(max(0, round(x)), w - 1))
            y_c = int(min(max(0, round(y)), h - 1))
            return x_c, y_c

        # minimum box size in pixels (prevents flip by enforcing at least 1 px)
        min_size = 1

        def translate_whole_box(b_idx, orig_pts):
            """Move a whole box, trimming the delta so it slides along the image edge.

            Clamping each corner on its own would squash the box flat against
            the boundary and destroy the annotation, so the delta is limited
            instead and the box keeps its size.
            """
            h, w = self.image.shape[:2]
            x_lo, y_lo = orig_pts[:, 0].min(), orig_pts[:, 1].min()
            x_hi, y_hi = orig_pts[:, 0].max(), orig_pts[:, 1].max()

            # Allowed travel before an edge of the box leaves the image.  A box
            # wider or taller than the image cannot move on that axis at all.
            dx_lo, dx_hi = -x_lo, (w - 1) - x_hi
            dy_lo, dy_hi = -y_lo, (h - 1) - y_hi
            dx_box = min(max(dx, dx_lo), dx_hi) if dx_hi >= dx_lo else 0
            dy_box = min(max(dy, dy_lo), dy_hi) if dy_hi >= dy_lo else 0

            for i in range(4):
                xi, yi = clamp_point(orig_pts[i, 0] + dx_box, orig_pts[i, 1] + dy_box)
                self.boxes[b_idx][i][0] = [xi, yi]

        # Build mapping: box_idx -> list of selected corners
        sel_map = {}
        for b_idx, c_idx in self.selected_points:
            sel_map.setdefault(b_idx, []).append(c_idx)

        # Corners to keep selected once every box has been moved.  Assigning to
        # self.selected_points inside the loop would drop the other boxes'
        # corners, and the next mouse-move would then snap them back.
        retained = set()

        for b_idx, sel_corners in sel_map.items():
            orig_pts = (
                self.boxes_original_for_move[b_idx].reshape((-1, 2)).astype(float)
            )

            if len(sel_corners) == 1:
                # Move one corner: that corner moves to new pos; adjacent corners adjust to keep axis-aligned
                corner = sel_corners[0]
                # 0 tl, 1 tr, 2 br, 3 bl
                opp = (corner + 2) % 4

                new_x = orig_pts[corner, 0] + dx
                new_y = orig_pts[corner, 1] + dy

                # Opposite corner stays fixed (orig_pts[opp])
                ox, oy = orig_pts[opp]

                # Prevent crossing: force the moved corner to stay on the same side of the opposite corner.
                # For left-side corners (0,3) ensure new_x <= ox - min_size
                # For right-side corners (1,2) ensure new_x >= ox + min_size
                if corner in (0, 3):
                    new_x = min(new_x, ox - min_size)
                else:
                    new_x = max(new_x, ox + min_size)

                # For top corners (0,1) ensure new_y <= oy - min_size
                # For bottom corners (2,3) ensure new_y >= oy + min_size
                if corner in (0, 1):
                    new_y = min(new_y, oy - min_size)
                else:
                    new_y = max(new_y, oy + min_size)

                x_min = min(new_x, ox)
                x_max = max(new_x, ox)
                y_min = min(new_y, oy)
                y_max = max(new_y, oy)

                # Update corners in standard order (tl,tr,br,bl)
                new_pts = np.array(
                    [[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]]
                )

                for i in range(4):
                    xi, yi = clamp_point(new_pts[i, 0], new_pts[i, 1])
                    self.boxes[b_idx][i][0] = [xi, yi]

                # The corner cannot flip, so the same logical corner stays selected.
                retained.add((b_idx, corner))

            elif len(sel_corners) == 2:
                c0, c1 = sel_corners[0], sel_corners[1]
                # Check adjacency (difference modulo 4 equals 1 or 3)
                if (c0 + 1) % 4 == c1 or (c1 + 1) % 4 == c0:
                    # adjacent corners => moving an edge
                    edge_indices = sorted([c0, c1])
                    # For top or bottom edge (indices 0&1 or 2&3) move vertically only
                    if set(edge_indices) == {0, 1} or set(edge_indices) == {2, 3}:
                        new_y0 = orig_pts[c0, 1] + dy
                        new_y1 = orig_pts[c1, 1] + dy
                        proposed_y = 0.5 * (new_y0 + new_y1)

                        if set(edge_indices) == {0, 1}:
                            opposite_y = orig_pts[2, 1]  # bottom edge y
                            # can't move below (opposite_y - min_size)
                            proposed_y = min(proposed_y, opposite_y - min_size)
                        else:
                            opposite_y = orig_pts[0, 1]  # top edge y
                            # can't move above (opposite_y + min_size)
                            proposed_y = max(proposed_y, opposite_y + min_size)

                        if set(edge_indices) == {0, 1}:
                            y_min = proposed_y
                            y_max = orig_pts[2, 1]
                        else:
                            y_min = orig_pts[0, 1]
                            y_max = proposed_y

                        x0 = orig_pts[c0, 0]
                        x1 = orig_pts[c1, 0]
                        new_pts = np.array(
                            [
                                [min(x0, x1), y_min],
                                [max(x0, x1), y_min],
                                [max(x0, x1), y_max],
                                [min(x0, x1), y_max],
                            ]
                        )

                        for i in range(4):
                            xi, yi = clamp_point(new_pts[i, 0], new_pts[i, 1])
                            self.boxes[b_idx][i][0] = [xi, yi]

                        retained.update({(b_idx, c0), (b_idx, c1)})

                    else:
                        # left/right edge: move horizontally only
                        new_x0 = orig_pts[c0, 0] + dx
                        new_x1 = orig_pts[c1, 0] + dx
                        proposed_x = 0.5 * (new_x0 + new_x1)

                        if set(edge_indices) == {1, 2}:  # right edge moving
                            opposite_x = orig_pts[3, 0]  # left edge x
                            # can't move left of (opposite_x + min_size)
                            proposed_x = max(proposed_x, opposite_x + min_size)
                        else:  # left edge moving (0,3)
                            opposite_x = orig_pts[1, 0]  # right edge x
                            # can't move right of (opposite_x - min_size)
                            proposed_x = min(proposed_x, opposite_x - min_size)

                        y0 = orig_pts[c0, 1]
                        y1 = orig_pts[c1, 1]
                        if set(edge_indices) == {1, 2}:
                            x_min = orig_pts[0, 0]
                            x_max = proposed_x
                        else:
                            x_min = proposed_x
                            x_max = orig_pts[1, 0]

                        new_pts = np.array(
                            [
                                [x_min, min(y0, y1)],
                                [x_max, min(y0, y1)],
                                [x_max, max(y0, y1)],
                                [x_min, max(y0, y1)],
                            ]
                        )

                        for i in range(4):
                            xi, yi = clamp_point(new_pts[i, 0], new_pts[i, 1])
                            self.boxes[b_idx][i][0] = [xi, yi]

                        retained.update({(b_idx, c0), (b_idx, c1)})
                else:
                    # Non-adjacent pair -> treat as whole box move
                    translate_whole_box(b_idx, orig_pts)
                    retained.update((b_idx, c) for c in sel_corners)
            else:
                # Three or four corners selected -> translate entire box
                translate_whole_box(b_idx, orig_pts)
                retained.update((b_idx, c) for c in sel_corners)

        if retained:
            self.selected_points = retained


class MultiImageBoxEditor(QtWidgets.QWidget):
    """Multi-image shell around BoundingBoxEditorView that handles navigation, persistence, and the Finish button."""

    def __init__(self, image_dict, loop, line_thickness=2, initial_boxes=None):
        """Args:
        image_dict: Ordered dict of {image_path: numpy BGR image}.
        loop: QEventLoop to quit when the user clicks Finish.
        line_thickness: Passed through to BoundingBoxEditorView.
        initial_boxes: Optional dict of {image_path: list of box arrays} for bootstrapped annotations.
        """
        super().__init__()
        if not image_dict:
            raise ValueError("MultiImageBoxEditor requires at least one image")
        self.image_dict = image_dict
        self.close_flag = False
        self.loop = loop
        self.image_keys = list(image_dict.keys())
        self.line_thickness = line_thickness
        self.index = 0
        self.initial_boxes = initial_boxes or {}
        self.results = {}  # user edits only
        self.undo_stacks = {key: [] for key in self.image_keys}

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

        first_key = self.image_keys[0]
        self.editor_view = BoundingBoxEditorView(
            self.image_dict[first_key],
            boxes=[b.copy() for b in self.initial_boxes.get(first_key, [])],
            line_thickness=self.line_thickness,
        )
        self.layout.insertWidget(0, self.editor_view, stretch=1)

        self.load_image(self.index)

        self.showMaximized()

        def focus_window():
            self.raise_()
            self.activateWindow()
            self.setFocus(QtCore.Qt.ActiveWindowFocusReason)

        QtCore.QTimer.singleShot(0, focus_window)

        QtCore.QTimer.singleShot(10, lambda: self.change_image(0, force=True))

    def update_navigation_buttons(self):
        """Enable or disable Previous / Next based on the current index."""
        self.prev_btn.setEnabled(self.index > 0)
        self.next_btn.setEnabled(self.index < len(self.image_keys) - 1)

    def finish_editing(self):
        """Save the current image's boxes, quit the local event loop, and close the window."""
        key = self.image_keys[self.index]
        self.results[key] = self.editor_view.get_edited_boxes()
        self.undo_stacks[key] = list(self.editor_view.undo_stack)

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

    def load_image(self, idx):
        """Save edits for the current image then load the image at idx into the editor view."""
        key = self.image_keys[idx]
        img = self.image_dict[key]

        if img is None:
            show_error_window(f"Error: Image at key '{key}' is None.")
            return

        if hasattr(self, "_has_loaded_once") and self._has_loaded_once:
            prev_key = self.image_keys[self.index]
            self.results[prev_key] = self.editor_view.get_edited_boxes()
            self.undo_stacks[prev_key] = list(self.editor_view.undo_stack)

        # Decide what boxes to show.  An empty list is a real user edit (they
        # deleted every box), so only a key that was never visited falls back to
        # the bootstrapped detections.
        saved = self.results.get(key)
        if saved is not None:
            boxes = saved  # user-edited
        else:
            boxes = self.initial_boxes.get(key, [])  # YOLO fallback

        boxes_copy = [b.copy() for b in boxes]

        self.editor_view.set_image(img, boxes=boxes_copy, center=True, refocus=True)

        self.editor_view.undo_stack = list(self.undo_stacks.get(key, []))

        self.index = idx
        self.update_status()
        self.update_navigation_buttons()

        self._has_loaded_once = True

    def change_image(self, delta, force=False):
        """Navigate to the adjacent image by delta.  Pass force=True to reload the same index."""
        new_index = max(0, min(len(self.image_keys) - 1, self.index + delta))
        if force or new_index != self.index:
            self.load_image(new_index)

    def update_status(self):
        """Update the "Image N / M" status label."""
        self.status_label.setText(f"Image {self.index + 1} / {len(self.image_keys)}")

    def get_results(self):
        """Flush the current editor state and return the full {image_path: boxes} dict."""
        if self.editor_view is not None:
            key = self.image_keys[self.index]
            self.results[key] = self.editor_view.get_edited_boxes()

        # Images the user never opened keep their bootstrapped detections rather
        # than being dropped from the results.
        resolved = {}
        for key in self.image_keys:
            saved = self.results.get(key)
            if saved is None:
                saved = [b.copy() for b in self.initial_boxes.get(key, [])]
            resolved[key] = saved
        return resolved


def run_box_editor(cropped_images, line_thickness=2, initial_boxes=None):
    """Launch the multi-image bounding box editor, block until Finish, and return results.

    Args:
        cropped_images: Ordered dict of {image_path: numpy BGR image}.
        line_thickness: Line width for box and corner handle rendering.
        initial_boxes: Optional dict of bootstrapped {image_path: list of box arrays}.

    Returns:
        Dict {image_path: list of (4,1,2) int32 numpy arrays}.
    """
    ensure_app()

    loop = QtCore.QEventLoop()

    editor_widget = MultiImageBoxEditor(
        cropped_images, loop, line_thickness=line_thickness, initial_boxes=initial_boxes
    )
    editor_widget.setWindowTitle(
        "Multi-Image Bounding Box Editor (C=Create Box, D=Delete, Ctrl+Z=Undo, Ctrl+Y=Redo, M=Move, Esc=Return to Selection)"
    )

    loop.exec_()

    return editor_widget.get_results()
