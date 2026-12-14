# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Michael Holm
# Developed at Purdue University

"""Tests for the labelling workflow: bootstrapping, the input dialog's image
folder and model checks, and area-of-interest polygons left unclosed."""

import sys

import cv2
import numpy as np
import pytest
import torch
from PyQt5 import QtWidgets
from unittest.mock import patch

from labelling_workflow.area_of_interest_marking import PolygonAnnotatorWindow
from labelling_workflow.bootstrap_runner import run_yolo_on_crops
from labelling_workflow.get_user_inputs_labelling import InputDialogLabelling
from helpers import DummyLoop, click, ensure_qapp

# ---------------------------------------------------------------------------
# Bootstrapping
# ---------------------------------------------------------------------------


def _letterbox_mask(polygon, orig_hw, model_size=640, stride=32):
    """Rasterise an image-space polygon the way a segmentation model's mask
    tensor holds it: scaled to fit model_size and padded to a stride multiple,
    with the padding split evenly on both sides."""
    h, w = orig_hw
    gain = min(model_size / h, model_size / w)
    new_w, new_h = round(w * gain), round(h * gain)
    mask_w = int(np.ceil(new_w / stride) * stride)
    mask_h = int(np.ceil(new_h / stride) * stride)
    pad_x, pad_y = (mask_w - new_w) / 2, (mask_h - new_h) / 2
    pts = np.asarray(polygon, np.float64) * gain + [pad_x, pad_y]
    mask = np.zeros((mask_h, mask_w), np.float32)
    cv2.fillPoly(mask, [np.rint(pts).astype(np.int32)], 1.0)
    return mask


class _FakeSegModel:
    """The network inside a YOLO wrapper; its class name is what older
    detection code looked at."""


_FakeSegModel.__name__ = "SegmentationModel"


def _fake_yolo(task, result=None, predicted=None):
    """A stand-in for ultralytics.YOLO whose model reports `task` and whose
    predict returns `result`, recording each call in `predicted`."""

    class FakeYOLO:
        def __init__(self, *a, **k):
            self.task = task
            self.model = _FakeSegModel() if task == "segment" else object()

        def predict(self, img, **kwargs):
            if predicted is not None:
                predicted.append(img)
            return [result]

    return FakeYOLO


def test_bootstrap_segmentation_contours_match_image_space_polygons(monkeypatch):
    """On a non-square image the model's masks are letterboxed, so contours
    must come from the image-space polygons in masks.xy."""
    h, w = 500, 810
    polygons = [
        np.array(
            [[200, 100], [500, 100], [560, 220], [480, 300], [210, 290]], np.float32
        ),
        np.array([[620, 380], [760, 380], [760, 470], [620, 470]], np.float32),
    ]
    data = np.stack([_letterbox_mask(p, (h, w)) for p in polygons])
    assert data.shape[1:] != (h, w)  # the mask tensor really is padded

    class Masks:
        xy = polygons

    Masks.data = torch.from_numpy(data)

    class Boxes:
        xyxy = [
            np.array([*p.min(axis=0), *p.max(axis=0)], np.float32) for p in polygons
        ]
        conf = [0.9, 0.8]

    class Result:
        masks = Masks()
        boxes = Boxes()
        orig_shape = (h, w)

    monkeypatch.setattr(
        "labelling_workflow.bootstrap_runner.YOLO", _fake_yolo("segment", Result())
    )
    monkeypatch.setattr(
        "labelling_workflow.bootstrap_runner.show_error_window",
        lambda message, title="Error": pytest.fail(f"unexpected error: {message}"),
    )

    contours = run_yolo_on_crops(
        {"a.png": np.zeros((h, w, 3), np.uint8)},
        model_path="fake.pt",
        confidence_threshold=0.3,
        annotation_mode="segmentation",
    )["a.png"]

    assert len(contours) == len(polygons)
    for contour, polygon in zip(contours, polygons):
        assert contour.dtype == np.int32 and contour.shape[1:] == (1, 2)
        pts = contour.reshape(-1, 2)
        # The contour lines up with the object it was detected on ...
        np.testing.assert_allclose(pts.min(axis=0), polygon.min(axis=0), atol=1)
        np.testing.assert_allclose(pts.max(axis=0), polygon.max(axis=0), atol=1)
        # ... and is the polygon itself, in the editor's (N, 1, 2) format.
        np.testing.assert_array_equal(pts, np.rint(polygon).astype(np.int32))


def test_bootstrap_segmentation_skips_degenerate_polygons(monkeypatch):
    """Empty or collinear polygons in masks.xy enclose nothing and are dropped,
    and points are kept inside the image."""

    class Masks:
        xy = [
            np.zeros((0, 2), np.float32),
            np.array([[10, 10], [20, 20], [30, 30]], np.float32),
            np.array([[-3, -2], [50, 0], [50, 40.4], [0, 40]], np.float32),
        ]

    class Result:
        masks = Masks()
        boxes = None
        orig_shape = (40, 60)

    monkeypatch.setattr(
        "labelling_workflow.bootstrap_runner.YOLO", _fake_yolo("segment", Result())
    )
    contours = run_yolo_on_crops(
        {"a.png": np.zeros((40, 60, 3), np.uint8)},
        model_path="fake.pt",
        annotation_mode="segmentation",
    )["a.png"]
    assert len(contours) == 1
    pts = contours[0].reshape(-1, 2)
    assert pts[:, 0].min() >= 0 and pts[:, 1].min() >= 0
    assert pts[:, 0].max() <= 59 and pts[:, 1].max() <= 39


@pytest.mark.parametrize("task", ["classify", "obb", "pose"])
def test_bootstrap_rejects_unsupported_tasks(monkeypatch, task):
    """Only detection and segmentation models can bootstrap annotations."""
    errors, predicted = [], []
    monkeypatch.setattr(
        "labelling_workflow.bootstrap_runner.YOLO",
        _fake_yolo(task, predicted=predicted),
    )
    monkeypatch.setattr(
        "labelling_workflow.bootstrap_runner.show_error_window",
        lambda message, title="Error": errors.append(message),
    )
    for mode in ("bounding_box", "segmentation"):
        results = run_yolo_on_crops(
            {"a.png": np.zeros((20, 30, 3), np.uint8)},
            model_path="fake.pt",
            annotation_mode=mode,
        )
        assert results == {}
    assert predicted == []
    assert len(errors) == 2
    assert all("detection and segmentation" in e for e in errors)


@pytest.mark.parametrize(
    "task, mode", [("segment", "bounding_box"), ("detect", "segmentation")]
)
def test_bootstrap_stops_on_mode_mismatch(monkeypatch, task, mode):
    """A model of the wrong type reports the mismatch and produces nothing,
    rather than handing the editor annotations of the wrong kind."""
    errors, predicted = [], []
    monkeypatch.setattr(
        "labelling_workflow.bootstrap_runner.YOLO",
        _fake_yolo(task, predicted=predicted),
    )
    monkeypatch.setattr(
        "labelling_workflow.bootstrap_runner.show_error_window",
        lambda message, title="Error": errors.append(message),
    )
    results = run_yolo_on_crops(
        {"a.png": np.zeros((20, 30, 3), np.uint8)},
        model_path="fake.pt",
        annotation_mode=mode,
    )
    assert results == {}
    assert predicted == []
    assert len(errors) == 1


def test_bootstrap_model_type_comes_from_task(monkeypatch):
    """The model type is read from model.task, not from the network's class
    name, so a detection model is used for boxes whatever it is called."""

    class Boxes:
        xyxy = [np.array([1, 2, 11, 12])]

    class Result:
        boxes = Boxes()
        masks = None

    class FakeYOLO(_fake_yolo("detect", Result())):
        def __init__(self, *a, **k):
            super().__init__()
            self.model = _FakeSegModel()

    errors = []
    monkeypatch.setattr("labelling_workflow.bootstrap_runner.YOLO", FakeYOLO)
    monkeypatch.setattr(
        "labelling_workflow.bootstrap_runner.show_error_window",
        lambda message, title="Error": errors.append(message),
    )
    results = run_yolo_on_crops(
        {"a.png": np.zeros((20, 30, 3), np.uint8)},
        model_path="fake.pt",
        annotation_mode="bounding_box",
    )
    assert errors == []
    assert [c.reshape(-1, 2).tolist() for c in results["a.png"]] == [
        [[1, 2], [11, 2], [11, 12], [1, 12]]
    ]


# ---------------------------------------------------------------------------
# Input dialog
# ---------------------------------------------------------------------------


def _make_image_folder(path, names):
    path.mkdir()
    for name in names:
        cv2.imwrite(str(path / name), np.full((20, 20, 3), 90, np.uint8))
    return [str(path / n) for n in sorted(names)]


def _ready_dialog(tmp_path):
    """A labelling dialog with every input but the image folder filled in."""
    dialog = InputDialogLabelling()
    dialog.output_path_edit.setText(str(tmp_path / "out"))
    dialog.bbox_radio.setChecked(True)
    return dialog


def _close(dialog):
    dialog.close_flag = True
    dialog.close()


def test_dialog_rebrowsing_same_folder_rescans(tmp_path):
    """Choosing the folder already shown picks up images added since."""
    ensure_qapp()
    folder = tmp_path / "imgs"
    _make_image_folder(folder, ["x.png"])
    dialog = _ready_dialog(tmp_path)
    with patch.object(
        QtWidgets.QFileDialog, "getExistingDirectory", return_value=str(folder)
    ):
        dialog.browse_image()
        assert len(dialog.image_files) == 1
        cv2.imwrite(str(folder / "z.png"), np.zeros((5, 5, 3), np.uint8))
        dialog.browse_image()
    assert len(dialog.image_files) == 2
    _close(dialog)


def _model_dialog(tmp_path, monkeypatch, task, model_name="model.pt"):
    """A runnable dialog whose bootstrapping model reports `task`."""

    class FakeYOLO:
        def __init__(self, *a, **k):
            self.task = task
            self.model = object()

    monkeypatch.setattr("ultralytics.YOLO", FakeYOLO)
    folder = tmp_path / f"imgs_{task}_{model_name}"
    files = _make_image_folder(folder, ["x.png"])
    model = tmp_path / f"{task}_{model_name}"
    model.write_bytes(b"weights")

    dialog = _ready_dialog(tmp_path)
    dialog.image_path_edit.setText(str(folder))
    dialog.image_files = list(files)
    dialog.current_image_index = 0
    dialog.model_path_edit.setText(str(model))
    return dialog


@pytest.mark.parametrize("task", ["classify", "obb", "pose"])
def test_dialog_rejects_unsupported_model_task(tmp_path, monkeypatch, task):
    ensure_qapp()
    dialog = _model_dialog(tmp_path, monkeypatch, task)
    for radio in (dialog.bbox_radio, dialog.segmentation_radio):
        radio.setChecked(True)
        assert not dialog.run_button.isEnabled()
        assert "detection and segmentation" in dialog.status_label.text()
    _close(dialog)


def test_dialog_model_type_comes_from_task(tmp_path, monkeypatch):
    """A segmentation model matches segmentation mode only, and a detection
    model bounding boxes only, judged by model.task."""
    ensure_qapp()
    for task, matching, other in (
        ("segment", "segmentation_radio", "bbox_radio"),
        ("detect", "bbox_radio", "segmentation_radio"),
    ):
        dialog = _model_dialog(tmp_path, monkeypatch, task)
        getattr(dialog, matching).setChecked(True)
        assert dialog.run_button.isEnabled(), dialog.status_label.text()
        getattr(dialog, other).setChecked(True)
        assert not dialog.run_button.isEnabled()
        assert "mismatch" in dialog.status_label.text()
        _close(dialog)


def test_dialog_bootstrap_model_must_be_pt(tmp_path, monkeypatch):
    """Only .pt checkpoints record their task, so other formats are refused."""
    ensure_qapp()
    dialog = _model_dialog(tmp_path, monkeypatch, "detect", model_name="best.onnx")
    assert not dialog.run_button.isEnabled()
    assert ".pt" in dialog.status_label.text()

    with patch.object(
        QtWidgets.QFileDialog, "getOpenFileName", return_value=("", "")
    ) as chooser:
        dialog.browse_model()
    file_filter = chooser.call_args.args[3]
    assert "*.pt" in file_filter
    assert "*.onnx" not in file_filter and "*.pth" not in file_filter
    _close(dialog)


# ---------------------------------------------------------------------------
# Area of interest marking
# ---------------------------------------------------------------------------


@pytest.fixture
def aoi_window(monkeypatch):
    ensure_qapp()
    monkeypatch.setattr(sys, "exit", lambda *a, **k: None)
    monkeypatch.setattr(
        "labelling_workflow.area_of_interest_marking.read_image",
        lambda path: np.zeros((100, 100, 3), np.uint8),
    )
    monkeypatch.setattr(
        "labelling_workflow.area_of_interest_marking.show_error_window",
        lambda message, title="Error": pytest.fail(f"unexpected error: {message}"),
    )
    window = PolygonAnnotatorWindow(["a.png", "b.png"], DummyLoop())
    window.show()
    QtWidgets.QApplication.processEvents()
    yield window
    window.close_flag = True
    window.close()


def _draw(window, image_points):
    """Click each image-coordinate point on the window's canvas."""
    canvas = window.canvas
    for ix, iy in image_points:
        pt = canvas.image_to_widget_coords(ix, iy)
        click(canvas, pt.x(), pt.y())


SQUARE = [(20, 20), (80, 20), (80, 80), (20, 80)]


def test_aoi_unclosed_polygon_kept_on_navigation(aoi_window):
    """Moving to another image keeps an unclosed polygon of three or more
    points, closed, and restores it on return."""
    _draw(aoi_window, SQUARE)
    assert aoi_window.canvas.polygons == []  # drawn but not closed

    aoi_window.change_image(1)
    assert len(aoi_window.results["a.png"]) == 1
    assert len(aoi_window.results["a.png"][0]) == 4
    assert aoi_window.canvas.current_polygon["points"] == []

    aoi_window.change_image(-1)
    assert len(aoi_window.canvas.polygons) == 1
    assert aoi_window.canvas.polygons[0]["closed"] is True


def test_aoi_unclosed_polygon_kept_on_finish(aoi_window):
    """Finish keeps an unclosed polygon of three or more points."""
    aoi_window.change_image(1)
    _draw(aoi_window, SQUARE[:3])
    aoi_window.finish_annotation()
    assert aoi_window.results["a.png"] == []
    assert len(aoi_window.results["b.png"]) == 1
    assert len(aoi_window.results["b.png"][0]) == 3


def test_aoi_unclosed_polygon_with_two_points_discarded(aoi_window):
    """Fewer than three points enclose nothing, so they are discarded
    alongside any completed polygons, which are kept."""
    _draw(aoi_window, SQUARE)
    aoi_window.canvas.close_polygon()
    _draw(aoi_window, [(30, 30), (60, 60)])
    aoi_window.finish_annotation()
    assert len(aoi_window.results["a.png"]) == 1
    assert len(aoi_window.results["a.png"][0]) == 4
    assert aoi_window.canvas.current_polygon["points"] == []
