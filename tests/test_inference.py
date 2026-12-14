# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Michael Holm
# Developed at Purdue University

"""Tests for the inference workflow's inputs, outputs and progress handling,
the image folder handling its input dialog shares with the labelling dialog,
and the application-wide handler for uncaught exceptions."""

import json
import os
import sys
import traceback
from unittest.mock import patch

import cv2
import numpy as np
import pytest
import torch
from PyQt5 import QtWidgets
from ultralytics.engine.results import Boxes

import image_folder_preview
import inference_workflow.main_inference as main_inference
import inference_workflow.run_inference as run_inference
import main as main_module
import utils
from inference_workflow.get_user_inputs_inference import InputDialogInference
from inference_workflow.main_inference import run_inference_workflow
from inference_workflow.run_inference import run_yolo_inference
from labelling_workflow.get_user_inputs_labelling import InputDialogLabelling
from helpers import ensure_qapp

HEIGHT, WIDTH = 60, 80


class _FakeResult:
    """One Ultralytics-style result holding a single box."""

    def __init__(self):
        self.boxes = Boxes(
            torch.tensor([[10.0, 10.0, 40.0, 40.0, 0.8, 0.0]]), (HEIGHT, WIDTH)
        )
        self.masks = None
        self.names = {0: "defect"}

    def plot(self, img=None, **kwargs):
        return np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)


def _fake_model(_img, **kwargs):
    return [_FakeResult()]


class _FakeProgress:
    """Stand-in for QProgressDialog that records close() and can cancel."""

    instances = []

    def __init__(self, *args, cancel_after=None, **kwargs):
        self.closed = False
        self.value = 0
        self.cancel_after = cancel_after
        _FakeProgress.instances.append(self)

    def setValue(self, value):
        self.value = value

    def wasCanceled(self):
        return self.cancel_after is not None and self.value >= self.cancel_after

    def close(self):
        self.closed = True

    def __getattr__(self, name):
        return lambda *a, **k: None


def _image():
    return np.full((HEIGHT, WIDTH, 3), 90, dtype=np.uint8)


def _write_images(folder, names):
    os.makedirs(folder, exist_ok=True)
    paths = []
    for name in names:
        path = os.path.join(folder, name)
        cv2.imwrite(path, _image())
        paths.append(path)
    return paths


def _close(dialog):
    dialog.close_flag = True
    dialog.close()


def _runnable_dialog(tmp_path, model_name):
    """An inference dialog with a loaded image folder, an output folder and a model file."""
    images = str(tmp_path / "images")
    _write_images(images, ["a.png"])
    model = tmp_path / model_name
    model.write_bytes(b"not really a model")

    dialog = InputDialogInference()
    with patch.object(
        QtWidgets.QFileDialog, "getExistingDirectory", return_value=images
    ):
        dialog.browse_image()
    dialog.output_path_edit.setText(str(tmp_path / "out"))
    dialog.model_path_edit.setText(str(model))
    return dialog


# ---------------------------------------------------------------------------
# Input dialog
# ---------------------------------------------------------------------------


def test_model_picker_accepts_pt_only(tmp_path):
    """Ultralytics loads .pt checkpoints, so a .pth file is refused."""
    ensure_qapp()

    dialog = _runnable_dialog(tmp_path, "model.pth")
    assert not dialog.run_button.isEnabled()
    assert "YOLO model path is invalid." in dialog.status_label.text()

    # The file dialog offers only .pt files under its model filter.
    filters = []

    def fake_open(parent, caption, directory, file_filter):
        filters.append(file_filter)
        return "", ""

    with patch.object(QtWidgets.QFileDialog, "getOpenFileName", fake_open):
        dialog.browse_model()
    model_filter = filters[0].split(";;")[0]
    assert "*.pt" in model_filter
    assert "*.pth" not in model_filter
    _close(dialog)

    dialog = _runnable_dialog(tmp_path, "model.pt")
    assert dialog.run_button.isEnabled()
    _close(dialog)


def _inference_dialog(tmp_path):
    """An inference dialog with every input but the image folder filled in."""
    model = tmp_path / "model.pt"
    model.write_bytes(b"not really a model")
    dialog = InputDialogInference()
    dialog.output_path_edit.setText(str(tmp_path / "out"))
    dialog.model_path_edit.setText(str(model))
    return dialog


def _labelling_dialog(tmp_path):
    """A labelling dialog with every input but the image folder filled in."""
    dialog = InputDialogLabelling()
    dialog.output_path_edit.setText(str(tmp_path / "out"))
    dialog.bbox_radio.setChecked(True)
    return dialog


@pytest.mark.parametrize(
    "make_dialog",
    [_inference_dialog, _labelling_dialog],
    ids=["inference", "labelling"],
)
def test_typed_image_folder_is_scanned(tmp_path, make_dialog):
    """The images run are always those of the folder the path field shows."""
    ensure_qapp()
    folder_a = str(tmp_path / "a")
    folder_b = str(tmp_path / "b")
    a_images = _write_images(folder_a, ["one.png", "two.png"])
    b_images = _write_images(folder_b, ["x.jpg", "y.png", "z.png"])
    empty = tmp_path / "empty"
    empty.mkdir()

    # Typing a folder without ever browsing loads its images.
    dialog = make_dialog(tmp_path)
    dialog.image_path_edit.setText(folder_b)
    assert dialog.get_values()["image_paths"] == b_images
    assert dialog.run_button.isEnabled(), dialog.status_label.text()
    assert dialog.image_index_label.text() == "Image 1/3"

    # A folder with no images cannot be run.
    dialog.image_path_edit.setText(str(empty))
    assert not dialog.run_button.isEnabled()
    assert "No valid image files" in dialog.status_label.text()
    _close(dialog)

    # Browsing A and then typing B runs on B, not on A.
    dialog = make_dialog(tmp_path)
    with patch.object(
        QtWidgets.QFileDialog, "getExistingDirectory", return_value=folder_a
    ):
        dialog.browse_image()
    assert dialog.get_values()["image_paths"] == a_images
    dialog.image_path_edit.setText(folder_b)
    assert dialog.get_values()["image_paths"] == b_images

    # A path that is not a folder leaves nothing to run.
    dialog.image_path_edit.setText(str(tmp_path / "missing"))
    assert dialog.get_values()["image_paths"] == []
    assert not dialog.run_button.isEnabled()

    # Retyping the folder loads it again.
    dialog.image_path_edit.setText(folder_a)
    assert dialog.get_values()["image_paths"] == a_images
    assert dialog.run_button.isEnabled()

    # An edit that still names the same folder keeps removals the user made.
    dialog.remove_current_image()
    dialog.image_path_edit.setText(folder_a + os.sep)
    assert dialog.get_values()["image_paths"] == a_images[1:]
    _close(dialog)


def test_image_memory_estimate_reads_sizes_from_headers(tmp_path):
    """Each readable image counts as a full-resolution 3-channel array."""
    ensure_qapp()
    paths = _write_images(str(tmp_path), ["a.png", "b.jpg"])
    unreadable = tmp_path / "broken.png"
    unreadable.write_bytes(b"")
    assert utils.estimate_image_memory(paths + [str(unreadable)]) == (
        2 * WIDTH * HEIGHT * 3
    )


@pytest.mark.parametrize(
    "make_dialog",
    [_inference_dialog, _labelling_dialog],
    ids=["inference", "labelling"],
)
def test_memory_warning_follows_available_ram(tmp_path, monkeypatch, make_dialog):
    """The warning depends on the folder's total size against free RAM, once per folder."""
    ensure_qapp()
    folder_a = str(tmp_path / "a")
    folder_b = str(tmp_path / "b")
    _write_images(folder_a, ["one.png", "two.png"])
    _write_images(folder_b, ["x.png"])
    needed_a = 2 * WIDTH * HEIGHT * 3

    warnings = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda parent, title, text: warnings.append(text),
    )
    dialog = make_dialog(tmp_path)

    def browse(folder):
        with patch.object(
            QtWidgets.QFileDialog, "getExistingDirectory", return_value=folder
        ):
            dialog.browse_image()

    # Plenty of free memory: no warning.
    monkeypatch.setattr(image_folder_preview, "available_memory", lambda: needed_a * 4)
    browse(folder_a)
    assert warnings == []

    # The same folder needing more than half the free memory warns, and
    # browsing always rechecks.
    monkeypatch.setattr(image_folder_preview, "available_memory", lambda: needed_a)
    browse(folder_a)
    assert len(warnings) == 1
    assert "2 images" in warnings[0]

    # Committing the folder already checked does not warn again.
    dialog.image_path_edit.editingFinished.emit()
    assert len(warnings) == 1

    # A typed folder is checked once when committed, not on every keystroke.
    monkeypatch.setattr(image_folder_preview, "available_memory", lambda: 1)
    dialog.image_path_edit.setText(folder_b)
    assert len(warnings) == 1
    dialog.image_path_edit.editingFinished.emit()
    dialog.image_path_edit.editingFinished.emit()
    assert len(warnings) == 2
    _close(dialog)


@pytest.mark.parametrize(
    "make_dialog",
    [_inference_dialog, _labelling_dialog],
    ids=["inference", "labelling"],
)
def test_single_large_image_does_not_warn(tmp_path, monkeypatch, make_dialog):
    """A 9 MP image is no reason to warn when it fits easily in memory."""
    ensure_qapp()
    folder = tmp_path / "large"
    folder.mkdir()
    cv2.imwrite(str(folder / "big.png"), np.zeros((3000, 3000, 3), np.uint8))

    warnings = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda parent, title, text: warnings.append(text),
    )
    monkeypatch.setattr(image_folder_preview, "available_memory", lambda: 16 * 10**9)
    dialog = make_dialog(tmp_path)
    with patch.object(
        QtWidgets.QFileDialog, "getExistingDirectory", return_value=str(folder)
    ):
        dialog.browse_image()
    assert warnings == []
    _close(dialog)


# ---------------------------------------------------------------------------
# Output files
# ---------------------------------------------------------------------------


def test_outputs_named_after_source_images(tmp_path):
    """Each result is named after its source and its JSON records that source."""
    ensure_qapp()
    sources = [
        str(tmp_path / "in" / "a.jpg"),
        str(tmp_path / "in" / "a.png"),
        str(tmp_path / "in" / "b.png"),
    ]
    out = tmp_path / "out"

    saved = run_yolo_inference(
        _fake_model, {p: _image() for p in sources}, str(out), conf=0.5
    )

    expected_stems = ["a_jpg_result", "a_png_result", "b_result"]
    assert [os.path.basename(p) for p in saved] == [
        f"{stem}.jpg" for stem in expected_stems
    ]
    for source, stem in zip(sources, expected_stems):
        assert (out / f"{stem}.jpg").is_file()
        data = json.loads((out / f"{stem}.json").read_text(encoding="utf-8"))
        assert data["image_path"] == os.path.abspath(source)
        assert len(data["detections"]) == 1
        detection = data["detections"][0]
        assert detection["class_name"] == "defect"
        assert detection["confidence"] == pytest.approx(0.8, abs=1e-3)
        assert detection["bbox"] == pytest.approx([10.0, 10.0, 40.0, 40.0])
    assert sorted(os.listdir(out)) == sorted(
        f"{stem}{ext}" for stem in expected_stems for ext in (".jpg", ".json")
    )


def _stub_workflow_steps(monkeypatch, shown=None):
    monkeypatch.setattr(
        main_inference,
        "show_instructions",
        lambda message, *a, **k: shown.append(message) if shown is not None else None,
    )
    monkeypatch.setattr(
        main_inference,
        "annotate_images",
        lambda images: ({img: None for img in images}, 1),
    )
    monkeypatch.setattr(
        main_inference,
        "crop_and_mask_images",
        lambda images, aois: {img: _image() for img in images},
    )
    monkeypatch.setattr(main_inference, "YOLO", lambda *a, **k: _fake_model)


def test_each_run_gets_its_own_numbered_folder(tmp_path, monkeypatch):
    """Runs go to YOLO_EZ_inference, YOLO_EZ_inference2, ... and never mix."""
    ensure_qapp()
    shown = []
    _stub_workflow_steps(monkeypatch, shown)

    # Newer Ultralytics releases default increment_path's separator to "-".
    # The folder names must not depend on that default.
    real_increment_path = main_inference.increment_path
    monkeypatch.setattr(
        main_inference,
        "increment_path",
        lambda path, exist_ok=False, sep="-", mkdir=False: real_increment_path(
            path, exist_ok=exist_ok, sep=sep, mkdir=mkdir
        ),
    )
    sources = _write_images(str(tmp_path / "in"), ["cat.jpg", "dog.png"])
    out = tmp_path / "out"
    out.mkdir()
    leftover = out / "result_1.json"
    leftover.write_text("[]")

    inputs = {
        "image_paths": sources,
        "YOLO_model": "fake_model.pt",
        "YOLO_confidence": 0.25,
        "output_folder": str(out),
    }
    run_inference_workflow(suppress_instructions=False, test_inputs=inputs)
    run_inference_workflow(suppress_instructions=False, test_inputs=inputs)

    for run_name in ("YOLO_EZ_inference", "YOLO_EZ_inference2"):
        run = out / run_name
        assert sorted(os.listdir(run)) == [
            "cat_result.jpg",
            "cat_result.json",
            "dog_result.jpg",
            "dog_result.json",
        ]
        data = json.loads((run / "cat_result.json").read_text(encoding="utf-8"))
        assert data["image_path"] == os.path.abspath(sources[0])

    # Files already in the chosen folder are left alone.
    assert sorted(os.listdir(out)) == [
        "YOLO_EZ_inference",
        "YOLO_EZ_inference2",
        "result_1.json",
    ]
    assert leftover.read_text() == "[]"

    # The completion message names the run's own folder.
    assert "Inference complete!" in shown[-1]
    assert str(out / "YOLO_EZ_inference2") in shown[-1]


# ---------------------------------------------------------------------------
# Progress dialog
# ---------------------------------------------------------------------------


def test_cancelled_run_is_reported(tmp_path, monkeypatch):
    """Cancelling stops the run and the final message says so, with the count."""
    ensure_qapp()
    shown = []
    _stub_workflow_steps(monkeypatch, shown)
    _FakeProgress.instances.clear()
    monkeypatch.setattr(
        run_inference.QtWidgets,
        "QProgressDialog",
        lambda *a, **k: _FakeProgress(*a, cancel_after=1, **k),
    )
    sources = _write_images(str(tmp_path / "in"), ["a.png", "b.png", "c.png"])

    run_inference_workflow(
        suppress_instructions=False,
        test_inputs={
            "image_paths": sources,
            "YOLO_model": "fake_model.pt",
            "YOLO_confidence": 0.25,
            "output_folder": str(tmp_path / "out"),
        },
    )

    assert sorted(os.listdir(tmp_path / "out" / "YOLO_EZ_inference")) == [
        "a_result.jpg",
        "a_result.json",
    ]
    assert "Inference complete!" not in shown[-1]
    assert "cancelled" in shown[-1]
    assert "1 of 3" in shown[-1]
    assert _FakeProgress.instances[0].closed


def test_progress_dialog_closed_when_inference_fails(tmp_path, monkeypatch):
    """An exception partway through still closes the progress dialog."""
    ensure_qapp()
    _FakeProgress.instances.clear()
    monkeypatch.setattr(run_inference.QtWidgets, "QProgressDialog", _FakeProgress)
    calls = []

    def failing_model(img, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("model failed")
        return [_FakeResult()]

    with pytest.raises(RuntimeError, match="model failed"):
        run_yolo_inference(
            failing_model,
            {"a.png": _image(), "b.png": _image(), "c.png": _image()},
            str(tmp_path / "out"),
            conf=0.5,
        )
    assert _FakeProgress.instances[0].closed


# ---------------------------------------------------------------------------
# Uncaught exceptions
# ---------------------------------------------------------------------------


def _exception_info():
    try:
        raise ValueError("boom")
    except ValueError:
        return sys.exc_info()


@pytest.fixture
def hook_env(monkeypatch):
    """Patch the error dialog and sys.exit, recording what the hook does."""
    env = {"shown": [], "exits": [], "dialog": None}

    def fake_show(message, title="Error", details=None):
        env["shown"].append((title, message, details))
        if env["dialog"] is not None:
            env["dialog"]()

    monkeypatch.setattr(main_module, "show_error_window", fake_show)
    monkeypatch.setattr(sys, "exit", lambda code=0: env["exits"].append(code))
    monkeypatch.setattr(main_module, "_handling_uncaught_exception", False)
    return env


def test_uncaught_exception_shows_error_and_exits(hook_env):
    """The hook shows the type, message and traceback, then exits with code 1."""
    main_module._handle_uncaught_exception(*_exception_info())

    assert len(hook_env["shown"]) == 1
    title, message, details = hook_env["shown"][0]
    assert "ValueError: boom" in message
    assert details.startswith("Traceback (most recent call last):")
    assert "_exception_info" in details
    assert 'raise ValueError("boom")' in details
    assert hook_env["exits"] == [1]


def test_uncaught_exception_hook_cannot_recurse(hook_env):
    """A slot raising while the dialog is open, or the dialog failing, does not loop."""

    def dialog_fails():
        # Another slot raises while the error dialog runs its event loop.
        main_module._handle_uncaught_exception(*_exception_info())
        raise RuntimeError("dialog broke")

    hook_env["dialog"] = dialog_fails
    main_module._handle_uncaught_exception(*_exception_info())

    assert len(hook_env["shown"]) == 1
    assert hook_env["exits"] == [1]


def test_keyboard_interrupt_keeps_default_handling(hook_env, monkeypatch):
    """Ctrl+C is passed to the default hook, without a dialog or exit code 1."""
    defaults = []
    monkeypatch.setattr(sys, "__excepthook__", lambda *info: defaults.append(info[0]))
    try:
        raise KeyboardInterrupt
    except KeyboardInterrupt:
        info = sys.exc_info()

    main_module._handle_uncaught_exception(*info)

    assert defaults == [KeyboardInterrupt]
    assert hook_env["shown"] == []
    assert hook_env["exits"] == []


def test_hook_installed_only_for_the_real_run(monkeypatch):
    """The hook is set while main() runs the app, not at import or in test mode."""
    ensure_qapp()
    original = sys.excepthook
    assert original is not main_module._handle_uncaught_exception

    assert main_module.main(test_mode=True) == 0
    assert sys.excepthook is original

    during_run = []
    monkeypatch.setattr(
        main_module, "YOLO_EZ_main", lambda: during_run.append(sys.excepthook)
    )
    assert main_module.main() == 0
    assert during_run == [main_module._handle_uncaught_exception]
    assert sys.excepthook is original


def test_error_window_shows_details(monkeypatch):
    """Details given to show_error_window go behind "Show Details..."."""
    ensure_qapp()
    seen = []

    def fake_exec(box):
        seen.append((box.text(), box.detailedText()))
        return 0

    monkeypatch.setattr(QtWidgets.QMessageBox, "exec_", fake_exec)
    details = "".join(traceback.format_exception(*_exception_info()))
    utils.show_error_window("summary", title="Oops", details=details)
    utils.show_error_window("plain")

    assert seen == [("summary", details), ("plain", "")]
