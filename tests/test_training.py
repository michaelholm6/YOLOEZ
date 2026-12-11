# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Michael Holm
# Developed at Purdue University

"""Tests for the training workflow: continuing from a previous model, the
dataset YAML, augmentation edge cases, per-run temporary folders, the
learning-rate plateau schedule, the training monitor and the setup dialog."""

import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import albumentations as A
import pytest
import torch
import yaml
from PyQt5 import QtWidgets

import training_workflow.apply_augmentations as apply_augmentations
import training_workflow.create_yaml as create_yaml_module
import training_workflow.dataset_chooser as dataset_chooser
import training_workflow.main_training as main_training
import training_workflow.train_model as train_model
from training_workflow.apply_augmentations import augment_yolo_dataset
from training_workflow.get_user_inputs_training import YOLOTrainingDialog
from helpers import ensure_qapp, kept_alive, write_dataset, write_split_dataset


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    """Keep temporary folders under tmp_path and disarm sys.exit."""
    temp_root = tmp_path / "temp"
    temp_root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp_root))
    monkeypatch.setattr("sys.exit", lambda *a, **k: None)
    return temp_root


def _training_inputs(dataset, save_dir, **overrides):
    inputs = {
        "train_split": 0.5,
        "task": "detection",
        "dataset_folder": str(dataset),
        "transformations": {},
        "number_of_augs": 1,
        "save_folder": str(save_dir),
        "model_size": "n",
        "prev_model_path": None,
    }
    inputs.update(overrides)
    return inputs


def _fake_yolo_with_task(task):
    """A YOLO stand-in whose loaded model reports the given Ultralytics task."""

    class FakeYOLO:
        def __init__(self, path):
            self.task = task

    return FakeYOLO


# ---------------------------------------------------------------------------
# Continuing training from a previous model
# ---------------------------------------------------------------------------


def test_previous_model_must_be_a_pt_file(tmp_path):
    """The model picker offers only .pt files, and the dialog refuses others."""
    ensure_qapp()
    dialog = YOLOTrainingDialog()

    offered = []

    def fake_open(parent, caption, directory, file_filter):
        offered.append(file_filter)
        return "", ""

    with patch.object(QtWidgets.QFileDialog, "getOpenFileName", fake_open):
        dialog.browse_prev_model()
    assert offered and "*.pt" in offered[0]
    assert "onnx" not in offered[0].lower()

    # A typed ONNX path disables Run with an explanation, even when the
    # dataset and save folders are fine.
    dataset = tmp_path / "dataset"
    write_dataset(str(dataset), "0 0.5 0.5 0.2 0.2", count=2)
    save_dir = tmp_path / "save"
    save_dir.mkdir()
    onnx = tmp_path / "model.onnx"
    onnx.write_bytes(b"")
    with patch.object(
        QtWidgets.QFileDialog, "getExistingDirectory", return_value=str(dataset)
    ):
        dialog.browse_dataset()
    dialog.save_path_edit.setText(str(save_dir))
    assert dialog.run_button.isEnabled(), dialog.status_label.text()

    dialog.prev_model_edit.setText(str(onnx))
    assert not dialog.run_button.isEnabled()
    assert ".pt" in dialog.status_label.text()

    dialog.close_flag = True
    dialog.close()


def test_previous_model_task_is_checked_before_any_work(tmp_path, _isolated):
    """A previous model of the wrong or an unsupported task stops the run up front."""
    dataset = tmp_path / "dataset"
    write_dataset(str(dataset), "0 0.5 0.5 0.2 0.2", count=2)
    prev = tmp_path / "prev.pt"
    prev.write_bytes(b"")

    def no_work(*a, **k):
        raise AssertionError("the dataset must not be prepared")

    for model_task, expected in (
        ("segment", "segmentation"),
        ("classify", "classify"),
        ("pose", "pose"),
    ):
        reported = []
        with (
            patch("ultralytics.YOLO", _fake_yolo_with_task(model_task)),
            patch.object(main_training, "split_dataset", no_work),
            patch.object(main_training, "augment_yolo_dataset", no_work),
            patch.object(main_training, "run_training", no_work),
            patch.object(
                main_training,
                "show_error_window",
                lambda message, title="Error": reported.append(message),
            ),
        ):
            outcome = main_training.run_training_workflow(
                suppress_instructions=True,
                test_inputs=_training_inputs(
                    dataset, tmp_path / "out", prev_model_path=str(prev)
                ),
            )
        assert outcome is None, model_task
        assert len(reported) == 1, model_task
        assert expected in reported[0], reported[0]

    # A missing model and a non-.pt model are refused without loading anything.
    loaded = []
    for path in (str(tmp_path / "missing.pt"), str(tmp_path / "model.onnx")):
        if path.endswith(".onnx"):
            open(path, "wb").close()
        reported = []
        with (
            patch("ultralytics.YOLO", lambda p: loaded.append(p)),
            patch.object(main_training, "split_dataset", no_work),
            patch.object(
                main_training,
                "show_error_window",
                lambda message, title="Error": reported.append(message),
            ),
        ):
            assert (
                main_training.run_training_workflow(
                    suppress_instructions=True,
                    test_inputs=_training_inputs(
                        dataset, tmp_path / "out", prev_model_path=path
                    ),
                )
                is None
            )
        assert len(reported) == 1, path
    assert loaded == []

    # A matching model goes on to train.
    trained = []
    with (
        patch("ultralytics.YOLO", _fake_yolo_with_task("detect")),
        patch.object(
            main_training,
            "run_training",
            lambda *a, **k: trained.append(k["prev_model_path"]) or True,
        ),
        patch.object(
            main_training,
            "show_error_window",
            lambda message, title="Error": pytest.fail(message),
        ),
    ):
        assert main_training.run_training_workflow(
            suppress_instructions=True,
            test_inputs=_training_inputs(
                dataset, tmp_path / "out", prev_model_path=str(prev)
            ),
        )
    assert trained == [str(prev)]


# ---------------------------------------------------------------------------
# Dataset YAML
# ---------------------------------------------------------------------------


def test_dataset_has_one_class_named_object(tmp_path):
    """Trained models label results "object", and no unused YAML is written."""
    yaml_path = create_yaml_module.create_yaml(str(tmp_path))
    with open(yaml_path) as handle:
        data = yaml.safe_load(handle)
    assert data["nc"] == 1
    assert data["names"] == ["object"]

    source = tmp_path / "source"
    write_dataset(str(source), "0 0.5 0.5 0.2 0.2", count=2)
    out = tmp_path / "prepared"
    assert dataset_chooser.prepare_yolo_dataset(str(source), str(out), 0.5)
    assert not (out / "dataset.yaml").exists()


# ---------------------------------------------------------------------------
# Augmentation edge cases
# ---------------------------------------------------------------------------


def _shift_right(pixels):
    """Build a deterministic transform that moves everything right by pixels."""

    def build(aug_dict, task):
        return A.Compose(
            [A.Affine(translate_px={"x": pixels, "y": 0}, p=1.0)],
            keypoint_params=A.KeypointParams(format="xy", remove_invisible=False),
        )

    return build


def test_polygons_moved_off_the_image_are_dropped(tmp_path, monkeypatch):
    """A polygon pushed outside the image is not written as a border sliver."""
    dataset = tmp_path / "dataset"
    # On a 40 px image a 30 px shift leaves the left polygon partly visible and
    # pushes the right one off completely.
    write_split_dataset(
        str(dataset),
        "0 0.1 0.1 0.3 0.1 0.3 0.3 0.1 0.3\n0 0.6 0.6 0.9 0.6 0.9 0.9 0.6 0.9\n",
    )
    monkeypatch.setattr(apply_augmentations, "build_transform", _shift_right(30))
    out = tmp_path / "out"
    augment_yolo_dataset(str(dataset), {"flip": True}, str(out), 1, "segmentation")

    lines = (out / "labels" / "train" / "img1_aug0.txt").read_text().splitlines()
    assert len(lines) == 1, lines
    xs = [float(v) for v in lines[0].split()[1::2]]
    assert min(xs) < 1.0


def test_degenerate_polygons_are_dropped():
    """Fewer than three distinct points, or almost no area, is not a polygon."""
    clamp = apply_augmentations._clamp_polygon
    assert clamp([(50, 5), (60, 10), (70, 20)], 40, 40) is None
    # Two points survive clamping as one: only two distinct points remain.
    assert clamp([(10, 10), (45, 10), (50, 10), (10, 20)], 40, 40) is not None
    assert clamp([(10, 10), (45, 10), (50, 10)], 40, 40) is None
    # Three distinct points enclosing half a square pixel.
    assert clamp([(40, 10), (40, 20), (39.9, 30)], 40, 40) is None
    kept = clamp([(10, 10), (20, 10), (20, 20)], 40, 40)
    assert kept == pytest.approx([0.25, 0.25, 0.5, 0.25, 0.5, 0.5])


def test_polygon_enclosing_the_image_is_kept():
    """A polygon with every point outside the image can still cover all of it."""
    clamp = apply_augmentations._clamp_polygon
    enclosing = [(-10, -10), (50, -10), (50, 50), (-10, 50)]
    assert clamp(enclosing, 40, 40) == pytest.approx([0, 0, 1, 0, 1, 1, 0, 1])
    # Wholly off one side it clamps to a line along the border, and is dropped.
    assert clamp([(-20, 5), (-10, 5), (-10, 30), (-20, 30)], 40, 40) is None


def test_zero_size_boxes_do_not_abort_augmentation(tmp_path):
    """A box with no width is skipped instead of crashing Albumentations."""
    dataset = tmp_path / "dataset"
    write_split_dataset(str(dataset), "0 0.5 0.5 0 0.2\n0 0.5 0.5 0.2 0.2\n")
    out = tmp_path / "out"
    augment_yolo_dataset(str(dataset), {"flip": True}, str(out), 1, "detection")
    lines = (out / "labels" / "train" / "img1_aug0.txt").read_text().splitlines()
    assert len(lines) == 1, lines


def test_box_lines_are_skipped_in_segmentation(tmp_path):
    """A box line in a segmentation dataset is not turned into a 2-point polygon."""
    dataset = tmp_path / "dataset"
    write_split_dataset(str(dataset), "0 0.1 0.1 0.5 0.1 0.5 0.5\n0 0.5 0.5 0.2 0.2\n")
    out = tmp_path / "out"
    augment_yolo_dataset(str(dataset), {"flip": True}, str(out), 1, "segmentation")
    for split, name in (
        ("train", "img1.txt"),
        ("train", "img1_aug0.txt"),
        ("val", "img1.txt"),
    ):
        lines = (out / "labels" / split / name).read_text().splitlines()
        assert len(lines) == 1, (split, name, lines)
        assert len(lines[0].split()) == 7, lines[0]


# ---------------------------------------------------------------------------
# Temporary folders
# ---------------------------------------------------------------------------


def test_each_run_uses_its_own_temporary_folder(tmp_path, _isolated):
    """A workflow run keeps its data in its own temporary folder and removes it
    afterwards, even when a step fails."""
    dataset = tmp_path / "dataset"
    write_dataset(str(dataset), "0 0.5 0.5 0.2 0.2", count=2)

    seen = {}

    def fake_training(dataset_yaml, *a, **k):
        run_dir = os.path.dirname(dataset_yaml)
        seen["run_dir"] = run_dir
        with open(dataset_yaml) as handle:
            data = yaml.safe_load(handle)
        seen["train_dir"] = os.path.join(data["path"], data["train"])
        seen["train_exists"] = os.path.isdir(seen["train_dir"])
        return True

    with patch.object(main_training, "run_training", fake_training):
        assert main_training.run_training_workflow(
            suppress_instructions=True,
            test_inputs=_training_inputs(dataset, tmp_path / "out"),
        )

    run_dir = seen["run_dir"]
    assert os.path.basename(run_dir).startswith("yoloez_")
    assert os.path.dirname(run_dir) == str(_isolated)
    assert seen["train_exists"]
    assert os.path.commonpath([seen["train_dir"], run_dir]) == run_dir
    assert not os.path.exists(run_dir)

    # A failing step still removes the run's folder.
    def failing_augmentation(*a, **k):
        raise RuntimeError("augmentation failed")

    before = set(os.listdir(_isolated))
    with patch.object(main_training, "augment_yolo_dataset", failing_augmentation):
        with pytest.raises(RuntimeError, match="augmentation failed"):
            main_training.run_training_workflow(
                suppress_instructions=True,
                test_inputs=_training_inputs(dataset, tmp_path / "out"),
            )
    assert set(os.listdir(_isolated)) == before


# ---------------------------------------------------------------------------
# Learning-rate plateau schedule
# ---------------------------------------------------------------------------


def test_plateau_schedule_halves_after_ten_flat_epochs():
    """The multiplier halves after 10 epochs without improvement, down to a floor."""
    schedule = train_model.PlateauLRSchedule(min_multiplier=0.2)
    assert schedule.multiplier == 1.0

    schedule.update(0.5)
    for _ in range(9):
        assert not schedule.update(0.4)
    assert schedule.multiplier == 1.0
    assert schedule.update(0.5)  # equal to the best is not an improvement
    assert schedule.multiplier == 0.5

    # An improvement resets the count.
    for _ in range(5):
        schedule.update(0.4)
    schedule.update(0.6)
    for _ in range(9):
        schedule.update(0.6)
    assert schedule.multiplier == 0.5
    schedule.update(0.6)
    assert schedule.multiplier == 0.25

    # The floor holds no matter how long the plateau lasts.
    for _ in range(50):
        schedule.update(0.1)
    assert schedule.multiplier == 0.2

    # Epochs without a usable fitness are ignored.
    flat = train_model.PlateauLRSchedule(patience=1)
    flat.update(0.5)
    assert not flat.update(None)
    assert not flat.update(float("nan"))
    assert flat.multiplier == 1.0


def _real_scheduler(lr=0.01):
    """An optimizer and LambdaLR set up the way Ultralytics sets them up.

    The second group starts at three times the base rate, as MuSGD's head
    groups do.
    """
    params = [torch.nn.Parameter(torch.zeros(1)), torch.nn.Parameter(torch.zeros(1))]
    optimizer = torch.optim.SGD(
        [{"params": [params[0]]}, {"params": [params[1]], "lr": lr * 3}], lr=lr
    )
    lf = lambda x: max(1 - x / 1e10, 0) * (1.0 - 0.01) + 0.01
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)
    return optimizer, scheduler, lf


@pytest.mark.filterwarnings("ignore:Detected call of:UserWarning")
def test_plateau_schedule_drives_the_optimizer():
    """Attached to a trainer, the multiplier reaches every param group."""
    optimizer, scheduler, lf = _real_scheduler()
    trainer = SimpleNamespace(
        args=SimpleNamespace(lrf=0.01),
        lf=lf,
        scheduler=scheduler,
        optimizer=optimizer,
    )
    schedule = train_model.PlateauLRSchedule(min_multiplier=0.5)
    train_model.attach_plateau_schedule(trainer, schedule)
    assert schedule.min_multiplier == 0.01

    schedule.multiplier = 0.25
    scheduler.step()
    assert [g["lr"] for g in optimizer.param_groups] == pytest.approx([0.0025, 0.0075])
    # Warmup interpolates towards initial_lr * trainer.lf(epoch).
    assert trainer.lf(7) == 0.25


class _FakeTrainer:
    def __init__(
        self, epoch, fitness, metrics, optimizer=None, scheduler=None, lf=None
    ):
        self.epoch = epoch
        self.fitness = fitness
        self.metrics = metrics
        self.stop = False
        self.args = SimpleNamespace(lrf=0.01)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.lf = lf


def _run_monitor(task, epochs, metrics, save_dir="unused"):
    """Run run_training against a fake YOLO and return (gui, start trainer).

    epochs is a list of (epoch, fitness) pairs fed to on_fit_epoch_end.
    """
    optimizer, scheduler, lf = _real_scheduler()
    start = _FakeTrainer(0, None, {}, optimizer, scheduler, lf)

    class FakeYOLO:
        def __init__(self, path):
            self.callbacks = {}

        def add_callback(self, name, func):
            self.callbacks[name] = func

        def train(self, **kwargs):
            start.train_kwargs = kwargs
            if "on_train_start" in self.callbacks:
                self.callbacks["on_train_start"](start)
            for epoch, fitness in epochs:
                self.callbacks["on_fit_epoch_end"](
                    _FakeTrainer(epoch, fitness, metrics)
                )
            return "results"

    captured = []
    with (
        patch.object(train_model, "YOLO", FakeYOLO),
        patch.object(QtWidgets.QApplication, "exec_", MagicMock(return_value=0)),
        patch.object(
            QtWidgets.QWidget, "showMaximized", lambda self: captured.append(self)
        ),
        patch("torch.cuda.is_available", return_value=False),
        patch.object(
            train_model,
            "show_error_window",
            lambda message, title="Error": pytest.fail(message),
        ),
    ):
        assert (
            train_model.run_training(
                dataset_yaml="fake.yaml",
                model_save_dir=save_dir,
                model_size="n",
                task=task,
            )
            == "results"
        )
    QtWidgets.QApplication.processEvents()
    gui = captured[0]
    # Closed but kept referenced, as test_cases does with its monitors.
    gui.closing_programmatically = True
    gui.close()
    kept_alive.append(gui)
    return gui, start


DETECTION_METRICS = {
    "metrics/precision(B)": 0.9,
    "metrics/recall(B)": 0.8,
    "metrics/mAP50-95(B)": 0.7,
    "val/box_loss": 0.1,
    "val/cls_loss": 0.2,
    "val/dfl_loss": 0.3,
}

SEGMENTATION_METRICS = {
    **DETECTION_METRICS,
    "metrics/precision(M)": 0.6,
    "metrics/recall(M)": 0.5,
    "metrics/mAP50-95(M)": 0.4,
    "val/seg_loss": 0.25,
}


@pytest.mark.timeout(60)
@pytest.mark.filterwarnings("ignore:Detected call of:UserWarning")
def test_training_monitor_shows_learning_rate_reductions():
    """The monitor shows the learning rate, which halves on a plateau."""
    ensure_qapp()

    # Epoch 0 sets the best fitness; epochs 1 to 10 do not beat it.
    epochs = [(0, 0.5)] + [(e, 0.4) for e in range(1, 11)]
    gui, start = _run_monitor("detection", epochs, DETECTION_METRICS)
    assert gui.lr_label.text() == "Learning Rate: 0.005"
    assert start.lf(11) == 0.5
    start.scheduler.step()
    assert start.optimizer.param_groups[0]["lr"] == pytest.approx(0.005)

    # Ultralytics' final evaluation repeats the last epoch's callback; that
    # repeat is not a tenth epoch without improvement.
    epochs = [(0, 0.5)] + [(e, 0.4) for e in range(1, 10)] + [(9, 0.4)]
    gui, start = _run_monitor("detection", epochs, DETECTION_METRICS)
    assert gui.lr_label.text() == "Learning Rate: 0.01"
    assert gui.epochs == list(range(10))


def test_optimizer_matches_ultralytics_auto_for_a_nominal_run():
    """The optimizer is the one optimizer=auto picks for a 100-epoch run, not an endless one."""
    # 6400 images is 100 steps per epoch, exactly the 10000-step limit.
    assert train_model.choose_optimizer(20) == ("AdamW", 0.002, 0.9)
    assert train_model.choose_optimizer(6400) == ("AdamW", 0.002, 0.9)
    assert train_model.choose_optimizer(6401) == ("MuSGD", 0.01, 0.9)
    assert train_model.choose_optimizer(20, num_classes=6) == ("AdamW", 0.001, 0.9)


def test_training_images_are_counted_from_the_dataset_yaml(tmp_path):
    """Only image files in the train split count; an unreadable yaml counts as empty."""
    train_dir = tmp_path / "augmented_dataset" / "images" / "train"
    train_dir.mkdir(parents=True)
    for name in ("a.png", "a_aug0.png", "b.JPG", "notes.txt"):
        (train_dir / name).write_bytes(b"")
    yaml_path = tmp_path / "dataset.yaml"
    yaml_path.write_text(
        f"path: {tmp_path.as_posix()}\ntrain: augmented_dataset/images/train\n"
    )
    assert train_model.count_training_images(str(yaml_path)) == 3
    assert train_model.count_training_images(str(tmp_path / "missing.yaml")) == 0


@pytest.mark.timeout(60)
@pytest.mark.filterwarnings("ignore:Detected call of:UserWarning")
def test_training_uses_the_nominal_run_optimizer():
    """model.train gets the chosen optimizer explicitly, with AdamW-safe bias warmup."""
    ensure_qapp()
    epochs = [(0, 0.5)]

    # The fake dataset path has no images, as small a dataset as possible.
    _, start = _run_monitor("detection", epochs, DETECTION_METRICS)
    kwargs = start.train_kwargs
    assert kwargs["epochs"] == int(1e10)
    assert (kwargs["optimizer"], kwargs["lr0"], kwargs["momentum"]) == (
        "AdamW",
        0.002,
        0.9,
    )
    assert kwargs["warmup_bias_lr"] == 0.0

    with patch.object(train_model, "count_training_images", return_value=10_000):
        _, start = _run_monitor("detection", epochs, DETECTION_METRICS)
    assert start.train_kwargs["optimizer"] == "MuSGD"
    assert start.train_kwargs["lr0"] == 0.01


@pytest.mark.timeout(60)
@pytest.mark.filterwarnings("ignore:Detected call of:UserWarning")
def test_training_run_folders_are_numbered_without_a_separator(tmp_path, monkeypatch):
    """Runs go to YOLO_EZ_training, YOLO_EZ_training2, ... whatever Ultralytics' default."""
    ensure_qapp()
    # Newer Ultralytics releases default increment_path's separator to "-".
    real_increment_path = train_model.increment_path
    monkeypatch.setattr(
        train_model,
        "increment_path",
        lambda path, exist_ok=False, sep="-", mkdir=False: real_increment_path(
            path, exist_ok=exist_ok, sep=sep, mkdir=mkdir
        ),
    )
    epochs = [(0, 0.5)]

    _, start = _run_monitor("detection", epochs, DETECTION_METRICS, str(tmp_path))
    kwargs = start.train_kwargs
    assert Path(kwargs["project"]) == tmp_path
    assert kwargs["name"] == "YOLO_EZ_training"
    # exist_ok keeps Ultralytics from renumbering the folder chosen here.
    assert kwargs["exist_ok"] is True

    (tmp_path / "YOLO_EZ_training").mkdir()
    _, start = _run_monitor("detection", epochs, DETECTION_METRICS, str(tmp_path))
    assert start.train_kwargs["name"] == "YOLO_EZ_training2"


@pytest.mark.timeout(60)
def test_training_monitor_shows_mask_metrics_for_segmentation():
    """Segmentation shows mask metrics and the segmentation loss; detection does not."""
    ensure_qapp()

    gui, _ = _run_monitor("segmentation", [(0, 0.5)], SEGMENTATION_METRICS)
    assert gui.precision_label.text() == "Mask Precision: 0.6000"
    assert gui.recall_label.text() == "Mask Recall: 0.5000"
    assert gui.map_label.text().endswith("0.4000")
    assert gui.seg_loss_label.text() == "Validation Segmentation Loss: 0.2500"
    assert gui.seg_loss_data == pytest.approx([0.25])
    assert gui.seg_loss_curve in gui._loss_curves()

    gui, _ = _run_monitor("detection", [(0, 0.5)], DETECTION_METRICS)
    assert gui.precision_label.text() == "Precision: 0.9000"
    assert gui.seg_loss_curve is None
    assert gui.seg_loss_label is None


# ---------------------------------------------------------------------------
# Setup dialog
# ---------------------------------------------------------------------------


def test_typed_dataset_folder_is_scanned(tmp_path):
    """The image list always comes from the folder shown in the path field."""
    ensure_qapp()
    first = tmp_path / "first"
    second = tmp_path / "second"
    write_dataset(str(first), "0 0.5 0.5 0.2 0.2", count=3)
    write_dataset(str(second), "0 0.1 0.1 0.5 0.1 0.5 0.5", count=2)

    dialog = YOLOTrainingDialog()
    with patch.object(
        QtWidgets.QFileDialog, "getExistingDirectory", return_value=str(first)
    ):
        dialog.browse_dataset()
    assert len(dialog.image_files) == 3

    # Typing another folder and leaving the field rescans it.
    dialog.dataset_path_edit.setText(str(second))
    dialog.dataset_path_edit.editingFinished.emit()
    assert len(dialog.image_files) == 2
    assert dialog.task == "segmentation"

    # Pasting a folder without leaving the field still gives its images.
    dialog.dataset_path_edit.setText(str(first))
    values = dialog.get_values()
    assert len(values["image_paths"]) == 3
    assert all(os.path.dirname(p) == str(first) for p in values["image_paths"])

    # Removals survive as long as the field names the same folder.
    dialog.remove_current_image()
    dialog.dataset_path_edit.setText(str(first) + os.sep)
    dialog.dataset_path_edit.editingFinished.emit()
    assert len(dialog.get_values()["image_paths"]) == 2

    # A folder that does not exist leaves nothing to train on.
    dialog.dataset_path_edit.setText(str(tmp_path / "missing"))
    dialog.dataset_path_edit.editingFinished.emit()
    assert dialog.get_values()["image_paths"] == []
    assert not dialog.run_button.isEnabled()

    dialog.close_flag = True
    dialog.close()
