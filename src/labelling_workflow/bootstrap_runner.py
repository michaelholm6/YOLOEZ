# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Michael Holm
# Developed at Purdue University

from ultralytics import YOLO
import numpy as np
import cv2
from utils import SUPPORTED_MODEL_TASKS, show_error_window, unsupported_task_message

# The annotation mode each dataset task is labelled in.
ANNOTATION_MODE_FOR_DATASET_TASK = {
    "detection": "bounding_box",
    "segmentation": "segmentation",
}


def annotation_mode_for_task(task):
    """Return the annotation mode for an Ultralytics task name, or None if YOLOEZ does not support it."""
    return ANNOTATION_MODE_FOR_DATASET_TASK.get(SUPPORTED_MODEL_TASKS.get(task))


def polygon_to_contour(polygon, image_shape):
    """Convert an (N, 2) float polygon in image pixels to an (N, 1, 2) int32 contour.

    Points are rounded and clipped to the image, and consecutive duplicates that
    rounding creates are dropped. Returns None when the polygon encloses no
    area, as with fewer than three points or points along one line.
    """
    points = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
    if len(points) == 0:
        return None

    h, w = image_shape[:2]
    points = np.rint(points)
    points[:, 0] = np.clip(points[:, 0], 0, w - 1)
    points[:, 1] = np.clip(points[:, 1], 0, h - 1)
    points = points.astype(np.int32)

    keep = np.ones(len(points), dtype=bool)
    keep[1:] = np.any(points[1:] != points[:-1], axis=1)
    points = points[keep]
    if len(points) > 1 and np.array_equal(points[0], points[-1]):
        points = points[:-1]

    contour = points.reshape(-1, 1, 2)
    if len(points) < 3 or cv2.contourArea(contour) == 0:
        return None
    return contour


def run_yolo_on_crops(
    images_dict, model_path, confidence_threshold=0.5, annotation_mode="bounding_box"
):
    """Run a YOLO model on cropped images and return per-image contours or bounding boxes.

    Args:
        images_dict: Ordered dict of {image_path: numpy BGR image}.
        model_path: Path to the YOLO .pt weights file.
        confidence_threshold: Minimum confidence for a detection to be included.
        annotation_mode: "segmentation" returns polygon contours; "bounding_box" returns rectangle contours.

    Returns:
        Dict {image_path: list of OpenCV contours (each shape (N,1,2) int32)}.
        The dict is empty when the model's task is unsupported or does not
        match annotation_mode; an error is shown and labelling continues
        without bootstrapped annotations.
    """

    model = YOLO(model_path)

    task = getattr(model, "task", None)
    model_type = annotation_mode_for_task(task)

    if model_type is None:
        show_error_window(
            unsupported_task_message(task, "bootstrapping model")
            + "\n\nLabelling will continue without bootstrapped annotations.",
            title="Unsupported Model Type",
        )
        return {}

    if model_type != annotation_mode:
        show_error_window(
            f"The bootstrapping model produces {model_type.replace('_', ' ')} "
            f"annotations, but the annotation mode is "
            f"{annotation_mode.replace('_', ' ')}.\n\n"
            "Labelling will continue without bootstrapped annotations.",
            title="Model Type Mismatch",
        )
        return {}

    results_dict = {}

    for img_path, img in images_dict.items():
        results = model.predict(img, verbose=False, conf=confidence_threshold)
        result = results[0]
        contours_list = []

        if annotation_mode == "segmentation":
            if result.masks is None:
                results_dict[img_path] = []
                continue

            # masks.xy holds polygons already mapped back to the original
            # image, accounting for the letterbox padding the model input had.
            # masks.data is at the padded model resolution, so resizing it
            # straight to the image size shifts non-square images.
            for polygon in result.masks.xy:
                contour = polygon_to_contour(polygon, img.shape)
                if contour is not None:
                    contours_list.append(contour)

        else:
            if result.boxes is not None:
                for box in result.boxes.xyxy:
                    x1, y1, x2, y2 = map(int, box)
                    contour = np.array(
                        [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.int32
                    ).reshape((-1, 1, 2))
                    contours_list.append(contour)

        results_dict[img_path] = contours_list

    return results_dict
