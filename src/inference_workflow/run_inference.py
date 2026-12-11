# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Michael Holm
# Developed at Purdue University

import json
import numpy as np
import os
import gc
from PyQt5 import QtWidgets, QtCore
from utils import write_image
from labelling_workflow.save_box_results import output_names


def run_yolo_inference(model, cropped_images, save_path, conf, parent=None):
    """Run YOLO inference on each image, save annotated JPEGs and per-image JSON results.

    Each output is named after its source image: <stem>_result.jpg holds the
    annotated image and <stem>_result.json holds
    {"image_path": <absolute source path>, "detections": [...]}.  Stems shared by
    several sources are made unique the same way the labeling workflow does.

    Args:
        model: Loaded Ultralytics YOLO model.
        cropped_images: Ordered dict of {source path: BGR numpy image}.
        save_path: Directory to write the result files into.
        conf: Confidence threshold passed to the model.
        parent: Optional parent widget for the progress dialog.

    Returns:
        List of saved annotated image paths.  It is shorter than cropped_images
        only when the user cancelled, since any failure raises instead.
    """
    saved_images = []
    num_images = len(cropped_images)
    if num_images == 0:
        return saved_images

    names = output_names(list(cropped_images))

    progress = QtWidgets.QProgressDialog(
        "Running inference...", "Cancel", 0, num_images, parent
    )
    progress.setWindowTitle("Inference")
    progress.setWindowModality(QtCore.Qt.WindowModal)
    progress.setMinimumDuration(0)
    progress.setValue(0)
    progress.setMinimumSize(400, 120)

    try:
        os.makedirs(save_path, exist_ok=True)

        for i, (source_path, img) in enumerate(cropped_images.items(), 1):
            QtWidgets.QApplication.processEvents()
            if progress.wasCanceled():
                break

            result = model(np.array(img), conf=conf)

            annotated_img = result[0].plot(img=img, conf=True)

            stem = f"{names[source_path]}_result"
            img_path = os.path.join(save_path, f"{stem}.jpg")
            tmp_path = os.path.join(save_path, f".{stem}.jpg")

            annotated_img = np.ascontiguousarray(annotated_img, dtype=np.uint8)

            if not write_image(tmp_path, annotated_img):
                raise RuntimeError(f"Failed to write temp file {tmp_path}")

            os.replace(tmp_path, img_path)
            del annotated_img

            det_list = []
            boxes = result[0].boxes
            names_by_class = result[0].names
            masks = getattr(result[0], "masks", None)

            saved_images.append(img_path)

            for j, box in enumerate(boxes):
                cls_id = int(box.cls[0].item())
                conf_val = float(box.conf[0].item())
                xyxy = box.xyxy[0].cpu().numpy().tolist()
                label = (
                    names_by_class[cls_id]
                    if names_by_class and cls_id in names_by_class
                    else str(cls_id)
                )

                polygon = None
                if masks is not None and j < len(masks):
                    # masks.xy is already scaled to the original image, so the
                    # polygon matches the bbox above.  masks.data is at the model's
                    # own (letterboxed) resolution and would not.
                    segment = masks.xy[j]
                    if len(segment):
                        polygon = np.asarray(segment).reshape(-1, 2).tolist()

                det_list.append(
                    {
                        "image_index": i,
                        "class_id": cls_id,
                        "class_name": label,
                        "confidence": conf_val,
                        "bbox": xyxy,
                        "segmentation": polygon,
                    }
                )

            json_path = os.path.join(save_path, f"{stem}.json")
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "image_path": os.path.abspath(source_path),
                        "detections": det_list,
                    },
                    f,
                    indent=4,
                )

            del result, boxes, masks, det_list
            gc.collect()
            progress.setValue(i)
    finally:
        # Closed on failure too, or the modal dialog stays up over the error.
        progress.close()

    return saved_images
