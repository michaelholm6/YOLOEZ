# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Michael Holm
# Developed at Purdue University

from ultralytics import YOLO
from ultralytics.utils.files import increment_path
import os
from utils import show_error_window, show_instructions
from labelling_workflow.area_of_interest_marking import annotate_images
from labelling_workflow.crop_and_mask import crop_and_mask_images
from inference_workflow.get_user_inputs_inference import get_user_inference_inputs
from inference_workflow.run_inference import run_yolo_inference
from inference_workflow.inference_viewer import view_images


def run_inference_workflow(
    trained_model_path=None, suppress_instructions=False, test_inputs=None
):
    """
    Main method for performing inference with a trained YOLO model.

    Args:
        trained_model_path (str): Path to the trained YOLO .pt model file.
        suppress_instructions (bool): If True, skips showing instructions to the user.
    """
    if test_inputs is None:
        if not suppress_instructions:
            show_instructions(
                "Welcome to the Inference Workflow!\n\n"
                "In this workflow, you will select images, optionally crop them to areas of interest, "
                "and run inference using a trained YOLO model to detect objects in the images.\n\n"
                "In the following screen, you will provide the necessary inputs to proceed."
            )

        inputs = get_user_inference_inputs()

    else:
        inputs = test_inputs

    if not inputs:
        return

    image_paths = inputs["image_paths"]
    if not image_paths:
        show_error_window(
            "No images were selected, so there is nothing to run inference on.",
            title="No Images",
        )
        return

    if not suppress_instructions:
        show_instructions(
            f"You selected {len(image_paths)} image(s).\n\n"
            "Next, you can optionally crop each image to an area of interest.\n"
            "If you do not wish to crop an image, simply leave it unmarked and proceed.\n\n"
            "When finished, click the 'Finish' button to continue.\n"
            "Closing the window with the X exits the workflow."
        )

    areas_of_interest, _ = annotate_images(image_paths)

    cropped_images = crop_and_mask_images(image_paths, areas_of_interest)

    if not suppress_instructions:
        show_instructions(
            f"Preprocessing complete! {len(cropped_images)} image(s) ready for inference.\n\n"
        )

    trained_model_path = inputs["YOLO_model"]

    model = YOLO(trained_model_path)

    save_path = inputs["output_folder"]

    os.makedirs(save_path, exist_ok=True)

    # Each run gets its own folder, numbered the way training numbers its runs
    # (YOLO_EZ_inference, YOLO_EZ_inference2, ...), so results from different
    # runs never mix.  Creating it now reserves the name.  The separator is
    # given explicitly because Ultralytics' default changed between versions
    # (YOLO_EZ_inference2 in older releases, YOLO_EZ_inference-2 in newer ones).
    run_folder = str(
        increment_path(os.path.join(save_path, "YOLO_EZ_inference"), sep="", mkdir=True)
    )

    result_images = run_yolo_inference(
        model, cropped_images, run_folder, inputs["YOLO_confidence"]
    )

    # run_yolo_inference raises on failure, so fewer results means the user
    # cancelled partway through.
    cancelled = len(result_images) < len(cropped_images)

    if not suppress_instructions:
        if cancelled:
            show_instructions(
                f"Inference was cancelled after {len(result_images)} of "
                f"{len(cropped_images)} image(s). You will now be shown the "
                "results that were saved.\n\n"
            )
        else:
            show_instructions(
                "The inference process is complete! You will now be shown the results.\n\n"
            )

    if test_inputs is None:
        view_images(result_images)

    if not suppress_instructions:
        if cancelled:
            summary = (
                "Inference was cancelled.\n\n"
                f"{len(result_images)} of {len(cropped_images)} image(s) were "
                "processed before cancelling.\n\n"
            )
        else:
            summary = "Inference complete!\n\n"
        show_instructions(
            f"{summary}Results saved to: {run_folder}\n\nYOLOEZ will now close."
        )
