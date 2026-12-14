# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Michael Holm
# Developed at Purdue University

import cv2
import numpy as np
from utils import read_image


def crop_and_mask_images(image_paths, aois_dict):
    """
    Mask images so that only the AOI polygons remain visible.
    Everything outside AOIs is black.
    Image dimensions are preserved.

    Args:
        image_paths (list[str]): List of image file paths.
        aois_dict (dict): {image_path: list of polygons},
                          each polygon is a list of [x, y] points.

    Returns:
        dict: {image_path: masked_image (numpy array)}.
    """
    masked_results = {}

    for img_path in image_paths:
        img = read_image(img_path)
        if img is None:
            print(f"Skipping {img_path}: failed to load.")
            continue

        # Polygons with fewer than 3 points enclose nothing, so an image whose
        # AOIs are all degenerate is treated as having no AOI instead of being
        # masked entirely black.
        polygons = [p for p in aois_dict.get(img_path, []) if len(p) >= 3]
        if not polygons:
            masked_results[img_path] = img.copy()
            continue

        mask = np.zeros(img.shape[:2], dtype=np.uint8)

        for poly in polygons:
            poly_np = np.array(poly, dtype=np.int32)
            cv2.fillPoly(mask, [poly_np], 255)

        masked_img = cv2.bitwise_and(img, img, mask=mask)

        masked_results[img_path] = masked_img

    return masked_results
