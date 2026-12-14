# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Michael Holm
# Developed at Purdue University

import yaml
import os


def create_yaml(dataset_path):
    """Write a YOLO dataset.yaml under dataset_path and return its file path."""
    yaml_file = os.path.join(dataset_path, "dataset.yaml")
    yaml_dict = {
        "path": os.path.abspath(dataset_path),
        "train": "augmented_dataset/images/train",
        "val": "augmented_dataset/images/val",
        # Every label is written with class 0, so the dataset has a single
        # class.  Its name is what inference shows next to each result.
        "nc": 1,
        "names": ["object"],
    }

    with open(yaml_file, "w") as f:
        yaml.dump(yaml_dict, f)

    return yaml_file
