"""Tools for manipulating dataset"""

import os
import random
import shutil
from pathlib import Path

import cv2

from ..pipeline.preprocess import depth_to_height, normalize_height
from ..pipeline.setup import load_depth_frame


def convert_depths(depth_folder: str, output_folder: str, camera_height: int) -> None:
    """Takes a folder of depth images, converts them to height, normalizes them to 3-channel color output, saving in an output folder with the same name

    Args:
        depth_folder: path to the folder of depth images
        output_filer: path to the output folder
        camera_height: the camera height to normalize to

    Raises:
        ValueError: If the source image cannot be loaded
    """

    for file in os.listdir(depth_folder):
        depth_frame_path = os.path.join(depth_folder, file)
        depth_frame = load_depth_frame(depth_frame_path)

        if depth_frame is None:
            raise ValueError(f"Depth frame {depth_frame_path} is not readable")

        height_frame = depth_to_height(depth_frame, camera_height)
        height_normalized = normalize_height(height_frame)

        height_frame_path = os.path.join(output_folder, file)
        cv2.imwrite(height_frame_path, height_normalized)


def transfer_dataset(
    dataset_folder: str,
    output_folder: str,
    image_label_pairs: list[tuple[str, str]],
    split_type: str,
):
    """Takes dataset folder and transfers their specific image-label pairs

    Args:
        dataset_folder: paths to the root folder of datasets, must have subfolders 'images/' and 'labels/'
        output_folder: path to the root of the output dataset folder
        image_label_pairs: paired file names for paired images and labels
        split_type: string of which split this is (train, val, test)
    """
    input_images = dataset_folder / "images"
    input_labels = dataset_folder / "labels"

    output_images = output_folder / "images"
    output_images.mkdir(parents=True, exist_ok=True)
    output_labels = output_folder / "labels"
    output_labels.mkdir(parents=True, exist_ok=True)
    output_text = output_folder / f"{split_type}.txt"

    for image, label in image_label_pairs:
        input_image = input_images / image
        output_image = output_images / image
        shutil.copy2(input_image, output_image)

        input_label = input_labels / label
        output_label = output_labels / label
        shutil.copy2(input_label, output_label)

    with open(output_text, "a") as file:
        for image, _ in image_label_pairs:
            file.write(f"./images/{image}\n")


def combine_datasets(
    dataset_folders: list[str],
    output_folder: str,
    split: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 42,
) -> None:
    """Takes dataset folders and combines them with a given test/val/test split

    Args:
        dataset_folders: paths to the root folders of datasets, must have subfolders 'images/' and 'labels/'
        output_folder: path to the root of the output dataset folder
        split: the train/val/test split, adding up to one

    Raises:
        ValueError: if the split isn't three numbers, if they don't add to 1
    """
    if len(split) != 3:
        raise ValueError("Split is not three numbers")

    train_split, val_split, test_split = split
    if abs((train_split + val_split + test_split) - 1.0) > 1e-8:
        raise ValueError("Split doesn't add to one")

    if train_split < 0 or val_split < 0 or test_split < 0:
        raise ValueError("Split has negative values")

    rand = random.Random(seed)

    for folder_path in dataset_folders:
        image_dir = folder_path / "images"
        label_dir = folder_path / "labels"

        image_files = [image for image in os.listdir(image_dir)]
        if len(image_files) == 0:
            continue
        img_ext = Path(image_files[0]).suffix
        image_files = set(image_files)

        valid_pairs = sorted(
            [
                (f"{Path(label_file).stem}{img_ext}", label_file)
                for label_file in os.listdir(label_dir)
                if f"{Path(label_file).stem}{img_ext}" in image_files
            ]
        )
        rand.shuffle(valid_pairs)

        cut1 = int(len(valid_pairs) * train_split)
        cut2 = int(len(valid_pairs) * (train_split + val_split))
        train_pairs = valid_pairs[:cut1]
        val_pairs = valid_pairs[cut1:cut2]
        test_pairs = valid_pairs[cut2:]

        transfer_dataset(
            dataset_folder=folder_path,
            output_folder=output_folder,
            image_label_pairs=train_pairs,
            split_type="train",
        )
        transfer_dataset(
            dataset_folder=folder_path,
            output_folder=output_folder,
            image_label_pairs=val_pairs,
            split_type="val",
        )
        transfer_dataset(
            dataset_folder=folder_path,
            output_folder=output_folder,
            image_label_pairs=test_pairs,
            split_type="test",
        )
