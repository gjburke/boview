"""Tools for manipulating dataset"""

import os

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
