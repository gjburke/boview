"""Testing the different tools for setting up data and models for the pipeline"""

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from boview.pipeline.preprocess import depth_to_height, normalize_height
from boview.pipeline.setup import load_color_frame, load_depth_frame
from boview.tools.dataset import convert_depths

DATA_DIR = Path(__file__).resolve().parent / "data"


def test_convert_depths_success(tmp_path):
    depth_dir = tmp_path / "depth"
    height_dir = tmp_path / "height"

    depth_dir.mkdir()
    height_dir.mkdir()

    test_depth_frame = DATA_DIR / "depth.png"
    depth_path = depth_dir / "depth.png"
    shutil.copy2(test_depth_frame, depth_path)

    height_path = height_dir / "depth.png"
    convert_depths(depth_dir, height_dir, camera_height=3000)

    assert height_path.is_file()

    original_depth_frame = load_depth_frame(test_depth_frame)
    original_height_frame = normalize_height(
        depth_to_height(original_depth_frame, camera_height=3000)
    )
    new_height_frame = load_color_frame(
        height_path
    )  # Because normalizing the height formats it as 3-channel, 0-255 color

    np.testing.assert_array_equal(original_height_frame, new_height_frame)


def test_convert_depths_failure(tmp_path):
    with pytest.raises(FileNotFoundError):
        convert_depths(
            tmp_path / "missing.png", tmp_path / "output.png", camera_height=3000
        )


def test_convert_depths_cli(tmp_path):
    depth_dir = tmp_path / "depth"
    height_dir = tmp_path / "height"

    depth_dir.mkdir()
    height_dir.mkdir()

    test_depth_frame = DATA_DIR / "depth.png"
    depth_path = depth_dir / "depth.png"
    shutil.copy2(test_depth_frame, depth_path)

    height_path = height_dir / "depth.png"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "boview.tools.cli",
            "convert",
            "--depth-folder",
            str(depth_dir),
            "--output-folder",
            str(height_dir),
            "--camera-height",
            "3000",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr
    assert height_path.is_file()

    original_depth_frame = load_depth_frame(test_depth_frame)
    original_height_frame = normalize_height(
        depth_to_height(original_depth_frame, camera_height=3000)
    )
    new_height_frame = load_color_frame(
        height_path
    )  # Because normalizing the height formats it as 3-channel, 0-255 color

    np.testing.assert_array_equal(original_height_frame, new_height_frame)


def test_cli_unknown_command(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "boview.tools.cli",
            "unknown",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 2
