"""Testing the different tools for setting up data and models for the pipeline"""

import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from boview.pipeline.preprocess import depth_to_height, normalize_height
from boview.pipeline.setup import load_color_frame, load_depth_frame
from boview.tools import convert_depths, eval_pipeline, tune_model
from boview.tools.cli import main

DATA_DIR = Path(__file__).resolve().parent / "data"

# convert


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


# tuning


def test_tune_model_yaml(tmp_path):
    config = tmp_path / "args.yaml"
    config.write_text("epochs: 10\nbatch: 16\n")

    with patch("boview.tools.tuning.YOLO") as mock_yolo:
        tune_model("base.pt", "data.yaml", config)

        mock_yolo.return_value.train.assert_called_once_with(
            data="data.yaml", cfg=config
        )


def test_tune_model_no_yaml():
    with patch("boview.tools.tuning.YOLO") as mock_yolo:
        tune_model("base.pt", "data.yaml")

        mock_yolo.return_value.train.assert_called_once_with(data="data.yaml", cfg=None)


def test_tune_model_cli(tmp_path):
    config = tmp_path / "args.yaml"
    model = tmp_path / "model.py"
    data = tmp_path / "data.yaml"
    config.write_text("epochs: 10\nbatch: 16\n")

    with patch("boview.tools.tuning.YOLO") as mock_yolo:
        exit_code = main(
            [
                "tune",
                "--base-model",
                str(model),
                "--dataset-yaml",
                str(data),
                "--args-yaml",
                str(config),
            ]
        )

        assert exit_code == 0

        mock_yolo.return_value.train.assert_called_once_with(data=data, cfg=config)


# eval


def test_eval_pipeline(tmp_path):
    depth_dir = tmp_path / "depth"
    color_dir = tmp_path / "color"

    depth_dir.mkdir()
    color_dir.mkdir()

    test_depth_frame = DATA_DIR / "depth.png"
    test_color_frame = DATA_DIR / "color.jpg"
    depth_frame_path = depth_dir / "depth.png"
    color_frame_path = color_dir / "color.png"
    shutil.copy2(test_depth_frame, depth_frame_path)
    shutil.copy2(test_color_frame, color_frame_path)

    camera_height = 3154

    results = eval_pipeline(
        color_folder=color_dir, depth_folder=depth_dir, camera_height=camera_height
    )

    assert results["num_frames"] == 1
    assert results["mean_time_s"] > 0

    label_dir = tmp_path / "label"
    label_dir.mkdir()
    label_path = label_dir / "label.txt"
    with open(label_path, "w") as file:
        file.write("336")

    csv_path = tmp_path / "results.csv"

    results = eval_pipeline(
        color_folder=color_dir,
        depth_folder=depth_dir,
        camera_height=camera_height,
        label_folder=label_dir,
        output_csv=csv_path,
    )

    assert csv_path.is_file()
    assert results["num_frames"] == 1
    assert results["mae"] < 10


def test_eval_pipeline_cli(tmp_path):
    depth_dir = tmp_path / "depth"
    color_dir = tmp_path / "color"

    depth_dir.mkdir()
    color_dir.mkdir()

    test_depth_frame = DATA_DIR / "depth.png"
    test_color_frame = DATA_DIR / "color.jpg"
    depth_frame_path = depth_dir / "depth.png"
    color_frame_path = color_dir / "color.png"
    shutil.copy2(test_depth_frame, depth_frame_path)
    shutil.copy2(test_color_frame, color_frame_path)

    camera_height = 3154

    label_dir = tmp_path / "label"
    label_dir.mkdir()
    label_path = label_dir / "label.txt"
    with open(label_path, "w") as file:
        file.write("336")

    csv_path = tmp_path / "results.csv"

    exit_code = main(
        [
            "eval",
            "--color-folder",
            str(color_dir),
            "--depth-folder",
            str(depth_dir),
            "--camera-height",
            str(camera_height),
            "--label-folder",
            str(label_dir),
            "--output-csv",
            str(csv_path),
        ]
    )
    assert exit_code == 0
    assert csv_path.is_file()


# cli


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
