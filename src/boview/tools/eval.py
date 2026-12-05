import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from ultralytics import YOLO

from ..pipeline.frame import PipelineFrame
from ..pipeline.model import load_weight_model
from ..pipeline.model.frame import model_frame
from ..pipeline.postprocess.filter import (
    filter_frame,
)
from ..pipeline.postprocess.frame import align_frame, postprocess_frame
from ..pipeline.preprocess.frame import preprocess_frame
from ..pipeline.setup import load_color_frame, load_depth_frame
from ..pipeline.vision import load_keypoint_model, load_segmentation_model
from ..pipeline.vision.frame import keypoint_frame, segment_frame

DEFAULT_SEG = (
    Path(__file__).resolve().parent.parent / "models" / "segmentation" / "best.pt"
)
DEFAULT_KEY = Path(__file__).resolve().parent.parent / "models" / "keypoint" / "best.pt"
DEFAULT_WEIGHT = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "predictor"
    / "Random_Forest.joblib"
)


def read_weight_label(label_path: str) -> float | None:
    """Reads weight label from a given path

    Args:
        label_path: path to the label, should have <color_frame_name>.txt

    Returns:
        weight_label: loaded float of the labelled weight, None if fails

    Raises:
        ValueError: if the label cannot be loaded
    """
    with open(label_path, "r", encoding="utf-8") as file:
        weight_str = file.read()

        try:
            weight = float(weight_str)
            return weight
        except Exception as e:
            raise ValueError(f"Weight label cannot be loaded: {e}")


def eval_stage(frame: PipelineFrame, metrics: dict):
    """Evaluates a frame at a given stage

    Args:
        frame: a PipelineFrame object at a specific stage
        metrics: dictionary of metrics to be updated with current evals
    """
    stage_time = f"{frame.stage}_time"
    metrics[stage_time] = time.perf_counter()
    metrics["time_elapsed"] = metrics[stage_time] - metrics["start_time"]

    if frame.status == "rejected":
        metrics["rejection_reason"] = frame.rejection_reason


def eval_frame(
    color_frame: np.ndarray,
    depth_frame: np.ndarray,
    camera_height: float,
    segmentation_model: YOLO,
    keypoint_model: YOLO,
    weight_model: Pipeline,
    min_iou: float = 0.85,
    max_percentage_zero: float = 2.0,
    actual_weight: float | None = None,
) -> dict:
    """Evaluates a single frame through the whole pipeline for speed and performance

    Args:
        color_frame: HxWx3 uint8 RGB image, aligned with the depth frame
        depth_frame: HxW nonnegative depth values in millimeters, zero where missing
        camera_height: positive camera height above the floor in millimeters
        segmentation_model: model used for both color and height segmentation
        keypoint_model: pose model with hip keypoints at indices 10 and 14
        weight_model: fitted pipeline using the same conversions as get_features
        min_iou: minimum accepted mask overlap, between 0 and 1
        max_percentage_zero: maximum accepted missing-height percentage, from 0 to 100
        actual_weight: the ground truth weight label

    Returns:
        metrics: dict of evalutation metrics
    """
    metrics = {
        "start_time": time.perf_counter(),
        "last_stage": "start",
        "status": "rejected",
        "time_elapsed": 0.0,
        "camera_height": camera_height,
    }

    frame = preprocess_frame(color_frame, depth_frame, camera_height)
    eval_stage(frame, metrics)
    if frame.status == "rejected":
        return metrics

    frame = segment_frame(frame, segmentation_model)
    eval_stage(frame, metrics)
    if frame.status == "rejected":
        return metrics

    frame = filter_frame(frame, min_iou, max_percentage_zero)
    metrics["percentage_zero"] = frame.percentage_zero
    metrics["mask_iou"] = frame.mask_iou
    eval_stage(frame, metrics)
    if frame.status == "rejected":
        return metrics

    frame = postprocess_frame(frame)
    eval_stage(frame, metrics)
    if frame.status == "rejected":
        return metrics

    frame = keypoint_frame(frame, keypoint_model)
    eval_stage(frame, metrics)
    if frame.status == "rejected":
        return metrics

    frame = align_frame(frame)
    eval_stage(frame, metrics)
    if frame.status == "rejected":
        return metrics

    frame = model_frame(frame, weight_model)
    eval_stage(frame, metrics)
    if frame.status == "rejected":
        return metrics

    metrics["status"] = "accepted"
    metrics["predicted_weight"] = frame.weight

    if actual_weight:
        metrics["actual_weight"] = actual_weight
        error = frame.weight - actual_weight

        metrics["error"] = error
        metrics["abs_error"] = abs(error)
        metrics["rel_error"] = abs(error) / abs(actual_weight)
        metrics["sq_error"] = error**2

    return metrics


def eval_pipeline(
    color_folder, depth_folder, camera_height, label_folder=None, output_csv=None
):
    """Takes matching frames in lexigraphical orders, evaulates the full pipeline for speed and performance, saves in a csv if specified

    Args:
        color_folder: path to the color frame folder
        depth_folder: path to the depth frame folder
        camera_height: positive camera height above the floor in millimeters
        label_folder: optional path to numeric weight labels
        output_csv: optional path to an output csv

    Returns:
        results: dictionary of per-stage and end-to-end average metrics

    Raises:
        ValueError: if file count isn't the same per folder; if an image/label is unable to be read
    """
    segmentation_model = load_segmentation_model(DEFAULT_SEG)
    keypoint_model = load_keypoint_model(DEFAULT_KEY)
    weight_model = load_weight_model(DEFAULT_WEIGHT)

    data = []

    for color_file, depth_file, label_file in zip(
        os.listdir(color_folder),
        os.listdir(depth_folder),
        os.listdir(label_folder)
        if label_folder
        else [None] * len(os.listdir(color_folder)),
        strict=True,
    ):
        color_frame = load_color_frame(color_folder / color_file)
        depth_frame = load_depth_frame(depth_folder / depth_file)
        actual_weight = (
            read_weight_label(label_folder / label_file) if label_file else None
        )

        metrics = eval_frame(
            color_frame=color_frame,
            depth_frame=depth_frame,
            camera_height=camera_height,
            segmentation_model=segmentation_model,
            keypoint_model=keypoint_model,
            weight_model=weight_model,
            actual_weight=actual_weight,
        )
        data.append(metrics)

    df_metrics = pd.DataFrame(data)
    if output_csv:
        df_metrics.to_csv(output_csv, index=False)

    df_predicted = df_metrics.dropna(subset=["predicted_weight"])

    results = {
        "num_frames": len(df_metrics),
        "num_predicted": len(df_predicted),
        "mean_time_s": df_predicted["time_elapsed"].mean(),
        "median_time_s": df_predicted["time_elapsed"].median(),
        "p95_time_s": df_predicted["time_elapsed"].quantile(0.95),
    }

    if label_folder:
        df_labeled = df_metrics.dropna(subset=["actual_weight"])

        errors = {
            "mae": df_labeled["abs_error"].mean(),
            "rmse": df_labeled["sq_error"].mean() ** 0.5,
            "bias": df_labeled["error"].mean(),
            "mape": df_labeled["rel_error"].mean() * 100,
        }
        results.update(errors)

    return results
