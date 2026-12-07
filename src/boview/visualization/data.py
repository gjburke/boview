"""Saved processing stages, display rules, and inspection statistics."""

from dataclasses import dataclass
from functools import cache, partial
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.pipeline import Pipeline
from ultralytics import YOLO

from ..pipeline.frame import PipelineFrame
from ..pipeline.model import load_weight_model, model_frame
from ..pipeline.postprocess import align_frame, filter_frame, postprocess_frame
from ..pipeline.preprocess import preprocess_frame
from ..pipeline.vision import (
    keypoint_frame,
    load_keypoint_model,
    load_segmentation_model,
    segment_frame,
)

COLORS = ["red", "green", "blue"]
SHAPES = {"Circle": "o", "Square": "s", "Triangle": "t"}

STAGE_OPTIONS = {
    "start": {"bases": ("color", "depth"), "overlays": ()},
    "preprocess": {"bases": ("color", "height"), "overlays": ()},
    "segment": {
        "bases": ("color", "height"),
        "overlays": ("color_mask", "height_mask"),
    },
    "filter": {
        "bases": ("color", "height"),
        "overlays": ("color_mask", "height_mask"),
    },
    "postprocess": {
        "bases": ("color", "height"),
        "overlays": ("refined_mask",),
    },
    "keypoint": {
        "bases": ("color", "height"),
        "overlays": ("refined_mask", "keypoints"),
    },
    "align": {"bases": ("height",), "overlays": ("refined_mask", "keypoints")},
    "model": {"bases": ("height",), "overlays": ("refined_mask", "keypoints")},
}
# At start, depth is stored in height_frame. From postprocess onward,
# refined_mask refers to height_mask. These rules limit display options;
# the viewer must also check that the requested arrays are available.


@dataclass(frozen=True)
class InspectionResult:
    """Stores reached stages and their processing durations in seconds.

    Attributes:
        frames: stage names mapped to snapshots, including a rejected final stage
        timings: per-stage stage_time_s and cumulative elapsed_time_s; model
            loading is excluded and the unprocessed start stage has zero times

    Snapshots share unchanged arrays, which should be treated as read-only.
    """

    frames: dict[str, PipelineFrame]
    timings: dict[str, dict[str, float]]


@cache
def _load_models() -> tuple[YOLO, YOLO, Pipeline]:
    """Loads the packaged default models once for reuse across inspections."""
    models = Path(__file__).resolve().parent.parent / "models"
    return (
        load_segmentation_model(models / "segmentation" / "best.pt"),
        load_keypoint_model(models / "keypoint" / "best.pt"),
        load_weight_model(models / "predictor" / "Random_Forest.joblib"),
    )


def inspect_frame(
    color_frame: np.ndarray,
    depth_frame: np.ndarray,
    camera_height: float,
    min_iou: float = 0.85,
    max_percentage_zero: float = 2.0,
) -> InspectionResult:
    """Processes one image pair and saves each reached stage for inspection.

    Args:
        color_frame: HxWx3 uint8 RGB image aligned with the depth frame
        depth_frame: HxW nonnegative depth in millimeters, zero where missing
        camera_height: positive camera height above the floor in millimeters
        min_iou: minimum accepted mask overlap, between 0 and 1
        max_percentage_zero: maximum missing-height percentage, from 0 to 100

    Returns:
        result: start, preprocess, segment, filter, postprocess, keypoint, align,
            and model snapshots in order, stopping after a rejected stage.
            Only start stores raw depth in height_frame; later frames store height.

    Raises:
        ValueError: invalid inputs or thresholds; unexpected processing and model
            loading errors propagate to the caller
    """
    if not 0 <= min_iou <= 1 or not 0 <= max_percentage_zero <= 100:
        raise ValueError("min_iou must be 0 to 1 and max_percentage_zero 0 to 100")

    segmentation_model, keypoint_model, weight_model = _load_models()
    frame = PipelineFrame(color_frame, depth_frame, camera_height, stage="start")
    frames = {"start": frame}
    timings = {"start": {"stage_time_s": 0.0, "elapsed_time_s": 0.0}}

    start_time = perf_counter()
    frame = preprocess_frame(color_frame, depth_frame, camera_height)
    end_time = perf_counter()
    frames[frame.stage] = frame
    timings[frame.stage] = {
        "stage_time_s": end_time - start_time,
        "elapsed_time_s": end_time - start_time,
    }

    stages = (
        partial(segment_frame, model=segmentation_model),
        partial(filter_frame, min_iou=min_iou, max_percentage_zero=max_percentage_zero),
        postprocess_frame,
        partial(keypoint_frame, model=keypoint_model),
        align_frame,
        partial(model_frame, model=weight_model),
    )

    for stage in stages:
        if frame.status == "rejected":
            break

        stage_time = perf_counter()
        frame = stage(frame)
        end_time = perf_counter()
        frames[frame.stage] = frame
        timings[frame.stage] = {
            "stage_time_s": end_time - stage_time,
            "elapsed_time_s": end_time - start_time,
        }

    return InspectionResult(frames, timings)


def get_statistics(
    result: InspectionResult,
    stage: str,
    actual_weight: float | None = None,
) -> dict:
    """Prepares sidebar values for one stage without changing saved results.

    Args:
        result: saved inspection frames and timings
        stage: reached stage to inspect
        actual_weight: optional finite, nonnegative weight in prediction units

    Returns:
        statistics: stage diagnostics and timings; overall prediction, total time,
            and errors appear only for an accepted model stage. Relative error is
            a fraction and is omitted for a zero actual weight. Unavailable values
            are omitted, and actual weight can be displayed at any stage.

    Raises:
        KeyError: the selected stage was not reached
        ValueError: actual_weight is negative or nonfinite
    """
    if actual_weight is not None and (
        not np.isfinite(actual_weight) or actual_weight < 0
    ):
        raise ValueError("actual_weight must be finite and nonnegative")

    frame = result.frames[stage]
    statistics = {
        "stage": stage,
        "status": frame.status,
        "camera_height": frame.camera_height,
        **result.timings[stage],
    }

    for name in ("rejection_reason", "mask_iou", "percentage_zero"):
        value = getattr(frame, name)
        if value is not None:
            statistics[name] = value

    if frame.features is not None:
        statistics["features"] = dict(frame.features)
    if actual_weight is not None:
        statistics["actual_weight"] = actual_weight

    if stage == "model" and frame.status == "accepted" and frame.weight is not None:
        statistics["predicted_weight"] = frame.weight
        statistics["total_time_s"] = result.timings[stage]["elapsed_time_s"]

        if actual_weight is not None:
            error = frame.weight - actual_weight
            statistics["error"] = error
            statistics["abs_error"] = abs(error)
            statistics["sq_error"] = error**2
            if actual_weight != 0:
                statistics["rel_error"] = abs(error) / actual_weight

    return statistics
