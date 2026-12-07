"""End-to-end inspection using the sample images and bundled models."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from boview.pipeline.setup import load_color_frame, load_depth_frame
from boview.visualization import data


def test_submit_inspects_frame(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    pytest.importorskip("pyqtgraph")
    from PySide6.QtWidgets import QApplication

    from boview.visualization.window import ViewerWindow

    app = QApplication.instance() or QApplication([])
    viewer = ViewerWindow()
    sample = Path(__file__).resolve().parent / "data"
    viewer.color_path.setText(str(sample / "color.jpg"))
    viewer.depth_path.setText(str(sample / "depth.png"))
    viewer.camera_height.setText("3154")
    viewer.actual_weight.setText("336")

    try:
        with patch(
            "boview.visualization.window.inspect_frame", wraps=data.inspect_frame
        ) as inspect:
            viewer.submit_button.click()

        inspect.assert_called_once_with(
            color_frame=viewer.color_frame,
            depth_frame=viewer.depth_frame,
            camera_height=3154,
            min_iou=0.85,
            max_percentage_zero=2.0,
        )
        assert viewer.result.frames["model"].status == "accepted"
        assert viewer.canvas.base_selector.currentText() == "Color"
        viewer.canvas.overlay_toggles["refined_mask"].click()
        assert "Overlays: Refined mask" in viewer.canvas.display_summary.text()
        np.testing.assert_array_equal(
            viewer.canvas.image_item.image, viewer.result.frames["model"].color_frame
        )
        assert viewer.statistics.value_labels["stage"].text() == "model"
        assert viewer.statistics.value_labels["predicted_weight"].text().endswith("kg")
        assert viewer.statistics.value_labels["actual_weight"].text() == "336.0 kg"
        viewer.statistics.features_toggle.click()
        assert not viewer.statistics.features_content.isHidden()

        viewer.stage_selector.setCurrentText("start")
        app.processEvents()
        np.testing.assert_array_equal(
            viewer.canvas.image_item.image, viewer.color_frame
        )
        assert viewer.statistics.value_labels["stage"].text() == "start"
        assert viewer.statistics.value_labels["predicted_weight"].isHidden()
        assert viewer.statistics.features_toggle.isHidden()
        viewer.canvas.base_selector.setCurrentText("Depth")
        assert "Base image: Depth" in viewer.canvas.display_summary.text()
        assert "Overlays: None" in viewer.canvas.display_summary.text()
        assert not viewer.canvas.overlay_toggles["refined_mask"].isEnabled()
        np.testing.assert_array_equal(
            viewer.canvas.image_item.image, viewer.depth_frame
        )
        np.testing.assert_allclose(
            viewer.canvas.image_item.getLevels(), (0, viewer.depth_frame.max())
        )

        viewer.stage_selector.setCurrentText("preprocess")
        viewer.canvas.base_selector.setCurrentText("Height")
        np.testing.assert_array_equal(
            viewer.canvas.image_item.image,
            viewer.result.frames["preprocess"].height_frame,
        )
        viewer.stage_selector.setCurrentText("align")
        assert viewer.canvas.base_selector.currentText() == "Height"
        np.testing.assert_array_equal(
            viewer.canvas.image_item.image, viewer.result.frames["align"].height_frame
        )
        viewer.canvas.base_selector.setCurrentText("Color")
        np.testing.assert_array_equal(
            viewer.canvas.image_item.image, viewer.result.frames["align"].color_frame
        )
        np.testing.assert_allclose(viewer.canvas.image_item.getLevels(), (0, 255))
        inspect.assert_called_once()
    finally:
        viewer.close()


def test_inspect_sample_frame():
    sample = Path(__file__).resolve().parent / "data"
    color = load_color_frame(str(sample / "color.jpg"))
    depth = load_depth_frame(str(sample / "depth.png"))
    color_before = color.copy()
    depth_before = depth.copy()
    result = data.inspect_frame(
        color_frame=color,
        depth_frame=depth,
        camera_height=3154,
    )

    stages = [
        "start",
        "preprocess",
        "segment",
        "filter",
        "postprocess",
        "keypoint",
        "align",
        "model",
    ]
    assert list(result.frames) == stages
    assert list(result.timings) == stages

    # Each stage has its own status and finite, consistent timing measurements.
    previous_elapsed = 0.0
    for stage in stages:
        frame = result.frames[stage]
        statistics = data.get_statistics(result, stage, actual_weight=336)
        timing = result.timings[stage]
        duration = timing["stage_time_s"]
        elapsed = timing["elapsed_time_s"]

        assert frame.stage == statistics["stage"] == stage
        assert (
            frame.status
            == statistics["status"]
            == ("accepted" if stage == "model" else "pending")
        )
        assert "rejection_reason" not in statistics
        assert statistics["camera_height"] == 3154
        assert np.isfinite([duration, elapsed]).all()
        assert 0 <= duration <= elapsed
        assert elapsed >= previous_elapsed
        assert duration <= elapsed - previous_elapsed + 1e-9
        assert statistics["stage_time_s"] == duration
        assert statistics["elapsed_time_s"] == elapsed
        previous_elapsed = elapsed

        if stage != "model":
            for name in (
                "predicted_weight",
                "total_time_s",
                "features",
                "error",
                "abs_error",
                "sq_error",
                "rel_error",
            ):
                assert name not in statistics

    assert result.timings["start"] == {"stage_time_s": 0.0, "elapsed_time_s": 0.0}

    # Original inputs remain unchanged; preprocessing converts raw depth to height.
    np.testing.assert_array_equal(result.frames["start"].color_frame, color_before)
    np.testing.assert_array_equal(result.frames["start"].height_frame, depth_before)
    np.testing.assert_array_equal(color, color_before)
    np.testing.assert_array_equal(depth, depth_before)
    expected_height = np.where(
        depth_before == 0, 0, np.maximum(3154 - depth_before.astype(float), 0)
    )
    np.testing.assert_array_equal(
        result.frames["preprocess"].height_frame, expected_height
    )
    assert result.frames["start"].color_mask is None
    assert result.frames["segment"].mask_iou is None
    assert result.frames["postprocess"].keypoints is None
    assert result.frames["keypoint"].keypoints is not None

    # Quality statistics become available at filtering and pass default thresholds.
    filtered = data.get_statistics(result, "filter")
    assert 0.85 <= filtered["mask_iou"] <= 1
    assert 0 <= filtered["percentage_zero"] <= 2
    assert "mask_iou" not in data.get_statistics(result, "segment")
    assert "percentage_zero" not in data.get_statistics(result, "segment")

    # Overall timing and prediction errors agree with the final saved frame.
    final = result.frames["model"]
    statistics = data.get_statistics(result, "model", actual_weight=336)
    assert len(final.features) == 20
    assert np.isfinite(list(final.features.values())).all()
    assert statistics["features"] == final.features
    assert statistics["predicted_weight"] == final.weight
    assert statistics["actual_weight"] == 336
    error = final.weight - 336
    assert statistics["error"] == pytest.approx(error)
    assert statistics["abs_error"] == pytest.approx(abs(error))
    assert statistics["sq_error"] == pytest.approx(error**2)
    assert statistics["rel_error"] == pytest.approx(abs(error) / 336)
    assert statistics["abs_error"] < 10
    total = statistics["total_time_s"]
    assert total == result.timings["model"]["elapsed_time_s"] > 0
    assert sum(t["stage_time_s"] for t in result.timings.values()) <= total + 1e-9
    assert "error" not in data.get_statistics(result, "model")
