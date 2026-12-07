"""End-to-end inspection using the sample images and bundled models."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from boview.pipeline.postprocess.rotate import get_rotation_matrix, rotate_frame
from boview.pipeline.setup import load_color_frame, load_depth_frame
from boview.visualization import data


def test_submit_inspects_frame(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    pytest.importorskip("pyqtgraph")
    from PySide6.QtCore import QEventLoop, QTimer
    from PySide6.QtWidgets import QApplication

    from boview.visualization.window import ViewerWindow

    app = QApplication.instance() or QApplication([])
    viewer = ViewerWindow()
    sample = Path(__file__).resolve().parent / "data"
    viewer.color_path.setText(str(sample / "color.jpg"))
    viewer.depth_path.setText(str(sample / "depth.png"))
    viewer.camera_height.setText("3154")
    viewer.actual_weight.setText("336")

    def wait_for_inspection():
        loop = QEventLoop()
        timer = QTimer()
        timer.setSingleShot(True)
        timer.timeout.connect(loop.quit)
        viewer.worker.finished.connect(loop.quit)
        timer.start(60000)
        if not viewer.worker.isFinished():
            loop.exec()
        timer.stop()
        app.processEvents()
        assert viewer.worker is None
        assert viewer.loading_indicator.isHidden()
        assert viewer.submit_button.isEnabled()
        assert viewer.submit_button.text() == "Submit"
        assert viewer.input_section.isEnabled()

    try:
        with patch(
            "boview.visualization.window.inspect_frame", wraps=data.inspect_frame
        ) as inspect:
            viewer.submit_button.click()
            assert not viewer.loading_indicator.isHidden()
            assert not viewer.submit_button.isEnabled()
            assert viewer.submit_button.text() == "Processing..."
            assert not viewer.input_section.isEnabled()
            wait_for_inspection()

        inspect.assert_called_once_with(
            color_frame=viewer.color_frame,
            depth_frame=viewer.depth_frame,
            camera_height=3154,
            min_iou=0.85,
            max_percentage_zero=2.0,
        )
        assert viewer.result.frames["model"].status == "accepted"
        assert viewer.stage_buttons["model"].isChecked()
        assert sum(button.isChecked() for button in viewer.stage_buttons.values()) == 1
        assert viewer.canvas.base_selector.currentText() == "Color"
        viewer.canvas.overlay_toggles["refined_mask"].click()
        assert viewer.canvas.mask_item.isVisible()
        viewer.canvas.overlay_toggles["keypoints"].click()
        assert viewer.canvas.keypoint_item.isVisible()
        np.testing.assert_allclose(
            np.column_stack(viewer.canvas.keypoint_item.getData()),
            viewer.result.frames["model"].keypoints,
        )
        np.testing.assert_array_equal(
            viewer.canvas.image_item.image, viewer.result.frames["model"].color_frame
        )
        assert viewer.statistics.value_labels["stage"].text() == "model"
        assert viewer.statistics.value_labels["predicted_weight"].text().endswith("kg")
        assert viewer.statistics.value_labels["actual_weight"].text() == "336.0 kg"
        viewer.statistics.features_toggle.click()
        assert not viewer.statistics.features_content.isHidden()

        viewer.stage_buttons["start"].click()
        assert viewer.stage_buttons["start"].isChecked()
        assert not viewer.stage_buttons["model"].isChecked()
        viewer.stage_buttons["start"].click()
        assert viewer.stage_buttons["start"].isChecked()
        app.processEvents()
        np.testing.assert_array_equal(
            viewer.canvas.image_item.image, viewer.color_frame
        )
        assert viewer.statistics.value_labels["stage"].text() == "start"
        assert viewer.statistics.value_labels["predicted_weight"].isHidden()
        assert viewer.statistics.features_toggle.isHidden()
        assert not viewer.canvas.mask_item.isVisible()
        assert viewer.canvas.mask_item.image is None
        assert not viewer.canvas.keypoint_item.isVisible()
        assert len(viewer.canvas.keypoint_item.points()) == 0
        viewer.canvas.base_selector.setCurrentText("Depth")
        assert not viewer.canvas.overlay_toggles["refined_mask"].isEnabled()
        np.testing.assert_array_equal(
            viewer.canvas.image_item.image, viewer.depth_frame
        )
        np.testing.assert_allclose(
            viewer.canvas.image_item.getLevels(), (0, viewer.depth_frame.max())
        )

        viewer.stage_buttons["preprocess"].click()
        viewer.canvas.base_selector.setCurrentText("Height")
        np.testing.assert_array_equal(
            viewer.canvas.image_item.image,
            viewer.result.frames["preprocess"].height_frame,
        )
        viewer.stage_buttons["align"].click()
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

        previous_result = viewer.result
        with (
            patch(
                "boview.visualization.window.inspect_frame",
                side_effect=ValueError("Inspection failed"),
            ),
            patch("boview.visualization.window.QMessageBox.warning") as warning,
        ):
            viewer.submit_button.click()
            wait_for_inspection()
            warning.assert_called_once_with(
                viewer, "Unable to inspect frames", "Inspection failed"
            )
        assert viewer.result is previous_result
    finally:
        if viewer.worker is not None:
            viewer.worker.wait()
            app.processEvents()
        viewer.close()


def test_canvas_overlay_colors_and_missing_outputs(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    pytest.importorskip("pyqtgraph")
    from dataclasses import replace

    from PySide6.QtWidgets import QApplication

    from boview.pipeline.frame import PipelineFrame
    from boview.visualization.canvas import MASK_COLORS, Canvas

    app = QApplication.instance() or QApplication([])
    canvas = Canvas()
    frame = PipelineFrame(
        color_frame=np.zeros((2, 2, 3), dtype=np.uint8),
        height_frame=np.ones((2, 2), dtype=np.uint16),
        camera_height=3154,
        color_mask=np.array([[True, False], [True, False]]),
        height_mask=np.array([[False, True], [True, False]]),
        stage="segment",
    )

    try:
        canvas.display_image(frame, "color", ("color_mask", "height_mask"))
        np.testing.assert_array_equal(
            canvas.mask_item.image,
            [
                [MASK_COLORS["color_mask"], MASK_COLORS["height_mask"]],
                [MASK_COLORS["overlap"], (0, 0, 0, 0)],
            ],
        )
        canvas.display_image(frame, "height", ("refined_mask",))
        np.testing.assert_array_equal(
            canvas.mask_item.image[frame.height_mask],
            [MASK_COLORS["refined_mask"]] * 2,
        )

        points = np.ones((15, 2))
        points[0] = (0, 0)
        points[1, 0] = np.nan
        points[2, 1] = np.inf
        canvas.display_image(replace(frame, keypoints=points), "color", ("keypoints",))
        assert len(canvas.keypoint_item.points()) == 12
        hips = [p for p in canvas.keypoint_item.points() if p.data() in (10, 14)]
        assert len(hips) == 2
        assert all(p.size() == 11 for p in hips)
        assert canvas.keypoint_item.opts["tip"](x=1, y=1, data=10) == "Hip keypoint 10"

        rejected = replace(frame, color_mask=None, status="rejected")
        canvas.display(data.InspectionResult({"segment": rejected}, {}), "segment")
        app.processEvents()
        assert not canvas.overlay_toggles["color_mask"].isEnabled()
        assert canvas.overlay_toggles["height_mask"].isEnabled()
        assert canvas.mask_item.image is None
        assert len(canvas.keypoint_item.points()) == 0
    finally:
        canvas.close()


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
    for stage in ("segment", "filter", "postprocess", "keypoint"):
        np.testing.assert_array_equal(
            result.frames[stage].height_frame, expected_height
        )

    rotation = get_rotation_matrix(result.frames["keypoint"].height_mask)
    rotated_height = rotate_frame(result.frames["preprocess"].height_frame, rotation)
    for stage in ("align", "model"):
        np.testing.assert_array_equal(result.frames[stage].height_frame, rotated_height)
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
