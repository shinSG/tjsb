"""
Tests for the glycan_profiling module.
Run with: python -m pytest test_glycan_profiling.py -v
"""

import pytest
import numpy as np
import cv2
import os
import sys
import tempfile

# Ensure the module can be imported from the repository root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glycan_profiling as gp


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_synthetic_chromatogram(tmp_path, width=900, height=400):
    """Create a minimal synthetic chromatogram PNG file for testing."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    np.random.seed(0)
    peak_positions = [
        0.04, 0.08, 0.13, 0.19,
        0.24, 0.28, 0.32, 0.355, 0.375,
        0.42, 0.46, 0.50, 0.54, 0.58, 0.63,
        0.67, 0.705, 0.73, 0.76, 0.80,
        0.84, 0.86, 0.89, 0.91, 0.94, 0.97,
    ]
    heights = [0.2 + 0.1 * np.random.rand() for _ in range(26)]
    # Make the four landmark peaks taller
    for idx, h in {3: 1.0, 8: 0.85, 14: 0.90, 19: 0.80}.items():
        heights[idx] = h

    x = np.linspace(0, 1, width)
    y = np.zeros(width)
    for pos, h in zip(peak_positions, heights):
        sigma = 0.008 + 0.003 * np.random.rand()
        y += h * np.exp(-0.5 * ((x - pos) / sigma) ** 2)
    y_norm = y / y.max()

    fig, ax = plt.subplots(figsize=(width / 100, height / 100), dpi=100)
    ax.plot(x, y_norm, color="black", linewidth=1.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.15)
    ax.set_xlabel("Retention time (GU)")
    ax.set_ylabel("Fluorescence (RFU)")
    ax.set_title("Synthetic Glycan Chromatogram")
    plt.tight_layout()
    img_path = str(tmp_path / "test_glycan.png")
    plt.savefig(img_path, dpi=100)
    plt.close(fig)
    return img_path


# ---------------------------------------------------------------------------
# Stage-1 tests
# ---------------------------------------------------------------------------

class TestLoadAndPreprocess:
    def test_loads_color_and_gray(self, tmp_path):
        img_path = make_synthetic_chromatogram(tmp_path)
        img_color, gray = gp.load_and_preprocess(img_path)
        assert img_color.ndim == 3, "color image should be 3-D"
        assert gray.ndim == 2, "grayscale should be 2-D"
        assert img_color.shape[:2] == gray.shape

    def test_raises_on_missing_file(self):
        with pytest.raises(FileNotFoundError):
            gp.load_and_preprocess("/nonexistent/image.png")


class TestDetectAxes:
    def test_returns_reasonable_axis_positions(self, tmp_path):
        img_path = make_synthetic_chromatogram(tmp_path)
        _, gray = gp.load_and_preprocess(img_path)
        h, w = gray.shape
        x_axis_y, y_axis_x = gp.detect_axes(gray)
        # X-axis should be in the lower half of the image
        assert h // 3 < x_axis_y < h, f"x_axis_y={x_axis_y} out of range"
        # Y-axis should be in the left third of the image
        assert 0 < y_axis_x < w // 2, f"y_axis_x={y_axis_x} out of range"


class TestExtractROI:
    def test_roi_shape_and_offsets(self, tmp_path):
        img_path = make_synthetic_chromatogram(tmp_path)
        _, gray = gp.load_and_preprocess(img_path)
        x_axis_y, y_axis_x = gp.detect_axes(gray)
        roi, roi_top, roi_left = gp.extract_roi(gray, x_axis_y, y_axis_x)
        h, w = gray.shape
        assert roi.ndim == 2
        assert roi.shape[0] < h, "ROI height must be smaller than full image"
        assert roi.shape[1] < w, "ROI width must be smaller than full image"
        assert 0 <= roi_top < h
        assert 0 <= roi_left < w


# ---------------------------------------------------------------------------
# Stage-2 tests
# ---------------------------------------------------------------------------

class TestDigitizeCurve:
    def test_returns_1d_array_of_roi_width(self, tmp_path):
        img_path = make_synthetic_chromatogram(tmp_path)
        _, gray = gp.load_and_preprocess(img_path)
        x_axis_y, y_axis_x = gp.detect_axes(gray)
        roi, _, _ = gp.extract_roi(gray, x_axis_y, y_axis_x)
        signal = gp.digitize_curve(roi)
        assert signal.ndim == 1
        assert len(signal) == roi.shape[1]

    def test_signal_has_meaningful_variation(self, tmp_path):
        img_path = make_synthetic_chromatogram(tmp_path)
        _, gray = gp.load_and_preprocess(img_path)
        x_axis_y, y_axis_x = gp.detect_axes(gray)
        roi, _, _ = gp.extract_roi(gray, x_axis_y, y_axis_x)
        signal = gp.digitize_curve(roi)
        # Signal should vary by at least 10 % of the ROI height
        assert signal.max() - signal.min() > roi.shape[0] * 0.1


# ---------------------------------------------------------------------------
# Stage-3 tests
# ---------------------------------------------------------------------------

class TestDetectLandmarks:
    def test_returns_four_landmarks(self, tmp_path):
        img_path = make_synthetic_chromatogram(tmp_path)
        _, gray = gp.load_and_preprocess(img_path)
        x_axis_y, y_axis_x = gp.detect_axes(gray)
        roi, _, _ = gp.extract_roi(gray, x_axis_y, y_axis_x)
        signal = gp.digitize_curve(roi)
        _, _, _, landmarks = gp.detect_landmarks(signal)
        assert len(landmarks) == 4

    def test_landmark_labels(self, tmp_path):
        img_path = make_synthetic_chromatogram(tmp_path)
        _, gray = gp.load_and_preprocess(img_path)
        x_axis_y, y_axis_x = gp.detect_axes(gray)
        roi, _, _ = gp.extract_roi(gray, x_axis_y, y_axis_x)
        signal = gp.digitize_curve(roi)
        _, _, _, landmarks = gp.detect_landmarks(signal)
        labels = [lm["label"] for lm in landmarks]
        assert labels == ["4", "8b", "14", "18"]

    def test_landmarks_sorted_left_to_right(self, tmp_path):
        img_path = make_synthetic_chromatogram(tmp_path)
        _, gray = gp.load_and_preprocess(img_path)
        x_axis_y, y_axis_x = gp.detect_axes(gray)
        roi, _, _ = gp.extract_roi(gray, x_axis_y, y_axis_x)
        signal = gp.digitize_curve(roi)
        _, _, _, landmarks = gp.detect_landmarks(signal)
        idxs = [lm["idx"] for lm in landmarks]
        assert idxs == sorted(idxs), "Landmarks must be sorted left-to-right"


# ---------------------------------------------------------------------------
# Stage-4 tests
# ---------------------------------------------------------------------------

class TestDetectAllPeaks:
    @pytest.fixture(autouse=True)
    def setup(self, tmp_path):
        img_path = make_synthetic_chromatogram(tmp_path)
        _, gray = gp.load_and_preprocess(img_path)
        x_axis_y, y_axis_x = gp.detect_axes(gray)
        roi, _, _ = gp.extract_roi(gray, x_axis_y, y_axis_x)
        signal = gp.digitize_curve(roi)
        _, _, corrected, landmarks = gp.detect_landmarks(signal)
        self.corrected = corrected
        self.peaks_26, self.valleys = gp.detect_all_peaks(corrected, landmarks)

    def test_exactly_26_peaks(self):
        assert len(self.peaks_26) == 26

    def test_peak_labels_correct(self):
        labels = [p["label"] for p in self.peaks_26]
        assert labels == gp.GLYCAN_PEAK_LABELS

    def test_peaks_sorted_left_to_right(self):
        idxs = [p["idx"] for p in self.peaks_26]
        assert idxs == sorted(idxs)

    def test_25_valleys(self):
        assert len(self.valleys) == 25

    def test_valleys_between_peaks(self):
        idxs = [p["idx"] for p in self.peaks_26]
        for i, v in enumerate(self.valleys):
            assert idxs[i] <= v <= idxs[i + 1], (
                f"Valley {i} at {v} not between peaks {idxs[i]} and {idxs[i+1]}")

    def test_anchor_labels_present(self):
        labels = {p["label"] for p in self.peaks_26}
        for anchor in ("4", "8b", "14", "18"):
            assert anchor in labels


# ---------------------------------------------------------------------------
# Stage-5 tests
# ---------------------------------------------------------------------------

class TestDrawAnnotations:
    def test_returns_same_shape_as_input(self, tmp_path):
        img_path = make_synthetic_chromatogram(tmp_path)
        img_color, gray = gp.load_and_preprocess(img_path)
        x_axis_y, y_axis_x = gp.detect_axes(gray)
        roi, roi_top, roi_left = gp.extract_roi(gray, x_axis_y, y_axis_x)
        signal = gp.digitize_curve(roi)
        _, _, corrected, landmarks = gp.detect_landmarks(signal)
        peaks_26, valleys = gp.detect_all_peaks(corrected, landmarks)
        annotated = gp.draw_annotations(
            img_color, peaks_26, valleys, roi_top, roi_left,
            corrected, roi.shape[0])
        assert annotated.shape == img_color.shape

    def test_annotations_modify_image(self, tmp_path):
        img_path = make_synthetic_chromatogram(tmp_path)
        img_color, gray = gp.load_and_preprocess(img_path)
        x_axis_y, y_axis_x = gp.detect_axes(gray)
        roi, roi_top, roi_left = gp.extract_roi(gray, x_axis_y, y_axis_x)
        signal = gp.digitize_curve(roi)
        _, _, corrected, landmarks = gp.detect_landmarks(signal)
        peaks_26, valleys = gp.detect_all_peaks(corrected, landmarks)
        annotated = gp.draw_annotations(
            img_color, peaks_26, valleys, roi_top, roi_left,
            corrected, roi.shape[0])
        # The annotated image must differ from the original
        assert not np.array_equal(annotated, img_color)


# ---------------------------------------------------------------------------
# End-to-end pipeline test
# ---------------------------------------------------------------------------

class TestRunPipeline:
    def test_pipeline_produces_output_file(self, tmp_path):
        img_path = make_synthetic_chromatogram(tmp_path)
        out_path = str(tmp_path / "output.png")
        peaks, valleys = gp.run_pipeline(img_path, out_path)
        assert os.path.isfile(out_path), "Output file not created"
        output_img = cv2.imread(out_path)
        assert output_img is not None, "Output file is not a valid image"

    def test_pipeline_returns_26_peaks(self, tmp_path):
        img_path = make_synthetic_chromatogram(tmp_path)
        out_path = str(tmp_path / "output.png")
        peaks, valleys = gp.run_pipeline(img_path, out_path)
        assert len(peaks) == 26

    def test_pipeline_returns_25_valleys(self, tmp_path):
        img_path = make_synthetic_chromatogram(tmp_path)
        out_path = str(tmp_path / "output.png")
        peaks, valleys = gp.run_pipeline(img_path, out_path)
        assert len(valleys) == 25

    def test_pipeline_debug_mode(self, tmp_path):
        img_path = make_synthetic_chromatogram(tmp_path)
        out_path = str(tmp_path / "output.png")
        gp.run_pipeline(img_path, out_path, debug=True)
        debug_path = out_path.replace(".png", "_debug.png")
        assert os.path.isfile(debug_path), "Debug plot not created"
