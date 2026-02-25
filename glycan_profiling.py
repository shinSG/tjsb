"""
Glycan Profiling Detection Module
==================================
A pipeline for detecting and annotating peaks in glycan profiling chromatograms.

Pipeline stages:
  Stage 1 - Image preprocessing & axis separation (ROI extraction)
  Stage 2 - Curve digitization (2D pixel → 1D signal)
  Stage 3 - Top-4 landmark peak detection (peaks 4, 8b, 14, 18)
  Stage 4 - Interval secondary peak detection (26 peaks total)
  Stage 5 - Coordinate inverse mapping & visualization
"""

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, peak_widths
from typing import Optional


# ---------------------------------------------------------------------------
# Stage 1 – Image pre-processing & axis separation
# ---------------------------------------------------------------------------

def load_and_preprocess(image_path: str):
    """
    Read the raw chromatogram image and convert it to grayscale.

    Returns
    -------
    img_color : np.ndarray  – original BGR image (for final drawing)
    gray      : np.ndarray  – grayscale version
    """
    img_color = cv2.imread(image_path)
    if img_color is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    gray = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)
    return img_color, gray


def detect_axes(gray: np.ndarray):
    """
    Locate the dominant horizontal (X-axis) and vertical (Y-axis) lines in the
    grayscale image using HoughLinesP on a Canny-edge map.

    Returns
    -------
    x_axis_y : int  – pixel row of the X-axis (bottom of the plot area)
    y_axis_x : int  – pixel column of the Y-axis (left edge of the plot area)
    """
    h, w = gray.shape

    # --- edge detection ---
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blurred, 30, 100)

    # --- morphological approach: detect long horizontal & vertical runs ---
    # Horizontal kernel: looks for long horizontal segments
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (w // 6, 1))
    h_mask = cv2.morphologyEx(edges, cv2.MORPH_OPEN, h_kernel)

    # Vertical kernel: looks for long vertical segments
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, h // 6))
    v_mask = cv2.morphologyEx(edges, cv2.MORPH_OPEN, v_kernel)

    # --- pick the dominant row/column ---
    h_proj = np.sum(h_mask, axis=1)   # sum along columns → per-row score
    v_proj = np.sum(v_mask, axis=0)   # sum along rows    → per-column score

    # X-axis: strongest horizontal line in the lower half of the image
    lower_half = h_proj[h // 2:]
    x_axis_y = int(np.argmax(lower_half) + h // 2)

    # Y-axis: strongest vertical line in the left half of the image
    left_half = v_proj[: w // 2]
    y_axis_x = int(np.argmax(left_half))

    # Fallback: if detection is ambiguous use reasonable defaults
    if h_proj[x_axis_y] < 5:
        x_axis_y = int(h * 0.85)
    if v_proj[y_axis_x] < 5:
        y_axis_x = int(w * 0.08)

    return x_axis_y, y_axis_x


def extract_roi(gray: np.ndarray, x_axis_y: int, y_axis_x: int,
                margin: int = 3):
    """
    Crop the region of interest (the actual plot area) from the grayscale image
    and return it together with the pixel offsets.

    Parameters
    ----------
    margin : extra pixels to trim from the axis lines themselves

    Returns
    -------
    roi        : np.ndarray  – cropped grayscale ROI
    roi_top    : int         – row offset in the original image
    roi_left   : int         – column offset in the original image
    """
    h, w = gray.shape
    roi_top = margin                   # a small top margin
    roi_bottom = x_axis_y - margin     # just above the X-axis
    roi_left = y_axis_x + margin       # just right of the Y-axis
    roi_right = w - margin             # right edge of image

    # Clamp to image boundaries
    roi_top = max(0, roi_top)
    roi_bottom = min(h, roi_bottom)
    roi_left = max(0, roi_left)
    roi_right = min(w, roi_right)

    roi = gray[roi_top:roi_bottom, roi_left:roi_right]
    return roi, roi_top, roi_left


# ---------------------------------------------------------------------------
# Stage 2 – Curve digitization  (2-D pixel → 1-D signal)
# ---------------------------------------------------------------------------

def digitize_curve(roi: np.ndarray):
    """
    Convert the 2-D chromatogram ROI into a 1-D intensity signal.

    Strategy:
      1. Detect axis spine rows (rows where >50 % of pixels are very dark)
         and suppress them.  The topmost spine row marks the upper boundary
         of the actual plot area – any text above it (title, axis label) is
         automatically excluded from curve detection.
      2. Similarly, suppress vertical spine columns.
      3. For each column x, search for the topmost dark pixel **below** the
         last spine row.  This pixel belongs to the chromatogram curve.
         "Dark" is defined relative to each column's range so that the
         method is self-calibrating.
      4. Invert: signal[x] = (search_height - row)  so the curve peak →
         high intensity and the baseline → low intensity.
      5. Fill isolated zero-signal gaps by linear interpolation and smooth
         with a small median filter.

    Returns
    -------
    signal : 1-D np.ndarray of length roi.width
    """
    from scipy.ndimage import median_filter

    roi_h, roi_w = roi.shape

    # --- Detect spine rows & columns ---
    row_dark_frac = (roi < 50).sum(axis=1) / roi_w
    spine_rows = np.where(row_dark_frac > 0.5)[0]

    col_dark_frac = (roi < 50).sum(axis=0) / roi_h
    spine_cols = np.where(col_dark_frac > 0.5)[0]

    # The curve lives below all horizontal spines
    search_start = int(spine_rows[-1]) + 2 if spine_rows.size > 0 else 0
    search_end   = roi_h

    # Make a working copy with spine columns whitened
    cleaned = roi.copy()
    if spine_cols.size > 0:
        cleaned[:, spine_cols] = 255

    search_region = cleaned[search_start:search_end, :]   # view, not copy
    search_height = search_end - search_start

    # --- Per-column: topmost dark pixel in the search region ---
    # Use an adaptive per-column threshold:
    # "dark" means below 40 % of the column's value range  (handles both
    # dark-curve-on-white and gray-scale images)
    signal = np.zeros(roi_w, dtype=float)
    spine_col_set = set(spine_cols.tolist())
    for x in range(roi_w):
        if x in spine_col_set:
            continue
        col = search_region[:, x].astype(float)
        col_min = col.min()
        col_max = col.max()
        if col_max - col_min < 20:
            # Column is nearly uniform → baseline, no visible curve
            signal[x] = 0.0
            continue
        thr = col_min + 0.40 * (col_max - col_min)
        dark_rows = np.where(col <= thr)[0]
        if dark_rows.size > 0:
            signal[x] = search_height - dark_rows[0]
        else:
            signal[x] = 0.0

    # --- Fill gaps by linear interpolation ---
    xs = np.arange(roi_w)
    valid = signal > 0
    if valid.sum() > 2:
        signal = np.interp(xs, xs[valid], signal[valid])

    # --- Smooth out tick-label artifacts ---
    signal = median_filter(signal, size=5).astype(float)

    return signal


# ---------------------------------------------------------------------------
# Stage 3 – Top-4 landmark peak detection
# ---------------------------------------------------------------------------

_LANDMARK_LABELS = ["4", "8b", "14", "18"]


def detect_landmarks(signal: np.ndarray, smooth_sigma: float = 3.0):
    """
    Detect the four highest peaks (landmarks) in the signal and label them,
    in left-to-right order, as peaks 4, 8b, 14, and 18.

    Returns
    -------
    smoothed    : 1-D array – smoothed signal used for detection
    baseline    : 1-D array – estimated baseline
    corrected   : 1-D array – baseline-corrected signal
    landmarks   : list of dicts with keys: label, idx, height
    """
    # Smooth
    smoothed = gaussian_filter1d(signal, sigma=smooth_sigma)

    # Baseline estimation via morphological erosion (rolling-ball-like)
    from scipy.ndimage import minimum_filter1d
    win = max(len(smoothed) // 20, 5)
    baseline = minimum_filter1d(smoothed, size=win)
    baseline = gaussian_filter1d(baseline, sigma=win)

    corrected = np.clip(smoothed - baseline, 0, None)

    # Find all peaks with a minimum prominence
    prominence_threshold = corrected.max() * 0.05
    peaks, props = find_peaks(corrected,
                              prominence=prominence_threshold,
                              distance=len(corrected) // 30)

    if len(peaks) < 4:
        # Relax constraints
        peaks, props = find_peaks(corrected,
                                  prominence=corrected.max() * 0.02,
                                  distance=5)

    if len(peaks) == 0:
        raise RuntimeError("No peaks detected in the signal.")

    # Select top-4 by height
    heights = corrected[peaks]
    top4_idx = np.argsort(heights)[-4:]
    top4_peaks = np.sort(peaks[top4_idx])   # sort by position (left→right)

    landmarks = []
    for label, idx in zip(_LANDMARK_LABELS, top4_peaks):
        landmarks.append({"label": label, "idx": int(idx),
                          "height": float(corrected[idx])})

    return smoothed, baseline, corrected, landmarks


# ---------------------------------------------------------------------------
# Stage 4 – Interval secondary peak detection & 26-peak alignment
# ---------------------------------------------------------------------------

# The 26 canonical glycan peak labels in left-to-right order
GLYCAN_PEAK_LABELS = [
    "1", "2", "3", "4",
    "5", "6", "7", "8a", "8b",
    "9", "10", "11", "12", "13", "14",
    "15", "16a", "16b", "17", "18",
    "19", "20", "21", "22", "23", "24",
]

assert len(GLYCAN_PEAK_LABELS) == 26, "Must have exactly 26 labels"


def _find_secondary_peaks(signal: np.ndarray, lo: int, hi: int,
                          n_target: int, min_prominence_frac: float = 0.03):
    """Find exactly n_target peaks in signal[lo:hi].

    If fewer than n_target peaks are detected, the remaining slots are
    filled with the highest-signal positions inside sub-intervals that are
    not yet covered by an existing peak.
    Always returns an array of exactly n_target global indices.
    """
    if n_target == 0:
        return np.array([], dtype=int)

    seg = signal[lo:hi]
    seg_len = hi - lo
    if seg_len < 3:
        # Not enough room – spread evenly
        positions = np.linspace(lo, hi - 1, n_target, dtype=int)
        return np.unique(np.clip(positions, lo, hi - 1))

    dist = max(seg_len // (n_target + 1), 2)

    # First attempt: with prominence filter
    prom = max(seg.max() * min_prominence_frac, 1.0)
    peaks, _ = find_peaks(seg, prominence=prom, distance=dist)

    # Second attempt: relax prominence
    if len(peaks) < n_target:
        peaks, _ = find_peaks(seg, distance=dist)

    # Third attempt: minimal distance only (most permissive)
    if len(peaks) < n_target:
        peaks, _ = find_peaks(seg, distance=2)

    # If still short, divide the segment into n_target sub-intervals and
    # pick the highest-signal index from each uncovered sub-interval.
    if len(peaks) < n_target:
        # Build sub-interval boundaries
        boundaries = np.linspace(0, seg_len, n_target + 1, dtype=int)
        covered = set(peaks.tolist())
        extra = []
        for k in range(n_target):
            sub_lo = boundaries[k]
            sub_hi = boundaries[k + 1]
            # Skip sub-intervals that already contain a detected peak
            if any(sub_lo <= p < sub_hi for p in covered):
                continue
            if sub_hi <= sub_lo:
                continue
            candidate = int(np.argmax(seg[sub_lo:sub_hi])) + sub_lo
            # Avoid adding a position already very close to an existing peak
            if candidate not in covered and all(abs(candidate - q) > 2
                                                for q in covered):
                extra.append(candidate)
                covered.add(candidate)
        if extra:
            peaks = np.sort(np.concatenate([peaks,
                                            np.array(extra, dtype=int)]))

    # Trim to top n_target by height
    if len(peaks) > n_target:
        heights = seg[peaks]
        keep = np.argsort(heights)[-n_target:]
        peaks = np.sort(peaks[keep])

    return peaks + lo   # shift back to global coordinates


def _split_doublet(signal: np.ndarray, center_idx: int,
                   half_window: int = 30):
    """
    Given an approximate centre position, try to resolve a doublet peak
    (two closely spaced maxima) within [center_idx - half_window,
                                        center_idx + half_window].

    Returns two indices (left_peak, right_peak).  If no doublet is found
    the centre index is returned for both.
    """
    lo = max(0, center_idx - half_window)
    hi = min(len(signal), center_idx + half_window)
    seg = signal[lo:hi]

    prom = seg.max() * 0.10
    peaks, _ = find_peaks(seg, prominence=prom, distance=3)

    if len(peaks) >= 2:
        # Take the two most prominent
        heights = seg[peaks]
        top2 = np.argsort(heights)[-2:]
        p1, p2 = np.sort(peaks[top2])
        return int(p1 + lo), int(p2 + lo)
    elif len(peaks) == 1:
        p = peaks[0] + lo
        return p, p
    else:
        return center_idx, center_idx


def detect_all_peaks(corrected: np.ndarray, landmarks: list):
    """
    Use the 4 landmark peaks as anchors to divide the signal into intervals,
    then find all secondary peaks so that the combined set totals 26.

    Special handling is applied near the 8b and 16/17 region to split
    doublets into 8a+8b and 16a+16b.

    Returns
    -------
    peaks_26 : list of dicts – {'label', 'idx', 'height'} for all 26 peaks,
               sorted left to right.
    valleys  : list of ints  – valley (boundary) positions between peaks
    """
    sig_len = len(corrected)

    # Landmark positions
    lm = {lm["label"]: lm["idx"] for lm in landmarks}
    lm_positions = sorted(lm.values())

    # --- Build a rough set of 26 peaks ---
    # We know the labels and rough distribution:
    #   Before peak-4   : peaks 1, 2, 3           (3 peaks)
    #   4 → 8b          : peaks 5, 6, 7, 8a, 8b   (5 peaks; 4 is anchor)
    #   8b → 14         : peaks 9..13              (5 peaks; 8b,14 anchors)
    #   14 → 18         : peaks 15, 16a, 16b, 17  (4 peaks; 14,18 anchors)
    #   After 18        : peaks 19..24             (6 peaks; 18 is anchor)

    idx4, idx8b, idx14, idx18 = lm["4"], lm["8b"], lm["14"], lm["18"]

    # Guard zone: avoid searching within this many pixels of an anchor boundary
    # so that segment peaks don't accidentally merge with anchor peaks.
    GUARD = 8

    all_peak_idx = []

    # Segment 0: start → peak4  (looking for 3 peaks: 1, 2, 3)
    seg0 = _find_secondary_peaks(corrected, 0, max(1, idx4 - GUARD), 3)
    all_peak_idx.extend(seg0.tolist())

    # Anchor 4
    all_peak_idx.append(idx4)

    # Segment 1: peak4 → peak8b  (looking for 4 peaks: 5, 6, 7, 8a)
    seg1 = _find_secondary_peaks(corrected, idx4 + GUARD, max(idx4 + GUARD + 1, idx8b - GUARD), 4)
    # Try to find doublet 8a+8b near idx8b
    p8a, p8b = _split_doublet(corrected, idx8b, half_window=max(20, (idx8b - idx4) // 4))
    if p8a != p8b:
        # Remove from seg1 any peak too close to p8a / p8b
        seg1 = seg1[np.abs(seg1 - p8a) > 5]
        seg1 = seg1[np.abs(seg1 - p8b) > 5]
        # Keep only 3 from seg1
        if len(seg1) > 3:
            heights = corrected[seg1]
            seg1 = seg1[np.argsort(heights)[-3:]]
        all_peak_idx.extend(sorted(seg1.tolist()))
        all_peak_idx.extend([p8a, p8b])
    else:
        all_peak_idx.extend(sorted(seg1.tolist()))
        all_peak_idx.append(idx8b)

    # Segment 2: peak8b → peak14  (looking for 5 peaks: 9..13)
    seg2 = _find_secondary_peaks(corrected, idx8b + GUARD, max(idx8b + GUARD + 1, idx14 - GUARD), 5)
    all_peak_idx.extend(seg2.tolist())

    # Anchor 14
    all_peak_idx.append(idx14)

    # Segment 3: peak14 → peak18  (looking for 4 peaks: 15, 16a, 16b, 17)
    seg3 = _find_secondary_peaks(corrected, idx14 + GUARD, max(idx14 + GUARD + 1, idx18 - GUARD), 4)
    # Try to find doublet 16a+16b in the middle of this segment
    mid16 = (idx14 + idx18) // 2
    p16a, p16b = _split_doublet(corrected, mid16, half_window=max(20, (idx18 - idx14) // 5))
    if p16a != p16b:
        seg3 = seg3[np.abs(seg3 - p16a) > 5]
        seg3 = seg3[np.abs(seg3 - p16b) > 5]
        if len(seg3) > 2:
            heights = corrected[seg3]
            seg3 = seg3[np.argsort(heights)[-2:]]
        all_peak_idx.extend(sorted(seg3.tolist()))
        all_peak_idx.extend([p16a, p16b])
    else:
        all_peak_idx.extend(sorted(seg3.tolist()))

    # Anchor 18
    all_peak_idx.append(idx18)

    # Segment 4: peak18 → end  (looking for 6 peaks: 19..24)
    seg4 = _find_secondary_peaks(corrected, idx18 + 1, sig_len, 6)
    all_peak_idx.extend(seg4.tolist())

    # --- Deduplicate & sort ---
    all_peak_idx = sorted(set(all_peak_idx))

    # --- Adjust count to exactly 26 ---
    all_peak_idx = _adjust_to_26(corrected, all_peak_idx,
                                 lm_positions, sig_len)

    # Build result list
    peaks_26 = []
    for label, idx in zip(GLYCAN_PEAK_LABELS, all_peak_idx):
        peaks_26.append({"label": label, "idx": int(idx),
                         "height": float(corrected[idx])})

    # --- Find valleys (troughs between consecutive peaks) ---
    valleys = _find_valleys(corrected, all_peak_idx)

    return peaks_26, valleys


def _adjust_to_26(signal: np.ndarray, peak_idx: list,
                  anchor_positions: list, sig_len: int):
    """
    Ensure we have exactly 26 peaks by adding or removing candidates.
    """
    # Remove duplicate / very-close positions (keep the taller one)
    peak_idx = sorted(set(peak_idx))
    cleaned = []
    for p in peak_idx:
        if cleaned and abs(p - cleaned[-1]) < 4:
            if signal[p] > signal[cleaned[-1]]:
                cleaned[-1] = p
        else:
            cleaned.append(p)
    peak_idx = cleaned

    while len(peak_idx) > 26:
        # Remove the shortest non-anchor peak
        heights = [(signal[p], i) for i, p in enumerate(peak_idx)]
        heights_sorted = sorted(heights)
        for h, i in heights_sorted:
            if peak_idx[i] not in anchor_positions:
                peak_idx.pop(i)
                break

    while len(peak_idx) < 26:
        # Find the largest gap and insert a peak there
        gaps = [(peak_idx[i + 1] - peak_idx[i], i)
                for i in range(len(peak_idx) - 1)]
        # Also consider before first and after last
        gaps.append((peak_idx[0], -1))
        gaps.append((sig_len - 1 - peak_idx[-1], len(peak_idx) - 1))

        gaps.sort(reverse=True)
        for gap_size, i in gaps:
            if gap_size < 4:
                break
            if i == -1:
                lo, hi = 0, peak_idx[0]
            elif i == len(peak_idx) - 1:
                lo, hi = peak_idx[-1] + 1, sig_len
            else:
                lo, hi = peak_idx[i] + 1, peak_idx[i + 1]

            seg = signal[lo:hi]
            if len(seg) < 3:
                continue
            candidate = int(np.argmax(seg)) + lo
            if candidate not in peak_idx:
                peak_idx.append(candidate)
                peak_idx.sort()
                break

    return peak_idx[:26]


def _find_valleys(signal: np.ndarray, peak_idx: list):
    """
    For each consecutive pair of peaks find the minimum (valley) position.
    Returns a list of valley indices (len = len(peak_idx) - 1).
    """
    valleys = []
    for i in range(len(peak_idx) - 1):
        lo, hi = peak_idx[i], peak_idx[i + 1]
        seg = signal[lo:hi + 1]
        valley_rel = int(np.argmin(seg))
        valleys.append(lo + valley_rel)
    return valleys


# ---------------------------------------------------------------------------
# Stage 5 – Coordinate inverse mapping & visualization
# ---------------------------------------------------------------------------

def draw_annotations(img_color: np.ndarray,
                     peaks_26: list,
                     valleys: list,
                     roi_top: int,
                     roi_left: int,
                     corrected: np.ndarray,
                     roi_h: int):
    """
    Overlay peak and valley annotations on the original colour image.

    Peak markers  : filled circle + label text drawn above the peak.
    Valley markers: upward-pointing triangle (△).

    The ROI-relative coordinates (column = peak idx, row = roi_h - height)
    are shifted by (roi_left, roi_top) to recover original image coordinates.

    Returns
    -------
    annotated : np.ndarray – copy of img_color with annotations drawn.
    """
    annotated = img_color.copy()

    peak_color   = (0, 0, 220)      # red  (BGR)
    valley_color = (220, 120, 0)    # blue-ish (BGR)
    text_color   = (0, 0, 180)

    font       = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.45
    thickness  = 1
    line_type  = cv2.LINE_AA

    for peak in peaks_26:
        col = peak["idx"]
        # Map height back to ROI row
        height_val = corrected[col]
        row_in_roi = int(roi_h - height_val)
        row_in_roi = max(0, min(roi_h - 1, row_in_roi))

        # Original image coordinates
        ox = col + roi_left
        oy = row_in_roi + roi_top

        # Draw peak circle
        cv2.circle(annotated, (ox, oy), 4, peak_color, -1, lineType=line_type)

        # Draw label above the peak
        label = peak["label"]
        (tw, th), _ = cv2.getTextSize(label, font, font_scale, thickness)
        tx = ox - tw // 2
        ty = oy - 8
        cv2.putText(annotated, label, (tx, ty), font, font_scale,
                    text_color, thickness, line_type)

    # Draw valley triangles
    tri_size = 6
    for v_idx in valleys:
        col = v_idx
        seg_val = corrected[col]
        row_in_roi = int(roi_h - seg_val)
        row_in_roi = max(0, min(roi_h - 1, row_in_roi))

        ox = col + roi_left
        oy = row_in_roi + roi_top

        # Upward-pointing triangle (apex at top)
        pts = np.array([
            [ox,              oy - tri_size],   # apex
            [ox - tri_size,   oy + tri_size],   # bottom-left
            [ox + tri_size,   oy + tri_size],   # bottom-right
        ], dtype=np.int32)
        cv2.drawContours(annotated, [pts], 0, valley_color, 1, line_type)

    return annotated


# ---------------------------------------------------------------------------
# High-level pipeline
# ---------------------------------------------------------------------------

def run_pipeline(image_path: str, output_path: str = "output_annotated.png",
                 smooth_sigma: float = 3.0, debug: bool = False):
    """
    Execute all five stages of the glycan profiling pipeline.

    Parameters
    ----------
    image_path  : path to the input chromatogram image
    output_path : where to save the annotated result
    smooth_sigma: Gaussian smoothing sigma for peak detection
    debug       : if True also save a debug plot of the 1-D signal

    Returns
    -------
    peaks_26 : list of 26 peak dicts
    valleys  : list of valley positions
    """
    # Stage 1
    img_color, gray = load_and_preprocess(image_path)
    x_axis_y, y_axis_x = detect_axes(gray)
    roi, roi_top, roi_left = extract_roi(gray, x_axis_y, y_axis_x)
    roi_h, roi_w = roi.shape

    # Stage 2
    signal = digitize_curve(roi)

    # Stage 3
    smoothed, baseline, corrected, landmarks = detect_landmarks(
        signal, smooth_sigma=smooth_sigma)

    # Stage 4
    peaks_26, valleys = detect_all_peaks(corrected, landmarks)

    # Stage 5
    annotated = draw_annotations(img_color, peaks_26, valleys,
                                 roi_top, roi_left, corrected, roi_h)
    cv2.imwrite(output_path, annotated)
    print(f"Annotated image saved to: {output_path}")

    # Optional debug plot
    if debug:
        _save_debug_plot(corrected, peaks_26, valleys, landmarks,
                         output_path.replace(".png", "_debug.png"))

    return peaks_26, valleys


def _save_debug_plot(corrected, peaks_26, valleys, landmarks, path):
    fig, ax = plt.subplots(figsize=(16, 4))
    ax.plot(corrected, color="steelblue", linewidth=1, label="corrected signal")

    for pk in peaks_26:
        ax.axvline(pk["idx"], color="red", alpha=0.4, linewidth=0.8)
        ax.text(pk["idx"], corrected[pk["idx"]] + corrected.max() * 0.02,
                pk["label"], fontsize=7, ha="center", color="darkred")

    for v in valleys:
        ax.axvline(v, color="orange", alpha=0.3, linewidth=0.6)

    for lm in landmarks:
        ax.plot(lm["idx"], corrected[lm["idx"]], "g^", markersize=8)

    ax.set_title("Glycan Profiling – Peak Detection Debug")
    ax.set_xlabel("Signal index (pixel column)")
    ax.set_ylabel("Corrected intensity")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Debug plot saved to: {path}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Glycan Profiling Detection – annotate chromatogram peaks")
    parser.add_argument("image", help="Path to input chromatogram image")
    parser.add_argument("-o", "--output", default="output_annotated.png",
                        help="Path for the annotated output image")
    parser.add_argument("--sigma", type=float, default=3.0,
                        help="Gaussian smooth sigma (default: 3.0)")
    parser.add_argument("--debug", action="store_true",
                        help="Also save a 1-D signal debug plot")
    args = parser.parse_args()

    peaks, valleys = run_pipeline(args.image, args.output,
                                  smooth_sigma=args.sigma,
                                  debug=args.debug)
    print("\nDetected 26 peaks:")
    for p in peaks:
        print(f"  Peak {p['label']:>4s}  @ index {p['idx']:4d}  "
              f"height={p['height']:.2f}")
    print(f"\nValleys ({len(valleys)}): {valleys}")
