"""Compare three undistortion methods using Experiment 10 intrinsics."""

import argparse
from pathlib import Path

import cv2 as cv
import numpy as np

from camera_calibration import CHECKERBOARD, ROOT, detect_corners, read_image, save_image


def load_calibration(path):
    storage = cv.FileStorage(str(path), cv.FILE_STORAGE_READ)
    if not storage.isOpened():
        raise OSError(f"Cannot read calibration: {path}")
    try:
        size = (int(storage.getNode("image_width").real()), int(storage.getNode("image_height").real()))
        matrix = storage.getNode("camera_matrix").mat()
        distortion = storage.getNode("distortion_coefficients").mat()
    finally:
        storage.release()
    if matrix is None or matrix.shape != (3, 3) or distortion is None or distortion.size != 5:
        raise ValueError(f"Invalid camera model in {path}")
    return size, matrix, distortion


def edge_residual(image):
    corners = detect_corners(image)
    if corners is None:
        return None
    cols, rows = CHECKERBOARD
    outer_rows = corners.reshape(rows, cols, 2)[[0, -1]].astype(np.float64)
    lower_row = outer_rows[np.argmax(outer_rows[:, :, 1].mean(axis=1))]
    centered = lower_row - lower_row.mean(axis=0)
    _, _, axes = np.linalg.svd(centered, full_matrices=False)
    residual = np.abs(centered @ axes[-1])
    return float(np.sqrt(np.mean(residual**2))), float(np.max(residual))


def comparison_image(images, supported_counts):
    width, height = 650, 555
    panels = []
    for label, image in images.items():
        panel = np.full((height, width, 3), (25, 29, 35), dtype=np.uint8)
        cv.putText(panel, label, (22, 31), cv.FONT_HERSHEY_SIMPLEX, .72, (245, 246, 248), 2, cv.LINE_AA)
        ratio = min((width - 44) / image.shape[1], (height - 86) / image.shape[0])
        dimensions = (round(image.shape[1] * ratio), round(image.shape[0] * ratio))
        preview = cv.resize(image, dimensions, interpolation=cv.INTER_AREA)
        left = (width - dimensions[0]) // 2
        top = 45 + (height - 86 - dimensions[1]) // 2
        panel[top:top + dimensions[1], left:left + dimensions[0]] = preview
        cv.putText(panel, f"{image.shape[1]} x {image.shape[0]}    Valid: {supported_counts[label]:.2%}",
                   (22, height - 15), cv.FONT_HERSHEY_SIMPLEX, .53, (210, 215, 223), 1, cv.LINE_AA)
        panels.append(panel)
    return np.vstack((np.hstack(panels[:2]), np.hstack(panels[2:])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, nargs="?", default=ROOT / "calib_images" / "calib_05.png")
    args = parser.parse_args()
    size, matrix, distortion = load_calibration(ROOT / "camera_intrinsics.yaml")
    original = read_image(args.image)
    if (original.shape[1], original.shape[0]) != size:
        raise ValueError(f"Expected a {size[0]} x {size[1]} image with the original camera settings.")

    new_matrix, roi = cv.getOptimalNewCameraMatrix(matrix, distortion, size, 0, size)
    x, y, width, height = roi
    if width <= 0 or height <= 0:
        raise ValueError(f"Empty valid ROI: {roi}")

    simple = cv.undistort(original, matrix, distortion, None, matrix)
    optimal_full = cv.undistort(original, matrix, distortion, None, new_matrix)
    optimal = optimal_full[y:y + height, x:x + width]
    map_x, map_y = cv.initUndistortRectifyMap(matrix, distortion, None, matrix, size, cv.CV_32FC1)
    remapped = cv.remap(original, map_x, map_y, cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT)

    source_mask = np.full(original.shape[:2], 255, dtype=np.uint8)
    simple_mask = cv.undistort(source_mask, matrix, distortion, None, matrix)
    optimal_mask = cv.undistort(source_mask, matrix, distortion, None, new_matrix)[y:y + height, x:x + width]
    remap_mask = cv.remap(source_mask, map_x, map_y, cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT)
    results = {
        "Original": (original, source_mask),
        "Simple (original K)": (simple, simple_mask),
        "Optimal (alpha=0, cropped)": (optimal, optimal_mask),
        "Remap (original K)": (remapped, remap_mask),
    }
    valid = {label: np.count_nonzero(mask == 255) / mask.size for label, (_, mask) in results.items()}

    output = ROOT / "results" / "undistortion"
    output.mkdir(parents=True, exist_ok=True)
    save_image(output / "undistort_simple.png", simple)
    save_image(output / "undistort_optimal.png", optimal)
    save_image(output / "undistort_remap.png", remapped)
    save_image(output / "comparison.png", comparison_image({label: image for label, (image, _) in results.items()}, valid))

    print(f"Input: {args.image.name}")
    print(f"Optimal ROI (x, y, width, height): {roi}")
    print("Optimal matrix before crop:\n", new_matrix)
    for label, (image, mask) in results.items():
        print(f"{label}: size {image.shape[1]} x {image.shape[0]}, "
              f"fully supported {np.count_nonzero(mask == 255)}/{mask.size} ({valid[label]:.6%})")
        residual = edge_residual(image)
        if residual is not None:
            print(f"  Lower corner row: line RMS {residual[0]:.6f} px, maximum {residual[1]:.6f} px")
    difference = cv.absdiff(simple, remapped)
    print(f"Simple vs Remap: mean absolute channel difference {difference.mean():.6f}, "
          f"maximum {difference.max()}, different pixels {np.count_nonzero(np.any(difference, axis=2))}")


if __name__ == "__main__":
    main()
