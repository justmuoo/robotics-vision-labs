"""Calibrate the camera from Experiment 10 chessboard images."""

from pathlib import Path

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parent
CHECKERBOARD = (11, 8)
SQUARE_SIZE = 15.0
CORNER_FLAGS = cv.CALIB_CB_ADAPTIVE_THRESH | cv.CALIB_CB_NORMALIZE_IMAGE
CORNER_CRITERIA = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)


def read_image(path):
    image = cv.imdecode(np.fromfile(path, dtype=np.uint8), cv.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image


def save_image(path, image):
    success, encoded = cv.imencode(path.suffix, image)
    if not success:
        raise ValueError(f"Cannot encode image: {path}")
    encoded.tofile(path)


def detect_corners(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    found, corners = cv.findChessboardCorners(gray, CHECKERBOARD, CORNER_FLAGS)
    if found:
        return cv.cornerSubPix(gray, corners, (11, 11), (-1, -1), CORNER_CRITERIA)
    return None


def save_corner_overview(path, previews):
    columns = 3
    blank = np.full_like(previews[0], 28)
    while len(previews) % columns:
        previews.append(blank)
    rows = [np.hstack(previews[i:i + columns]) for i in range(0, len(previews), columns)]
    save_image(path, np.vstack(rows))


def save_calibration(path, image_size, matrix, distortion, rms, view_errors):
    storage = cv.FileStorage(str(path), cv.FILE_STORAGE_WRITE | cv.FILE_STORAGE_FORMAT_YAML)
    if not storage.isOpened():
        raise OSError(f"Cannot open YAML for writing: {path}")
    try:
        storage.write("camera_model", "pinhole")
        storage.write("distortion_model", "radial-tangential")
        storage.write("image_width", image_size[0])
        storage.write("image_height", image_size[1])
        storage.write("checkerboard_cols", CHECKERBOARD[0])
        storage.write("checkerboard_rows", CHECKERBOARD[1])
        storage.write("square_size_mm", SQUARE_SIZE)
        storage.write("camera_matrix", matrix)
        storage.write("distortion_coefficients", distortion.reshape(1, -1))
        storage.write("calibration_rms", rms)
        storage.write("mean_reprojection_error", float(np.mean(list(view_errors.values()))))
        storage.startWriteStruct("per_image_rms", cv.FileNode_MAP)
        for name, error in view_errors.items():
            storage.write(Path(name).stem, error)
        storage.endWriteStruct()
    finally:
        storage.release()


def main():
    images = sorted((ROOT / "calib_images").glob("calib_*.png"))
    if not images:
        raise FileNotFoundError("No calib_*.png images in calib_images.")

    cols, rows = CHECKERBOARD
    object_points = np.zeros((cols * rows, 3), dtype=np.float32)
    object_points[:, :2] = np.mgrid[:cols, :rows].T.reshape(-1, 2) * SQUARE_SIZE

    image_size = None
    detections = {}
    failures = []
    for path in images:
        image = read_image(path)
        size = (image.shape[1], image.shape[0])
        if image_size is None:
            image_size = size
        if size != image_size:
            raise ValueError(f"{path.name}: {size} differs from {image_size}")
        corners = detect_corners(image)
        if corners is None:
            failures.append(path.name)
            print(f"{path.name}: chessboard not detected")
            continue
        detections[path] = corners

    if len(detections) < 3:
        raise ValueError("At least three successful chessboard views are needed.")
    rms, matrix, distortion, rotations, translations = cv.calibrateCamera(
        [object_points] * len(detections), list(detections.values()), image_size, None, None
    )

    corner_folder = ROOT / "results" / "corners_detected"
    corner_folder.mkdir(parents=True, exist_ok=True)
    view_errors = {}
    previews = []
    for (path, corners), rotation, translation in zip(detections.items(), rotations, translations):
        projected, _ = cv.projectPoints(object_points, rotation, translation, matrix, distortion)
        residual = corners.reshape(-1, 2) - projected.reshape(-1, 2)
        error = float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1))))
        view_errors[path.name] = error
        annotated = read_image(path)
        cv.drawChessboardCorners(annotated, CHECKERBOARD, corners.reshape(-1, 1, 2), True)
        save_image(corner_folder / path.name, annotated)
        thumbnail = cv.resize(annotated, (400, round(400 * image_size[1] / image_size[0])), interpolation=cv.INTER_AREA)
        preview = cv.copyMakeBorder(thumbnail, 30, 5, 5, 5, cv.BORDER_CONSTANT, value=(28, 28, 28))
        cv.putText(preview, f"{path.stem}    {len(corners)} corners", (13, 20),
                   cv.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv.LINE_AA)
        previews.append(preview)
        print(f"{path.name}: {len(corners)} corners, RMS {error:.6f} px")

    save_corner_overview(corner_folder.parent / "corners_overview.png", previews)
    save_calibration(ROOT / "camera_intrinsics.yaml", image_size, matrix, distortion, rms, view_errors)
    print(f"Detected {len(detections)}/{len(images)} images")
    if failures:
        print(f"Failed images: {', '.join(failures)}")
    print(f"Image size: {image_size[0]} x {image_size[1]}")
    print("Camera matrix:\n", matrix)
    print("Distortion [k1, k2, p1, p2, k3]:", distortion.ravel())
    print(f"Global RMS: {rms:.6f} px")
    print(f"Mean per-image RMS: {np.mean(list(view_errors.values())):.6f} px")


if __name__ == "__main__":
    main()
