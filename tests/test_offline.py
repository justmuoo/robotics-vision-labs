"""Offline regression tests using synthetic inputs only."""
import csv
import json
import sys
import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
for folder in ("lab02", "lab09", "lab11/src", "lab16/src"):
    sys.path.insert(0, str(ROOT / folder))

from calibrate_hand_eye_points import solve_rigid_transform_kabsch
from dataset_split import split_dataset
from instruction_utils import clean_and_validate_json
from robot_client import RobotSocketServer
from task3_aruco import aruco_detect, aruco_generate
from transform_module import HandEyeTransformer


class OfflineTests(unittest.TestCase):
    def test_aruco_round_trip(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            aruco_generate(Namespace(name="demo", student_id="007"), output_folder=root)
            aruco_detect(Namespace(image=root / "aruco_ID7.png"), output_folder=root)
            with (root / "aruco_detect_aruco_ID7.csv").open(encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([r["marker_id"] for r in rows], ["7"] * 4)
            self.assertEqual([r["corner"] for r in rows], list("1234"))
            points = [(float(r["x_px"]), float(r["y_px"])) for r in rows]
            np.testing.assert_allclose(points, [(80, 65), (579, 65), (579, 564), (80, 564)], atol=1)

    def test_instruction_validation(self):
        for response, target in [
            ('{"grab":"boxblue"}', "boxblue"),
            ('{"grab":"boxred","grab":"boxgreen"}', "none"),
            ('{"grab":"boxred"} {"grab":"boxblue"}', "none"),
            ('{"grab":"other"}', "none"),
            ('invalid', "none"),
        ]:
            with self.subTest(response=response):
                self.assertEqual(json.loads(clean_and_validate_json(response)), {"grab": target})

    def test_split_preserves_pairs_and_refuses_overwrite(self):
        with TemporaryDirectory() as tmp:
            src = Path(tmp) / "raw"
            out = Path(tmp) / "split"
            for folder, suffix in (("images", ".png"), ("labels", ".txt")):
                (src / folder).mkdir(parents=True)
                for i in range(10):
                    (src / folder / f"{i}{suffix}").touch()
            split_dataset(src, out)
            for name, count in (("train", 7), ("val", 2), ("test", 1)):
                images = {f.stem for f in (out / name / "images").iterdir()}
                labels = {f.stem for f in (out / name / "labels").iterdir()}
                self.assertEqual(images, labels)
                self.assertEqual(len(images), count)
            with self.assertRaises(FileExistsError):
                split_dataset(src, out)

    def test_kabsch(self):
        points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 2., 0.], [0., 0., 3.]])
        rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        offset = np.array([12., -5., 7.])
        transform = solve_rigid_transform_kabsch(points, points @ rotation.T + offset)
        np.testing.assert_allclose(transform[:3, :3], rotation, atol=1e-10)
        np.testing.assert_allclose(transform[:3, 3], offset, atol=1e-10)

    def test_example_is_uncalibrated_and_checks_bounds(self):
        folder = ROOT / "lab16/config"
        cfg = yaml.safe_load((folder / "system_config.example.yaml").read_text(encoding="utf-8"))
        tf = HandEyeTransformer(folder / "hand_eye.example.yaml", cfg["grasp"])
        self.assertFalse(tf.calibrated)
        self.assertTrue(tf.compute_grasp_pose((100, 0, 0)).is_safe)
        self.assertFalse(tf.compute_grasp_pose((10000, 0, 0)).is_safe)

    def test_default_dry_run_opens_no_socket(self):
        with patch("socket.socket", side_effect=AssertionError("unexpected network use")):
            server = RobotSocketServer({})
            result = server.send_pose((1., 2., 3.), (-0., 10., 0.))
            server.close()
        self.assertEqual(result.reply, "DRY_RUN_OK")
        self.assertEqual(result.payload, "1,2,3,0,10,0")


if __name__ == "__main__":
    unittest.main()
