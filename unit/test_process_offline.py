"""Synthetic detections only. No weights, API service or credentials required."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from matchvec import process


def box(label, x1=0, y1=0, x2=20, y2=20):
    return dict(x1=x1, y1=y1, x2=x2, y2=y2, class_name=label, confidence=.98, label=label)


class ProcessTests(unittest.TestCase):
    def test_iou_excludes_pixels_outside_the_crop(self):
        car = box("car")
        self.assertEqual(process.IoU(car, car), 1)
        self.assertEqual(process.IoU(car, box("truck", x1=20, x2=40)), 0)
        self.assertAlmostEqual(process.IoU(car, box("truck", x1=10, x2=30)), 1 / 3)
        empty = box("car", x2=0)
        self.assertEqual(process.IoU(empty, empty), 0)

    def test_only_overlapping_trucks_are_removed(self):
        rows = pd.DataFrame([box("truck"), box("car"), box("bike"), box("truck", x1=4)],
                            index=[1, 1, 2, 3])
        original = rows.copy()
        result = process.filter_by_iou(rows)
        self.assertEqual(list(result.class_name), ["car", "bike", "truck"])
        pd.testing.assert_frame_equal(rows, original)

    def test_size_uses_visible_area_and_valid_coordinates(self):
        rows = pd.DataFrame([box("car", x1=-1), box("car", x1=45, x2=100),
                             box("car", x1=10, y1=10, x2=0, y2=0)])
        clipped = process.filter_by_size(rows, np.zeros((40, 40, 3)))
        self.assertEqual(len(clipped), 1)
        self.assertEqual(clipped.iloc[0].x1, 0)
        self.assertEqual(clipped.iloc[0].surf_ratio, .25)
        self.assertEqual(rows.iloc[0].x1, -1)

    @patch("matchvec.process._classifier")
    @patch("matchvec.process._detector")
    def test_inference_filters_before_classification(self, detector, classifier):
        image = np.zeros((40, 40, 3), dtype=np.uint8)
        detector.return_value.create_df.return_value = pd.DataFrame([box("car"), box("truck")])
        classifier.return_value.prediction.return_value = ([["Example"]], [[.92]])
        self.assertEqual(len(process.predict_objects(image)), 1)
        classifier.assert_not_called()
        predictions = process.predict_class(image)
        self.assertEqual(len(predictions), 1)
        self.assertEqual(predictions[0]["pred"], ["Example"])

    @patch("matchvec.process._classifier")
    @patch("matchvec.process._detector")
    def test_empty_vehicle_result_does_not_load_classifier(self, detector, classifier):
        detector.return_value.create_df.return_value = pd.DataFrame([box("bike")])
        self.assertEqual(process.predict_class(np.zeros((40, 40, 3), dtype=np.uint8)), [])
        classifier.assert_not_called()
