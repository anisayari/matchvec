import base64
import json
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from matchvec import lambda_function


class HandlerTests(unittest.TestCase):
    @patch("matchvec.lambda_function.predict_class")
    def test_bad_image_returns_client_error_before_inference(self, classify):
        for image in (None, {}, "", "not base64", "dGVzdA=="):
            response = lambda_function.lambda_handler_classification({"image": image}, None)
            self.assertEqual(response["statusCode"], 400)
        classify.assert_not_called()

    @patch("matchvec.lambda_function.predict_objects", return_value=[{"label": "car"}])
    def test_detection_uses_rgb_like_the_http_api(self, detect):
        image = np.array([[[0, 0, 255]]], dtype=np.uint8)
        _, data = cv2.imencode(".png", image)
        event = {"image": base64.b64encode(data).decode("ascii")}
        response = lambda_function.lambda_handler(event, None)
        self.assertEqual(response["statusCode"], 200)
        self.assertEqual(json.loads(response["body"]), [[{"label": "car"}]])
        self.assertEqual(detect.call_args[0][0].tolist(), [[[255, 0, 0]]])
