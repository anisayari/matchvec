"""Lambda entry points. Keep uploaded image contents out of logs."""

import base64
import binascii
import json

import cv2
import numpy as np

from matchvec.process import predict_class, predict_objects


def _predict(event, infer):
    encoded = event.get("image")
    if not isinstance(encoded, (str, bytes)) or not encoded:
        return {"statusCode": 400, "body": json.dumps({"error": "Missing image"})}
    try:
        data = base64.b64decode(encoded, validate=True)
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except (ValueError, binascii.Error, cv2.error):
        image = None
    if image is None:
        return {"statusCode": 400, "body": json.dumps({"error": "Invalid image"})}
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return {"statusCode": 200, "body": json.dumps([infer(rgb)])}


def lambda_handler(event, context):
    return _predict(event, predict_objects)


def lambda_handler_classification(event, context):
    return _predict(event, predict_class)
