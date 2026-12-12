import os
from functools import lru_cache
from importlib import import_module
from typing import List, Union

import numpy as np
import pandas as pd
from PIL import Image

from matchvec.utils import timeit


@lru_cache(maxsize=1)
def _detector():
    """Load weights only for actual inference, never when importing helpers."""
    name = os.environ["DETECTION_MODEL"]
    if name not in ("ssd", "yolo", "retina"):
        raise ValueError("Unsupported detection model")
    return import_module("matchvec." + name + "_detection").Detector()


@lru_cache(maxsize=1)
def _classifier():
    backend = os.environ["BACKEND"]
    if backend not in ("onnx", "torch"):
        raise ValueError("Unsupported classification backend")
    return import_module("matchvec.classification_" + backend).Classifier()


DETECTION_IOU_THRESHOLD = 0.9
DETECTION_SIZE_THRESHOLD = 0.01


def IoU(boxA: pd.Series, boxB: pd.Series) -> float:
    """ Calculate IoU

    Args:
        boxA: Bounding box A
        boxB: Bounding box B
    """
    # Cropping and area calculations use exclusive lower-right coordinates.
    width = max(0, min(boxA['x2'], boxB['x2']) - max(boxA['x1'], boxB['x1']))
    height = max(0, min(boxA['y2'], boxB['y2']) - max(boxA['y1'], boxB['y1']))
    intersection = width * height
    union = sum(max(0, b['x2'] - b['x1']) * max(0, b['y2'] - b['y1'])
                for b in (boxA, boxB)) - intersection
    return intersection / float(union) if union > 0 else 0.0


def filter_by_size(df: pd.DataFrame, image: np.ndarray) -> pd.DataFrame:
    """Clip to the image and remove empty, inverted and small boxes."""
    height, width = image.shape[:2]
    if not height or not width:
        raise ValueError("Image must have positive dimensions")
    result = df.copy()
    for field in ('x1', 'x2'):
        result[field] = result[field].clip(0, width)
    for field in ('y1', 'y2'):
        result[field] = result[field].clip(0, height)
    result['mean_x'] = (result.x1 + result.x2) / 2
    result['mean_y'] = (result.y1 + result.y2) / 2
    result['dist'] = np.hypot(width / 2 - result.mean_x, height / 2 - result.mean_y)
    result['surf_box'] = ((result.x2 - result.x1).clip(lower=0)
                          * (result.y2 - result.y1).clip(lower=0))
    result['surf_ratio'] = result.surf_box / (width * height)
    return result[result.surf_ratio > DETECTION_SIZE_THRESHOLD]


def filter_by_iou(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the car when a truck detection overlaps it above the IoU limit."""
    classes = df['class_name'].values
    cars = df.loc[classes == 'car', ['x1', 'y1', 'x2', 'y2']].values.astype(float)
    if not len(cars):
        return df.copy()
    car_wh = np.maximum(0, cars[:, 2:] - cars[:, :2])
    car_area = car_wh[:, 0] * car_wh[:, 1]
    keep = np.ones(len(df), dtype=bool)
    # A vector per truck bounds memory and avoids a Python loop per pair.
    for index in np.flatnonzero(classes == 'truck'):
        truck = df.iloc[index][['x1', 'y1', 'x2', 'y2']].values.astype(float)
        wh = np.maximum(0, truck[2:] - truck[:2])
        overlap = np.maximum(0, np.minimum(cars[:, 2:], truck[2:])
                             - np.maximum(cars[:, :2], truck[:2]))
        intersection = overlap[:, 0] * overlap[:, 1]
        union = car_area + wh[0] * wh[1] - intersection
        keep[index] = not np.any((union > 0) & (intersection > DETECTION_IOU_THRESHOLD * union))
    return df.iloc[keep].copy()


@timeit
def predict_objects(img: np.ndarray) -> List[Union[str, float]]:
    """Object detection

    Args:
        img: Image to make inference

    Returns:
        result: Predictions
    """
    detector = _detector()
    result = detector.prediction(img)
    df = detector.create_df(result, img)

    df = filter_by_size(df, img)

    df = filter_by_iou(df)

    cols = ['x1', 'y1', 'x2', 'y2', 'class_name', 'confidence', 'label']
    return df[cols].to_dict(orient='records')


@timeit
def predict_class(img: np.ndarray) -> List[Union[str, float]]:
    """Classficate image

    Args:
        img: Image to make inference

    Returns:
        result: Predictions
    """
    #cv2.imwrite('/app/img.jpg',img)

    detector = _detector()
    result = detector.prediction(img)
    df = detector.create_df(result, img)

    # Filter by class
    df = df[(df['class_name'] == 'car') | (df['class_name'] == 'truck')]
    df = filter_by_iou(filter_by_size(df, img))
    selected_boxes = list(
            zip(
                [Image.fromarray(img)]*len(df),
                df[['x1', 'y1', 'x2', 'y2']].values.tolist()
                )
            )

    # Selected box
    if len(selected_boxes) > 0:

        pred, prob = _classifier().prediction(selected_boxes)
        df = df.assign(
                pred=pred,
                prob=prob,
                label=lambda x: (
                    x['pred'].apply(lambda x: x[0]) +
                    ": " + (
                        x['prob'].apply(lambda x: x[0])
                        .astype(str).str.slice(stop=4)
                        )
                    )
                )
        cols = ['x1', 'y1', 'x2', 'y2', 'pred', 'prob', 'class_name',
                'confidence', 'label']
        return df[cols].to_dict(orient='records')

    else:
        return list()


if __name__ == '__main__':
    import cv2
    img = cv2.imread('clio-punto-megane.jpg')
    #img = cv2.imread('image.jpg')
    print(img.shape)
    #res = predict_objects(img)
    res = predict_class(img)
    print(res)
    #test_app()
    #test_app_multiple()
