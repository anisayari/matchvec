"""Private uploads and video workers, with no broker or model access."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from matchvec import app as api


class VideoTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        for target, attribute, value in [
            (api, "VIDEO_DIR", directory.name),
            (api.long_task, "delay", Mock(return_value=SimpleNamespace(id="job"))),
            (api.long_task, "update_state", Mock()),
            (api, "predict_class", Mock(return_value=[])),
        ]:
            override = patch.object(target, attribute, value)
            override.start()
            self.addCleanup(override.stop)
        self.client = api.app.test_client()

    def post(self, payload=b"first", **settings):
        data = {"video": (io.BytesIO(payload), "same-name.avi"), **settings}
        return self.client.post("/matchvec/video_detection", data=data)

    def queue(self, *args, **kwargs):
        response = self.post(*args, **kwargs)
        self.assertEqual(response.status_code, 202)
        self.assertEqual(response.get_json(), {"task_id": "job"})
        return api.long_task.delay.call_args.args

    def test_isolated_uploads_and_cancellation(self):
        first = self.queue()
        second = self.queue(b"second")
        self.assertNotEqual(first[0], second[0])
        self.assertEqual(first[-1], 1)
        self.assertNotIn("same-name.avi", first)
        one, two = (Path(api._video_path(job[0])) for job in (first, second))
        self.assertEqual(one.read_bytes(), b"first")
        self.assertEqual(two.read_bytes(), b"second")
        self.assertEqual(one.stat().st_mode & 0o077, 0)
        request = SimpleNamespace(name=api.long_task.name, args=first)
        api.task_revoked.send(sender=api.long_task, request=request)
        self.assertFalse(one.exists())
        self.assertEqual(two.read_bytes(), b"second")

    def test_invalid_inputs_never_enqueue_or_create_files(self):
        for params in [{"fps": "0"}, {"fps": "-1"}, {"fps": "bad"},
                       {"rotation": "75"}, {"probDetection": "101"},
                       {"probClassification": "-1"}]:
            with self.subTest(params=params):
                self.assertEqual(self.post(**params).status_code, 400)
        self.assertEqual(self.post(b"").status_code, 400)
        self.assertFalse(list(self.root.iterdir()))
        api.long_task.delay.assert_not_called()

    def test_unavailable_queue_removes_upload(self):
        api.long_task.delay.side_effect = ConnectionError("private message")
        with patch.object(api.app, "log_exception") as log:
            response = self.post()
        log.assert_not_called()
        self.assertEqual(response.status_code, 503)
        self.assertNotIn(b"private message", response.data)
        self.assertFalse(list(self.root.iterdir()))

    def test_legacy_filename_is_not_treated_as_an_upload(self):
        file = self.root / "example.mp4"
        file.write_bytes(b"keep")
        with self.assertRaises(ValueError):
            api.long_task.run(str(file), 0, 0, 0, 1)
        self.assertEqual(file.read_bytes(), b"keep")

    def capture(self, frames, fps):
        cap = Mock()
        cap.get.side_effect = {cv2.CAP_PROP_FPS: fps, cv2.CAP_PROP_FRAME_COUNT: len(frames)}.get
        cap.read.side_effect = [(True, frame) for frame in frames] + [(False, None)]
        override = patch.object(api.cv2, "VideoCapture", return_value=cap)
        override.start()
        self.addCleanup(override.stop)
        metadata = patch.object(api.MediaInfo, "parse")
        metadata.start().return_value.to_json.return_value = '{"tracks":[]}'
        self.addCleanup(metadata.stop)
        return cap

    def test_video_is_rgb_and_rate_is_clamped_to_input(self):
        cap = self.capture([np.array([[[0, 0, 255]]], dtype=np.uint8)] * 2, 1.5)
        result = api.long_task.run(*self.queue(fps="10"))
        self.assertEqual(result["current"], 2)
        self.assertEqual(api.predict_class.call_count, 2)
        np.testing.assert_array_equal(api.predict_class.call_args.args[0], [[[255, 0, 0]]])
        cap.release.assert_called_once()
        self.assertFalse(list(self.root.iterdir()))

    def test_fractional_frame_rate_does_not_drift(self):
        self.capture([np.zeros((2, 3, 3), dtype=np.uint8)] * 10, 2.5)
        api.long_task.run(*self.queue(rotation="-90"))
        positions = [call.kwargs["meta"]["current"]
                     for call in api.long_task.update_state.call_args_list]
        self.assertEqual(positions, [1, 4, 6, 9])
        self.assertEqual(api.predict_class.call_args.args[0].shape, (3, 2, 3))

    def test_invalid_stream_fails_without_polling_forever(self):
        cap = self.capture([], 0)
        cap.isOpened.return_value = False
        with self.assertRaisesRegex(ValueError, "open video"):
            api.long_task.run(*self.queue())
        cap.release.assert_called_once()
        api.cv2.VideoCapture.assert_called_once()
        self.assertFalse(list(self.root.iterdir()))

    def test_failure_during_inference_releases_file_and_capture(self):
        cap = self.capture([np.zeros((2, 2, 3), dtype=np.uint8)], 1)
        api.predict_class.side_effect = RuntimeError("interrupted")
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            api.long_task.run(*self.queue())
        cap.release.assert_called_once()
        self.assertFalse(list(self.root.iterdir()))

    def test_empty_or_invalid_frame_rate_does_not_run_model(self):
        cap = self.capture([], 0)
        with self.assertRaisesRegex(ValueError, "frame rate"):
            api.long_task.run(*self.queue())
        cap.get.side_effect = None
        cap.get.return_value = 30
        with self.assertRaisesRegex(ValueError, "readable video"):
            api.long_task.run(*self.queue())
        self.assertEqual(cap.release.call_count, 2)
        api.predict_class.assert_not_called()
        self.assertFalse(list(self.root.iterdir()))

    def test_terminal_status_hides_exception_details(self):
        for state in ["REVOKED", "FAILURE"]:
            job = SimpleNamespace(state=state, info=RuntimeError("private path"))
            with patch.object(api.long_task, "AsyncResult", return_value=job):
                response = self.client.get("/matchvec/status/job")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(json.loads(response.data)["state"], state)
            self.assertNotIn(b"private path", response.data)
