from io import BytesIO
from unittest import TestCase
from unittest.mock import patch

from PIL import Image

from matchvec import app as api


def image():
    stream = BytesIO()
    Image.new("RGB", (4, 3), (255, 0, 0)).save(stream, "PNG")
    stream.seek(0)
    return stream


class ImageEndpoints(TestCase):
    def setUp(self):
        self.client = api.app.test_client()
        self.hosts = patch.dict(api.app.config, IMAGE_HOSTS={"images.example"})
        self.hosts.start()
        self.addCleanup(self.hosts.stop)

    def test_bad_requests(self):
        for endpoint in ["/matchvec/predict", "/matchvec/object_detection"]:
            self.assertEqual(self.client.post(endpoint).status_code, 400)
            data = {"image": (BytesIO(b"bad"), "photo.png")}
            self.assertEqual(self.client.post(endpoint, data=data).status_code, 400)

    @patch.object(api, "predict_objects", return_value=[])
    def test_multi_image_rgb(self, predict):
        data = {"image": [(image(), "a.png"), (image(), "b.png")]}
        response = self.client.post("/matchvec/object_detection", data=data)
        self.assertEqual(response.get_json(), [[], []])
        self.assertEqual(predict.call_count, 2)
        self.assertEqual(predict.call_args.args[0][0][0].tolist(), [255, 0, 0])

    @patch.object(api, "build_opener")
    def test_untrusted_sources_never_opened(self, opener):
        for url in ["file:///tmp/picture.jpg", "https://other.example/",
                    "http://images.example/", "https://images.example:9000/",
                    "https://images.example@other.example/"]:
            response = self.client.post("/matchvec/predict", data={"url": url})
            self.assertEqual(response.status_code, 400)
        opener.assert_not_called()

    @patch.object(api, "build_opener")
    @patch.object(api, "predict_class", return_value=[])
    def test_url_without_multipart(self, predict, opener):
        opener.return_value.open.return_value = image()
        url = "https://images.example/photo.png"
        result = self.client.post("/matchvec/predict", data={"url": url})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.get_json(), [[]])
        opener.return_value.open.assert_called_once_with(url, timeout=5)
        predict.assert_called_once()

    def test_oversize_image(self):
        for limit in ["MAX_IMAGE_PIXELS", "MAX_IMAGE_BYTES"]:
            with patch.object(api, limit, 10):
                data = {"image": (image(), "photo.png")}
                self.assertEqual(self.client.post("/matchvec/predict", data=data).status_code, 413)
