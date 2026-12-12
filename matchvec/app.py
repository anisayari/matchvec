import os
import math
import re
import tempfile
import uuid
import json
import cv2
import base64
import numpy as np
from flask import Flask, send_from_directory, request, Blueprint, url_for
try:
    from flask_restx import Resource, Api, reqparse, fields
except ImportError:  # Existing Docker images still use the original extension.
    from flask_restplus import Resource, Api, reqparse, fields
from matchvec.process import predict_class, predict_objects
from werkzeug.datastructures import FileStorage
from werkzeug.exceptions import abort
from io import BytesIO
from PIL import Image
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener
from celery import Celery
from celery.signals import task_revoked
from pymediainfo import MediaInfo


app = Flask(__name__)
app.config['IMAGE_HOSTS'] = frozenset(
    host.strip().lower() for host in os.environ.get('MATCHVEC_IMAGE_HOSTS', '').split(',')
    if host.strip()
)
MAX_IMAGE_BYTES = 16 * 1024 * 1024
MAX_IMAGE_PIXELS = 24_000_000
app.config.SWAGGER_UI_DOC_EXPANSION = 'list'
app.config.SWAGGER_UI_OPERATION_ID = True
app.config.SWAGGER_UI_REQUEST_DURATION = True

# Celery configuration
app.config['CELERY_BROKER_URL'] = 'redis://redis:6379/0'
app.config['CELERY_RESULT_BACKEND'] = 'redis://redis:6379/0'

# Initialize Celery
celery = Celery(app.name, broker=app.config['CELERY_BROKER_URL'])
celery.conf.update(app.config)


######################
#  long task celery  #
######################


def rotate_frame90(image, number):
    for i in range(number):
        image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    return image


VIDEO_DIR = os.environ.get("MATCHVEC_VIDEO_DIR", tempfile.gettempdir())


def _video_path(token):
    # Only the server-generated token crosses the queue. Client filenames
    # (including messages from the old shared-file worker) are never paths.
    if not isinstance(token, str) or not re.fullmatch(r"[a-f0-9]{32}", token):
        raise ValueError("Invalid video token")
    return os.path.join(VIDEO_DIR, "matchvec-video-" + token)


def _remove_video(token):
    try:
        os.unlink(_video_path(token))
    except FileNotFoundError:
        pass


@task_revoked.connect
def _discard_revoked_video(request=None, **kwargs):
    # A queued job may be revoked before the worker enters its finally block.
    if getattr(request, 'name', None) == long_task.name and getattr(request, 'args', None):
        try:
            _remove_video(request.args[0])
        except ValueError:
            pass  # Legacy jobs do not own a private file.


def _video_rotation(path):
    try:
        tracks = json.loads(MediaInfo.parse(path).to_json()).get("tracks", [])
        rotation = next((t["rotation"] for t in tracks if t.get("rotation")), 0)
        return int(float(rotation) / 90)
    except (OSError, RuntimeError, TypeError, ValueError, OverflowError):
        return 0


@celery.task(bind=True)
def long_task(self, video_name, rotation90, prob_detection, prob_classification, selected_fps):
    path = _video_path(video_name)
    try:
        cap = cv2.VideoCapture(path)
        try:
            if not cap.isOpened():
                raise ValueError("Cannot open video")
            # OpenCV may otherwise apply the embedded rotation a second time.
            if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
                cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
            rotation = (_video_rotation(path) + rotation90 // 90) % 4
            return _process_video(self, cap, rotation, prob_detection,
                                  prob_classification, selected_fps)
        finally:
            cap.release()
    finally:
        _remove_video(video_name)


def _process_video(task, cap, rotation, prob_detection, prob_classification, selected_fps):
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps <= 0 or selected_fps <= 0:
        raise ValueError("Invalid video frame rate")
    rate = min(fps, selected_fps)
    reported = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    total = int(reported) if math.isfinite(reported) else 0
    results = {}
    frames = sampled = 0
    while True:
        valid, frame = cap.read()
        if not valid:
            break
        frames += 1
        # Compare against time since the first frame. Integer skip intervals
        # drift for fractional rates and become zero for short frame intervals.
        if (frames - 1) * rate < sampled * fps:
            continue
        sampled += 1
        frame = rotate_frame90(frame, rotation)
        task.update_state(state='PROGRESS', meta={
            'current': frames, 'total': max(total, frames),
            'partial_result': list(results.values())
        })
        for box in predict_class(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)):
            if not (float(box['confidence']) > prob_detection / 100 and
                    float(box['prob'][0]) > prob_classification / 100):
                continue
            cv2.rectangle(frame, (box['x1'], box['y1']), (box['x2'], box['y2']), (255, 0, 0), 6)
            cv2.putText(frame, box['label'], (box['x1'], box['y1'] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            ok, buffer = cv2.imencode('.jpg', frame)
            if not ok:
                raise ValueError("Could not encode video preview")
            model = box['pred'][0]
            results[model] = {
                'frame': frames, 'seconds': (frames - 1) / fps, 'model': model,
                'img': base64.b64encode(buffer).decode('ascii')
            }

    if not frames:
        raise ValueError("No readable video frames")
    return {'current': frames, 'total': frames, 'status': 'Task completed!',
            'partial_result': list(results.values()), 'result': list(results)}


@app.route('/matchvec/killtask/<task_id>')
def killtask(task_id):
    response = celery.control.revoke(task_id, terminate=True)
    return json.dumps(response)


@app.route('/matchvec/status/<task_id>')
def taskstatus(task_id):
    task = long_task.AsyncResult(task_id)
    state = task.state
    if state == 'PENDING':
        response = {
            'state': state,
            'current': 0,
            'total': 1,
            'status': 'Pending...'
        }
    elif state in ('FAILURE', 'REVOKED'):
        # Never return worker exceptions, local paths or input metadata.
        response = {
            'state': state, 'current': 1, 'total': 1,
            'status': 'Task cancelled' if state == 'REVOKED' else 'Video processing failed'
        }
    else:
        info = task.info
        if not isinstance(info, dict):
            info = {}
        response = {
            'state': state,
            'current': info.get('current', 0),
            'total': info.get('total', 1),
            'status': info.get('status', ''),
            'partial_result': info.get('partial_result', [])
        }
        if 'result' in info:
            response['result'] = info['result']
    return json.dumps(response)


##########################
#  Documentation Sphinx  #
##########################

blueprint_doc = Blueprint('documentation', __name__,
                          static_folder='../docs/build/html/_static',
                          url_prefix='/matchvec/docs')


@blueprint_doc.route('/', defaults={'filename': 'index.html'})
@blueprint_doc.route('/<path:filename>')
def show_pages(filename):
    return send_from_directory('../docs/build/html', filename)


app.register_blueprint(blueprint_doc)

#################
#  API SWAGGER  #
#################


class Custom_API(Api):
    @property
    def specs_url(self):
        '''
        The Swagger specifications absolute url (ie. `swagger.json`)

        :rtype: str
        '''
        return url_for(self.endpoint('specs'), _external=False)


blueprint = Blueprint('api', __name__, url_prefix='/matchvec')
api = Custom_API(blueprint, doc='/swagger', version='1.0', title='IA Flash',
                 description='Classification marque et modèle')
app.register_blueprint(blueprint)


parser = reqparse.RequestParser()
parser.add_argument('url', type=str, location='form', help='HTTPS image URL on an explicitly allowed host.')
parser.add_argument('image', type=FileStorage, location='files', help='Image saved locally. Multiple images are allowed.')

parser_video = reqparse.RequestParser()
parser_video.add_argument('video', type=FileStorage, location='files',
                          help='Video used for image analysis.')


BaseOutput = api.model('BaseOutput', {
    'x1': fields.Integer(description='X1', min=0, example=10),
    'y1': fields.Integer(description='Y1', min=0, example=10),
    'x2': fields.Integer(description='X2', min=0, example=200),
    'y2': fields.Integer(description='Y2', min=0, example=200),
    'class_name': fields.String(description='Object detection label',
                                example='car'),
    'confidence': fields.Float(description='Object detection confidence score',
                               min=0, max=1, example=0.95),
    })


ObjectDetectionOutput = api.inherit('ObjectDetectionOutput', BaseOutput, {
            'label': fields.String(
                description='Object detection label for visualization',
                example='car: 0.95'),
            })


ClassificationOutput = api.inherit('ClassificationOutput', BaseOutput, {
            'label': fields.String(
                description='Classification label for visualization',
                example='PEUGEOT 207: 0.54'),
            'pred': fields.List(fields.String(),
                description='5 first predictions classes',
                example=['PEUGEOT 207', 'CITROEN C3 PICASSO', 'NISSAN MICRA',
                         'CITROEN XSARA PICASSO', 'RENAULT KANGOO']
                ),
            'prob': fields.List(fields.Float(),
                description='5 first prediction probabilities',
                example=[0.5462563633918762, 0.07783588021993637, 0.047950416803359985,
                    0.041797831654548645, 0.03768396005034447])
                })


@api.route('/video_detection', doc=False)
class VideoDetection(Resource):
    """Docstring for MyClass. """

    @api.expect(parser_video)
    def post(self):
        """Video detection"""
        videos = request.files.getlist('video')
        if not videos:
            return {'status': 'no video'}, 404
        if len(videos) != 1:
            abort(400, description="Provide one video")
        try:
            rotation = int(request.form.get('rotation', 0))
            detection = int(request.form.get('probDetection', 0))
            classification = int(request.form.get('probClassification', 0))
            fps = int(request.form.get('fps', 1))
        except ValueError:
            abort(400, description="Expected integer video settings")
        if rotation % 90 or fps <= 0 or not (0 <= detection <= 100 and 0 <= classification <= 100):
            abort(400, description="Invalid video settings")

        token = uuid.uuid4().hex
        path = _video_path(token)
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except OSError:
            return {'status': 'Video storage unavailable'}, 503
        try:
            with os.fdopen(fd, 'wb') as output:
                videos[0].save(output)
                if not output.tell():
                    abort(400, description="Empty video")
            try:
                task = long_task.delay(token, rotation, detection, classification, fps)
            except Exception:
                _remove_video(token)
                return {'status': 'Video queue unavailable'}, 503
        except OSError:
            _remove_video(token)
            return {'status': 'Video storage unavailable'}, 503
        except BaseException:
            _remove_video(token)
            raise
        return {'task_id': task.id}, 202


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _remote_image(url):
    # Compare the complete authority. Credentials, custom ports and redirects
    # must not turn a trusted image host into access to another service.
    try:
        parts = urlsplit(url)
        if (parts.scheme != 'https' or not parts.hostname
                or parts.hostname not in app.config['IMAGE_HOSTS']
                or parts.netloc.lower() not in (parts.hostname, parts.hostname + ':443')):
            abort(400, description="Image URL is not allowed")
        with build_opener(_NoRedirect()).open(url, timeout=5) as response:
            return response.read(MAX_IMAGE_BYTES + 1)
    except (ValueError, OSError):
        abort(400, description="Cannot read image URL")


def _decode(data):
    if len(data) > MAX_IMAGE_BYTES:
        abort(413, description="Image exceeds the size limit")
    try:
        with Image.open(BytesIO(data)) as header:
            if header.width * header.height > MAX_IMAGE_PIXELS:
                abort(413, description="Image exceeds the pixel limit")
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is not None:
            return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    except (OSError, ValueError, Image.DecompressionBombError, cv2.error):
        pass
    abort(400, description="Invalid image")


def _images(infer):
    images = request.files.getlist('image')
    url = request.form.get('url')
    if not url and not images:
        abort(400, description="Provide an image or URL")
    result = []
    if url:
        result.append(infer(_decode(_remote_image(url))))
    for image in images:
        result.append(infer(_decode(image.read(MAX_IMAGE_BYTES + 1))))
    return result


@api.route('/object_detection')
class ObjectDetection(Resource):
    """Docstring for MyClass. """

    @api.expect(parser)
    @api.marshal_with(ObjectDetectionOutput, mask=None, as_list=True, description='Result is a list of the following element (double list)')
    def post(self):
        """Object detection

        Image can be loaded either by using an internet URL in the url field or
        by using a local stored image in the image field
        """
        return _images(predict_objects)


@api.route('/predict')
class ClassPrediction(Resource):
    """Predict vehicule class"""

    @api.expect(parser)
    @api.marshal_with(ClassificationOutput, mask=None, as_list=True, description='Result is a list of the following element (double list)')
    def post(self):
        """Brand and model classifcation

        Image can be loaded either by using an internet URL in the url field or
        by using a local stored image in the image field
        """
        return _images(predict_class)


if __name__ == '__main__':
    app.run(host='0.0.0.0', debug=bool(os.getenv('DEBUG')))
