# MatchVec [![Software License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0) [![Build Status](https://img.shields.io/endpoint.svg?url=https%3A%2F%2Factions-badge.atrox.dev%2Fia-flash%2Fmatchvec%2Fbadge%3Fref%3Dmaster&style=flat)](https://actions-badge.atrox.dev/ia-flash/matchvec/goto?ref=master)

Retourne la marque et le modèle d'un véhicule à partir d'un cliché, parmi 100 classes fréquentes dans le parc automobile français.

Obtains the make and model of a vehicle image from the most frequent cars in France.

## Installation

Build docker images

```
make build
```

Launch dockers

```
make up
```

Launch celery worker 

```
make celery
```

# [Documentation](https://ia-flash.github.io/matchvec/)

Documentation is automatically generated using [Github actions](https://github.com/ia-flash/matchvec/actions) and deployed using [Github pages](https://github.com/ia-flash/matchvec/deployments).

# Utilisation

See [iaflash.fr/testapi/matchvec](https://iaflash.fr/testapi/matchvec)

For `/matchvec/predict` and `/matchvec/object_detection`, submit one or
more multipart `image` fields (at most 16 MiB and 24 megapixels each).
To enable the optional `url` field, set `MATCHVEC_IMAGE_HOSTS` to a
comma-separated list of trusted image hosts under your control. Only
HTTPS on port 443 is accepted. Redirects are disabled.

## Video jobs

Send one multipart `video` field to `/matchvec/video_detection`. The optional
`fps` field is a positive integer and defaults to one sample per second.
Sampling starts at the first frame and never exceeds the source frame rate.
`rotation` must be a multiple of 90 degrees. `probDetection` and
`probClassification` are integer percentages from 0 to 100. Invalid settings
return HTTP 400. An unavailable queue or storage directory returns HTTP 503.

The API and Celery worker must use the same temporary directory and have
access to the same private files. To override the system temporary directory,
set `MATCHVEC_VIDEO_DIR` to an existing directory on both processes. Drain
old jobs before updating both processes together. Workers now receive an
opaque upload token and reject legacy filenames.

Each upload has a separate owner-only file. Completion, processing errors,
queue failures and cancellation notifications remove that file. A hard
process crash can leave a file behind. Check that no associated jobs are
pending or running before cleaning up orphaned uploads.

## Tests

Run the offline suite with Python 3.12. These tests use small synthetic
images and substitute model predictions. No weights or AWS access are needed.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-test.txt
python -m unittest discover -s unit -v
ruff check --select E9,F63,F7,F82 matchvec tests unit
```

For the API reference, install `docs/requirements.txt` and run
`python -m sphinx -W -b html docs/source docs/build/html`.

For the existing local model environment, use `make test`. On GitHub,
the **Python tests** workflow fetches private weights only when manually
dispatched from the default branch with **run_models** selected. It requires
`AWS_S3_BUCKET` (the classification bucket and prefix), `AWS_ACCESS_KEY_ID`
and `AWS_SECRET_ACCESS_KEY`, with read access to the two model directories.
Push and pull request checks use the offline suite.


# License

Source code has been published using [Apache 2.0 license](LICENSE).

© 2019 Agence Nationale de Traitement Automatisé des Infractions (ANTAI), Victor Journé, Cristian Brokate
