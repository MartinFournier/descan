"""
Networks too large to ship. ``descan-fetch-models`` downloads them once.

    descan-fetch-models            # everything
    descan-fetch-models stamps     # only what `descan-timeline stamps` needs

Nothing else goes online, and no photos are sent.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import logging
import os
import sys
import threading
import urllib.request
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import cv2

from descan.timeline_index import data_directory


@dataclass(frozen=True)
class Model:
    name: str
    url: str  # of a fixed version
    sha256: str
    megabytes: int


# PP-OCRv6 (PaddlePaddle), converted by RapidOCR. Apache 2.0.
RAPIDOCR = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/"
TEXT_DETECTOR = Model(
    "PP-OCRv6_det_small.onnx",
    RAPIDOCR + "PP-OCRv6/det/PP-OCRv6_det_small.onnx",
    "090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f",
    10,
)
TEXT_READER = Model(
    "PP-OCRv6_rec_small.onnx",
    RAPIDOCR + "PP-OCRv6/rec/PP-OCRv6_rec_small.onnx",
    "6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884",
    21,
)

# Apache 2.0. The smaller quantized version needs OpenCV 5.1.
SCENES = Model(
    "dinov2-small.onnx",
    "https://huggingface.co/Xenova/dinov2-small/resolve/"
    "c2bb04a51fab207c420665f1946016107bffc701/onnx/model.onnx",
    "83141175ec78b4ff9a2bb58a4c7c264ba0054d1c2e122e5a8114b79a8d4179ea",
    88,
)

# Apache 2.0, from OpenCV's model zoo.
FACES = Model(
    "face_recognition_sface_2021dec.onnx",
    "https://huggingface.co/opencv/face_recognition_sface/resolve/"
    "3d7082438a6e4551e840c9b2bb60b71e8da4b524/face_recognition_sface_2021dec.onnx",
    "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    39,
)

# CC BY 4.0, "face-lens" by snakajima, trained on FairFace. Only its age is used.
AGES = Model(
    "face-lens_student.onnx",
    "https://huggingface.co/snakajima/face-lens/resolve/"
    "d8e2c4cafb5e14a258202d8f5176973d25a244df/student.onnx",
    "2c7405e280a9281c1bd0721f929a14b6da47d24b6cb1193aaf2bd4799d2640da",
    17,
)

# What each `descan-timeline` command needs.
MODELS = {
    "stamps": (TEXT_DETECTOR, TEXT_READER),
    "events": (SCENES,),
    "faces": (FACES, AGES),  # ages are read during review
}


class ModelMissing(FileNotFoundError):
    pass


def _target(model: Model) -> Path:
    return data_directory() / "models" / model.name


def _matches(model: Model, data: bytes) -> bool:
    return hashlib.sha256(data).hexdigest() == model.sha256


@cache
def model_path(model: Model) -> Path:
    """Path of a fetched model, checked once per run."""
    path = _target(model)
    if not path.exists() or not _matches(model, path.read_bytes()):
        raise ModelMissing(f"{model.name} is missing or damaged")
    return path


def require(command: str) -> list[Path]:
    """Paths of the models a command needs, or an error saying how to get them."""
    try:
        return [model_path(model) for model in MODELS[command]]
    except ModelMissing as error:
        raise ModelMissing(
            f"{error}. Run this once: descan-fetch-models {command}"
        ) from None


def fetch(model: Model) -> bool:
    """Download a model unless it is here already. True if it was downloaded."""
    try:
        model_path(model)
        return False
    except ModelMissing:
        pass
    logging.info("Downloading %s (%d MB)...", model.name, model.megabytes)
    with urllib.request.urlopen(model.url, timeout=60) as response:
        data = response.read()
    if not _matches(model, data):
        raise ValueError(f"{model.name}: the download doesn't match its checksum")
    path = _target(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.urandom(4).hex()}.tmp")
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return True


_networks = threading.local()  # OpenCV networks can't be shared by threads


def network(path: Path) -> cv2.dnn.Net:
    """This thread's own copy of a network."""
    loaded = _networks.__dict__.setdefault("loaded", {})
    if path not in loaded:
        loaded[path] = cv2.dnn.readNetFromONNX(str(path))
    return loaded[path]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download the models some descan-timeline commands need."
    )
    parser.add_argument(
        "commands",
        nargs="*",
        metavar="COMMAND",
        help=f"Any of: {', '.join(MODELS)}. Default: all.",
    )
    args = parser.parse_args()
    unknown = set(args.commands) - set(MODELS)
    if unknown:
        parser.error(f"unknown command: {', '.join(sorted(unknown))}")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        for command in args.commands or MODELS:
            for model in MODELS[command]:
                if not fetch(model):
                    logging.info("%s is already here.", model.name)
    except http.client.HTTPException as error:
        logging.error("The download was cut short (%r). Run it again.", error)
        return 2
    except (OSError, ValueError) as error:
        logging.error("%s", error)
        return 2
    logging.info("Models are in %s", data_directory() / "models")
    return 0


if __name__ == "__main__":
    sys.exit(main())
