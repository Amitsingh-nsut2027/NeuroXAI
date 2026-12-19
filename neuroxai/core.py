from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
import warnings

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ('glioma', 'meningioma', 'notumor', 'pituitary')
LABELS = ('Glioma', 'Meningioma', 'No tumor', 'Pituitary')
SIZE = (224, 224)
GRID = np.repeat(np.repeat(np.arange(49).reshape(7, 7), 32, axis=0), 32, axis=1)
PREPROCESSING = 'RGB → tf.image.resize bilinear 224×224 → ResNet50 preprocess_input (BGR mean subtraction; no /255)'


def checkpoint_path():
    return Path(os.environ.get('NEUROXAI_MODEL', str(ROOT / 'models/phase2_best.keras'))).expanduser()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def decode_upload(data: bytes) -> np.ndarray:
    if not data or len(data) > 10 * 1024 * 1024:
        raise ValueError('Choose a PNG or JPEG smaller than 10 MB.')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as img:
                if img.format not in ('JPEG', 'PNG'):
                    raise ValueError('Only PNG and JPEG images are supported; DICOM is not supported.')
                if img.width * img.height > 20_000_000:
                    raise ValueError('Image exceeds the 20 megapixel limit.')
                if getattr(img, 'n_frames', 1) != 1:
                    raise ValueError('Choose a single frame image.')
                # Do not auto-rotate EXIF: training decoded pixel orientation unchanged.
                img.verify()
        # Use the same decoder as the training notebook (JPEG rounding can differ from PIL).
        import tensorflow as tf
        try:
            return tf.io.decode_image(data, channels=3, expand_animations=False).numpy()
        except tf.errors.InvalidArgumentError as e:
            raise ValueError('TensorFlow could not decode this image. Choose a valid PNG or JPEG.') from e
    except (OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as e:
        raise ValueError('Cannot read this image safely. Choose a valid PNG or JPEG.') from e


def resize_rgb(rgb):
    import tensorflow as tf
    return tf.image.resize(tf.cast(rgb, tf.float32), SIZE, method='bilinear').numpy()


def preprocess(images):
    from tensorflow.keras.applications.resnet50 import preprocess_input
    x = np.asarray(images, dtype=np.float32)
    if x.ndim != 4 or x.shape[1:] != (224, 224, 3) or not np.isfinite(x).all():
        raise ValueError('Expected a finite batch of 224×224 RGB images.')
    return preprocess_input(x.copy())


def validate_probabilities(values):
    p = np.asarray(values, dtype=float)
    if p.ndim != 2 or p.shape[1] != 4 or not np.isfinite(p).all():
        raise ValueError('Model must return four finite probabilities per image.')
    if (p < -1e-6).any() or (p > 1 + 1e-6).any() or not np.allclose(p.sum(axis=1), 1, atol=1e-4):
        raise ValueError('Expected softmax probabilities; logits are not accepted.')
    return p


class Predictor:
    def __init__(self, path):
        import tensorflow as tf
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f'Trained checkpoint unavailable: {path}. See README model integration.')
        self.digest = sha256(path)
        self.model = tf.keras.models.load_model(path, compile=False, safe_mode=True)
        if self.model.input_shape != (None, 224, 224, 3) or self.model.output_shape != (None, 4):
            raise ValueError('Checkpoint must accept (None,224,224,3) and output (None,4).')
        self.model.get_layer('conv5_block3_out')

    def predict(self, images, batch_size=16):
        x = np.asarray(images, dtype=np.float32)
        if len(x) == 0:
            raise ValueError('Empty image batch.')
        return validate_probabilities(np.concatenate([
            self.model(preprocess(x[i:i + batch_size]), training=False).numpy()
            for i in range(0, len(x), batch_size)
        ]))
