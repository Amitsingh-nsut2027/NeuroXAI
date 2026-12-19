import io
import numpy as np
import pytest
from PIL import Image
from neuroxai.core import decode_upload, preprocess, resize_rgb, validate_probabilities, Predictor


def test_preprocessing_matches_training_notebook():
    import tensorflow as tf
    from tensorflow.keras.applications.resnet50 import preprocess_input
    rgb = np.random.default_rng(4).integers(0, 256, (37, 81, 3), dtype=np.uint8)
    expected = preprocess_input(tf.image.resize(rgb, (224,224)).numpy()[None])
    actual = preprocess(resize_rgb(rgb)[None])
    np.testing.assert_array_equal(actual, expected)
    pixel = np.full((1,224,224,3), [10,20,30], np.float32)
    before = pixel.copy()
    np.testing.assert_allclose(preprocess(pixel)[0,0,0], [30-103.939,20-116.779,10-123.68], rtol=1e-5)
    np.testing.assert_array_equal(pixel, before)


@pytest.mark.parametrize('fmt', ['PNG','JPEG'])
def test_decode_matches_tensorflow(fmt):
    import tensorflow as tf
    rgb = np.random.default_rng(5).integers(0,256,(31,29,3),dtype=np.uint8)
    f=io.BytesIO(); Image.fromarray(rgb).save(f,format=fmt)
    data=f.getvalue()
    np.testing.assert_array_equal(decode_upload(data),tf.io.decode_image(data,channels=3,expand_animations=False).numpy())


def test_grayscale_and_rgba():
    for mode in ['L','RGBA']:
        f=io.BytesIO(); Image.new(mode,(16,12)).save(f,format='PNG')
        assert decode_upload(f.getvalue()).shape == (12,16,3)


@pytest.mark.parametrize('data', [b'',b'not an image',b'x'*(10*1024*1024+1)])
def test_reject_invalid_upload(data):
    with pytest.raises(ValueError): decode_upload(data)


def test_unsupported_format():
    f=io.BytesIO(); Image.new('RGB',(5,5)).save(f,format='BMP')
    with pytest.raises(ValueError, match='Only PNG'): decode_upload(f.getvalue())


@pytest.mark.parametrize('values', [[[1,2,3,4]], [[0.1,0.2,0.3]], [[np.nan,0,0,1]], [[0.2,0.2,0.2,0.2]]])
def test_reject_invalid_model_outputs(values):
    with pytest.raises(ValueError): validate_probabilities(values)


def test_missing_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError,match='unavailable'): Predictor(tmp_path/'absent.keras')
