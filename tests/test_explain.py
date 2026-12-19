"""Controlled models test explanation behavior without posing as research outputs."""
import numpy as np
import pytest
from neuroxai.explain import explain


@pytest.fixture
def controlled_predictor():
    class P:
        def predict(self, images):
            # A known black-baseline probability with non-zero influence in only region 0.
            x=np.asarray(images)[:,:32,:32].mean(axis=(1,2,3))/255
            p=.1+.6*x
            return np.column_stack([p,(1-p)/3,(1-p)/3,(1-p)/3])
    return P()


def test_shap_additivity_and_relevant_region(controlled_predictor):
    rgb=np.full((224,224,3),255,np.float32)
    r=explain(controlled_predictor,rgb,0,'SHAP',198)
    assert r['details']['additivity_error'] < 1e-6
    assert r['values'][0,0] == pytest.approx(.6)
    assert np.abs(r['values'].flatten()[1:]).max() < 1e-6


def test_lime_recovers_relevant_region(controlled_predictor):
    r=explain(controlled_predictor,np.full((224,224,3),255,np.float32),0,'LIME',500)
    assert r['values'].argmax()==0
    assert r['details']['surrogate_r2'] > .9


def test_gradcam_zero_map_is_finite():
    import tensorflow as tf
    from neuroxai.core import Predictor
    inp=tf.keras.Input((224,224,3))
    x=tf.keras.layers.Conv2D(2,32,strides=32,activation='relu',name='conv5_block3_out',kernel_initializer='zeros')(inp)
    x=tf.keras.layers.GlobalAveragePooling2D()(x)
    out=tf.keras.layers.Dense(4,activation='softmax',kernel_initializer='zeros')(x)
    class P: model=tf.keras.Model(inp,out)
    r=explain(P(),np.zeros((224,224,3),np.float32),2,'Grad-CAM')
    assert r['details']['zero_map']
    assert np.isfinite(r['values']).all()
    assert not r['values'].any()
