"""Match the recovered research notebook: logits Grad-CAM, grid LIME, permutation SHAP."""
from time import perf_counter
import numpy as np
from .core import GRID, preprocess


def gradcam(predictor, rgb, target):
    import tensorflow as tf
    m = predictor.model
    last = m.layers[-1]
    if not isinstance(last, tf.keras.layers.Dense) or last.activation != tf.keras.activations.softmax:
        raise ValueError('Logit Grad-CAM requires a final Dense softmax classifier.')
    probe = tf.keras.Model(m.inputs, [m.get_layer('conv5_block3_out').output, m.layers[-2].output])
    x = tf.convert_to_tensor(preprocess(rgb[None]))
    with tf.GradientTape() as tape:
        tape.watch(x)
        maps, features = probe(x, training=False)
        logits = tf.matmul(features, last.kernel) + last.bias
        score = logits[:, target]
    gradients = tape.gradient(score, maps)
    if gradients is None:
        raise ValueError('Grad-CAM layer is not connected to the classifier.')
    weights = tf.reduce_mean(gradients, axis=(0, 1, 2))
    heatmap = tf.nn.relu(tf.reduce_sum(maps[0] * weights, axis=-1))
    heatmap = tf.math.divide_no_nan(heatmap, tf.reduce_max(heatmap)).numpy()
    return heatmap, {'score': 'pre-softmax logit', 'layer': 'conv5_block3_out', 'zero_map': bool(not heatmap.any())}


def lime_map(predictor, rgb, target, samples=1000):
    from lime.lime_image import LimeImageExplainer
    e = LimeImageExplainer(random_state=42, feature_selection='none').explain_instance(
        rgb.astype(np.float32), predictor.predict, labels=(target,), top_labels=None,
        hide_color=0, num_features=49, num_samples=samples, batch_size=16,
        segmentation_fn=lambda image: GRID.copy(), random_seed=42)
    weights = np.zeros(49)
    for region, value in e.local_exp[target]:
        weights[region] = value
    return weights.reshape(7, 7), {'samples': samples, 'seed': 42, 'baseline': 'black RGB',
        'surrogate_r2': float(e.score), 'local_prediction': float(np.ravel(e.local_pred)[0])}


def shap_map(predictor, rgb, target, evaluations=990):
    import shap
    def predict_masks(masks):
        out = []
        for start in range(0, len(masks), 16):
            visible = masks[start:start + 16, GRID].astype(bool)
            images = np.where(visible[..., None], rgb[None], 0).astype(np.float32)
            out.extend(predictor.predict(images)[:, target])
        return np.asarray(out)
    e = shap.PermutationExplainer(predict_masks, np.zeros((1, 49)), seed=42)
    result = e(np.ones((1, 49)), max_evals=evaluations, batch_size=16, silent=True)
    values = np.asarray(result.values[0]).reshape(7, 7)
    base = float(np.asarray(result.base_values).reshape(-1)[0])
    confidence = float(predictor.predict(rgb[None])[0, target])
    return values, {'max_evals': evaluations, 'seed': 42, 'baseline': 'black RGB',
        'base_probability': base, 'sum_contributions': float(values.sum()),
        'additivity_error': abs(confidence - base - float(values.sum()))}


def explain(predictor, rgb, target, method, budget=1000):
    start = perf_counter()
    if method == 'Grad-CAM':
        values, details = gradcam(predictor, rgb, target)
    elif method == 'LIME':
        values, details = lime_map(predictor, rgb, target, budget)
    elif method == 'SHAP':
        values, details = shap_map(predictor, rgb, target, budget)
    else:
        raise ValueError('Unknown explanation method.')
    if values.shape != (7, 7) or not np.isfinite(values).all():
        raise ValueError('Explanation did not produce a finite 7×7 map.')
    return {'method': method, 'target': int(target), 'values': values,
            'seconds': perf_counter() - start, 'details': details}


def overlay(rgb, values, signed=False):
    from matplotlib import colormaps
    import tensorflow as tf
    enlarged = tf.image.resize(np.asarray(values, np.float32)[..., None], (224, 224),
        method='nearest' if signed else 'bilinear').numpy()[..., 0]
    if signed:
        limit = max(float(np.abs(enlarged).max()), 1e-12)
        colors = colormaps['coolwarm']((enlarged / limit + 1) / 2)[..., :3]
        alpha = 0.6 * np.abs(enlarged / limit)[..., None]
    else:
        colors = colormaps['inferno'](enlarged)[..., :3]
        alpha = 0.6 * enlarged[..., None]
    return np.uint8(np.clip((rgb / 255 * (1 - alpha) + colors * alpha) * 255, 0, 255))
