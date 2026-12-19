"""Self-contained printable HTML plus machine-readable arrays, no external requests."""
import base64
from datetime import datetime, timezone
from html import escape
import io
import json
import zipfile
import numpy as np
from PIL import Image
from .core import CLASSES, PREPROCESSING
from .explain import overlay

LIMITATION = ('Research and education only; not a clinical diagnostic tool. Model probabilities are not '
    'calibrated clinical certainty. Attribution maps explain a model score, not verified tumor boundaries. '
    'A no-tumor prediction does not exclude disease. No patient-level or external clinical validation is established.')


def png_bytes(array):
    out = io.BytesIO()
    Image.fromarray(np.asarray(array, dtype=np.uint8)).save(out, format='PNG')
    return out.getvalue()


def make_report(rgb, probabilities, results, model_hash, image_hash):
    probabilities = np.asarray(probabilities)
    target = int(np.argmax(probabilities))
    payload = {'generated_utc': datetime.now(timezone.utc).isoformat(),
        'image_sha256': image_hash, 'checkpoint_sha256': model_hash,
        'preprocessing': PREPROCESSING, 'class_order': list(CLASSES),
        'predicted_class': CLASSES[target],
        'probabilities': dict(zip(CLASSES, map(float, probabilities))),
        'limitations': LIMITATION,
        'explanations': [{k: v for k, v in r.items() if k != 'values'} for r in results]}
    images = {'model_input.png': png_bytes(rgb)}
    rows = ''.join(f'<tr><td>{escape(c)}</td><td>{p:.6%}</td></tr>' for c, p in zip(CLASSES, probabilities))
    def embed(name, data):
        return f'<figure><img alt="{escape(name)}" src="data:image/png;base64,{base64.b64encode(data).decode()}"><figcaption>{escape(name)}</figcaption></figure>'
    figures = embed('RGB input resized to 224 × 224', images['model_input.png'])
    for r in results:
        name = r['method'] + '.png'
        images[name] = png_bytes(overlay(rgb, r['values'], r['method'] != 'Grad-CAM'))
        figures += embed(f"{r['method']} · target: {CLASSES[r['target']]}", images[name])
        figures += '<pre>' + escape(json.dumps(r['details'], indent=2)) + '</pre>'
    html = f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>NeuroXAI Research Report</title>
<style>body{{font:16px system-ui;max-width:960px;margin:40px auto;padding:20px;color:#152b44}}img{{width:280px;max-width:100%}}figure{{display:inline-block;margin:16px}}td,th{{padding:8px 24px;border-bottom:1px solid #ddd}}pre{{white-space:pre-wrap;word-break:break-word}}aside{{padding:16px;background:#fff2d5}}@media print{{body{{margin:0}}}}</style>
<h1>NeuroXAI</h1><p>Brain MRI classification · Research report</p><aside>{escape(LIMITATION)}</aside>
<h2>Model prediction: {escape(CLASSES[target])}</h2><table><tr><th>Class</th><th>Probability</th></tr>{rows}</table>
<p>Signed maps: red supports the target score; blue opposes it. Each map is independently scaled. Grad-CAM shows positive logit influence.</p>
{figures}<h2>Provenance and settings</h2><pre>{escape(json.dumps(payload, indent=2))}</pre></html>'''
    out = io.BytesIO()
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('report.html', html)
        z.writestr('prediction.json', json.dumps(payload, indent=2, allow_nan=False))
        for name, data in images.items():
            z.writestr(name, data)
        arrays = io.BytesIO()
        np.savez_compressed(arrays, model_input_rgb_float32=np.asarray(rgb, dtype=np.float32),
                            **{r['method']: r['values'] for r in results})
        z.writestr('attribution_maps.npz', arrays.getvalue())
    return html.encode(), out.getvalue()
